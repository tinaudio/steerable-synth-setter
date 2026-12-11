"""AST audio encoder, DiT vector field, and their tokenizers.

One training step::

    mel        --AudioSpectrogramTransformer--> conditioning, one slot per field layer
    params x_t --LearntProjection.param_to_token--> parameter tokens
    sketch     --SketchControlTokens--> control tokens (sketch paths only)
    [parameter tokens | control tokens] --DiTransformerBlock(slot i, t) per layer-->
    parameter tokens --LearntProjection.token_to_param--> velocity

``AudioSpectrogramTransformer.n_conditioning_outputs`` must equal
``ApproxEquivTransformer.num_layers``.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from beartype import beartype
from jaxtyping import Bool, Float, Shaped, jaxtyped
from torch import Tensor

from synth_setter.sketch import (
    SketchControlLayout,
    SketchControlProfile,
    pool_sketch_controls,
    sketch_control_layout,
)

_BATCH_SHAPE = "batch"
# Width of the sinusoidal flow-time encoding concatenated to the conditioning.
_TIME_ENCODING_DIM = 256


class PositionalEncoding(nn.Module):
    """Learnt positional encoding added to a ``(B, T, D)`` sequence."""

    def __init__(self, size: int, num_pos: int) -> None:
        """Draw the encoding from ``N(0, 0.02^2)``.

        :param size: Token width.
        :param num_pos: Number of positions.
        """
        super().__init__()
        self.pe = nn.Parameter(torch.randn(1, num_pos, size) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add the encoding to the leading positions of ``x``.

        :param x: ``(batch, tokens, size)`` sequence.
        :returns: ``x`` with its positions encoded.
        """
        return x + self.pe[:, : x.shape[1], :]


class PatchEmbed(nn.Module):
    """ViT-style convolutional patch encoder with AST's overlap, zero-padded to whole patches."""

    def __init__(
        self,
        patch_size: int,
        stride: int,
        in_channels: int,
        d_model: int,
        spec_shape: tuple[int, int] = (128, 401),
    ) -> None:
        """Build the padding and patch projection.

        :param patch_size: Square patch edge.
        :param stride: Patch step on both axes; smaller than ``patch_size``.
        :param in_channels: Spectrogram channels.
        :param d_model: Patch-token width.
        :param spec_shape: ``(mels, frames)`` input shape.
        """
        super().__init__()
        assert stride < patch_size, "Overlap must be less than patch size"

        self.patch_size = patch_size

        mel_padding = (stride - (spec_shape[0] - patch_size)) % stride
        time_padding = (stride - (spec_shape[1] - patch_size)) % stride

        # ZeroPad2d order is (left, right, top, bottom): each axis gets the OTHER axis's
        # remainder. Existing checkpoints depend on this geometry; do not correct it.
        self.pad = nn.ZeroPad2d((0, mel_padding, 0, time_padding))
        self.projection = nn.Conv2d(
            in_channels=in_channels,
            out_channels=d_model,
            kernel_size=patch_size,
            stride=stride,
        )

        self.num_tokens = self._get_num_tokens(in_channels, spec_shape)

    def _get_num_tokens(self, in_channels: int, spec_shape: tuple[int, int]) -> int:
        # The probe consumes seeded RNG: every later initialisation depends on this draw.
        x = torch.randn(1, in_channels, *spec_shape, device=self.projection.weight.device)
        out_shape = self.projection(self.pad(x)).shape
        return math.prod(out_shape[-2:])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed a spectrogram as a patch-token sequence.

        :param x: ``(batch, channels, mels, frames)`` spectrogram.
        :returns: ``(batch, tokens, d_model)`` patch tokens.
        """
        x = self.pad(x)
        x = self.projection(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class AudioSpectrogramTransformer(nn.Module):
    """Pre-norm Audio Spectrogram Transformer (https://arxiv.org/abs/2104.01778)."""

    def __init__(
        self,
        d_model: int = 768,
        n_heads: int = 8,
        n_layers: int = 16,
        n_conditioning_outputs: int = 12,
        patch_size: int = 16,
        patch_stride: int = 10,
        input_channels: int = 2,
        spec_shape: tuple[int, int] = (128, 401),
    ) -> None:
        """Build the encoder.

        :param d_model: Token and output width.
        :param n_heads: Attention heads per layer.
        :param n_layers: Encoder layers.
        :param n_conditioning_outputs: Class tokens, returned as the conditioning slots.
        :param patch_size: Square patch edge.
        :param patch_stride: Patch step.
        :param input_channels: Spectrogram channels.
        :param spec_shape: ``(mels, frames)`` input shape.
        """
        super().__init__()

        self.patch_embed = PatchEmbed(
            patch_size=patch_size,
            stride=patch_stride,
            in_channels=input_channels,
            d_model=d_model,
            spec_shape=spec_shape,
        )

        self.positional_encoding = PositionalEncoding(
            d_model, self.patch_embed.num_tokens + n_conditioning_outputs
        )
        self.embed_tokens = nn.Parameter(
            torch.empty(1, n_conditioning_outputs, d_model).normal_(0.0, 1e-6)
        )

        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model,
                    n_heads,
                    d_model,
                    0.0,
                    "gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(n_layers)
            ]
        )
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a spectrogram into its conditioning slots.

        :param x: ``(batch, channels, mels, frames)`` normalised mel spectrogram.
        :returns: ``(batch, n_conditioning_outputs, d_model)`` conditioning.
        """
        x = self.patch_embed(x)

        embed_tokens = self.embed_tokens.expand(x.shape[0], -1, -1)
        x = torch.cat((embed_tokens, x), dim=1)

        x = self.positional_encoding(x)

        for block in self.blocks:
            x = block(x)

        x = x[:, : self.embed_tokens.shape[1]]
        x = self.out_proj(x)

        return x


class LearntProjection(nn.Module):
    """Learnt soft assignment between parameters and tokens.

    Each scalar parameter scales its own direction, passes through a shared MLP, and is mixed
    into ``num_tokens`` tokens by an assignment matrix; decoding reverses this.
    """

    def __init__(self, d_model: int, num_params: int, num_tokens: int) -> None:
        """Initialise the assignment near uniform and the directions near one shared vector.

        :param d_model: Token width.
        :param num_params: Parameter-vector width.
        :param num_tokens: Parameter-token count.
        """
        super().__init__()

        assignment = torch.full((num_tokens, num_params), 1.0 / math.sqrt(num_tokens * num_params))
        assignment = assignment + 1e-4 * torch.randn_like(assignment)
        self._assignment = nn.Parameter(assignment)
        self.num_tokens = num_tokens

        proj = torch.randn(1, d_model) / math.sqrt(d_model)
        proj = proj.repeat(num_params, 1)
        proj = proj + 1e-4 * torch.randn_like(proj)

        self._in_projection = nn.Parameter(proj.clone())
        self._out_projection = nn.Parameter(proj.T.clone())

        self.initial_ffn = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    @property
    def assignment(self) -> torch.Tensor:
        """Return the ``(num_tokens, num_params)`` assignment matrix."""
        return self._assignment

    @property
    def in_projection(self) -> torch.Tensor:
        """Return the ``(num_params, d_model)`` per-parameter input directions."""
        return self._in_projection

    @property
    def out_projection(self) -> torch.Tensor:
        """Return the ``(d_model, num_params)`` per-parameter output directions."""
        return self._out_projection

    def param_to_token(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a parameter vector as tokens.

        :param x: ``(batch, num_params)`` parameter state.
        :returns: ``(batch, num_tokens, d_model)`` tokens.
        """
        values = torch.einsum("bn,nd->bnd", x, self.in_projection)
        values = self.initial_ffn(values)
        return torch.einsum("bnd,kn->bkd", values, self.assignment)

    def token_to_param(self, x: torch.Tensor) -> torch.Tensor:
        """Decode tokens back to a parameter vector.

        :param x: ``(batch, num_tokens, d_model)`` tokens.
        :returns: ``(batch, num_params)`` parameter-space output.
        """
        deassigned = torch.einsum("bkd,kn->bnd", x, self.assignment)
        return torch.einsum("bnd,dn->bn", deassigned, self.out_projection)

    def penalty(self) -> torch.Tensor:
        """Return the L1 sparsity penalty on the assignment matrix.

        :returns: Scalar mean absolute assignment.
        """
        return self.assignment.abs().mean()


class DiTransformerBlock(nn.Module):
    """DiT-style transformer block: conditioning predicts scale, shift and gate per sublayer."""

    def __init__(self, d_model: int, conditioning_dim: int, num_heads: int, d_ff: int) -> None:
        """Build the block.

        :param d_model: Token width.
        :param conditioning_dim: Conditioning width.
        :param num_heads: Attention heads.
        :param d_ff: Feed-forward hidden width.
        """
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)

        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

        # Scale, shift and residual gate for each of the two sublayers.
        self.cond = nn.Sequential(
            nn.GELU(),
            nn.Linear(conditioning_dim, d_model * 6),
        )

        nn.init.xavier_normal_(self.ff[0].weight)
        nn.init.zeros_(self.ff[0].bias)
        nn.init.zeros_(self.ff[-1].bias)
        nn.init.xavier_normal_(self.ff[-1].weight)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Apply conditioned self-attention, then a conditioned feed-forward.

        :param x: ``(batch, tokens, d_model)`` token sequence.
        :param z: ``(batch, conditioning_dim)`` conditioning for this layer.
        :returns: Updated token sequence.
        """
        g1, b1, a1, g2, b2, a2 = self.cond(z)[:, None].chunk(6, dim=-1)

        res = x
        x = self.norm1(x)
        x = g1 * x + b1
        x = self.attn(x, x, x)[0]
        x = a1 * x + res

        res = x
        x = self.norm2(x)
        x = g2 * x + b2
        x = self.ff(x)
        x = a2 * x + res

        return x


class SinusoidalEncoding(nn.Module):
    """Sinusoidal encoding of a scalar."""

    def __init__(self, d_model: int) -> None:
        """Build the frequency basis.

        :param d_model: Encoding width; half cosine, half sine.
        """
        super().__init__()

        half = d_model // 2
        k = torch.arange(0, half)
        basis = 1 / torch.pow(10000, k / half)

        self.register_buffer("basis", basis[None])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode one scalar per row.

        :param x: ``(batch, 1)`` scalars.
        :returns: ``(batch, d_model)`` encoding.
        """
        cos_part = torch.cos(x * self.basis)
        sin_part = torch.sin(x * self.basis)
        return torch.cat([cos_part, sin_part], dim=-1)


class ApproxEquivTransformer(nn.Module):
    """DiT vector field over parameter tokens.

    Parameter tokens carry no positional encoding, so the field is permutation-equivariant over
    them up to the learnt projection.
    """

    def __init__(
        self,
        projection: LearntProjection,
        num_layers: int = 5,
        d_model: int = 1024,
        conditioning_dim: int = 128,
        num_heads: int = 8,
        d_ff: int = 1024,
        projection_penalty: float = 0.0,
    ) -> None:
        """Build the vector field.

        :param projection: Parameter-token projection.
        :param num_layers: Transformer blocks.
        :param d_model: Token width.
        :param conditioning_dim: Input conditioning width.
        :param num_heads: Attention heads per block.
        :param d_ff: Feed-forward hidden width.
        :param projection_penalty: Weight on the projection's sparsity penalty.
        """
        super().__init__()

        # Exposed so control-token producers can size their projections.
        self.d_model = d_model
        self.cfg_dropout_token = nn.Parameter(torch.randn(1, conditioning_dim))

        self.conditioning_ffn = nn.Sequential(
            nn.Linear(conditioning_dim + _TIME_ENCODING_DIM, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        self.layers = nn.ModuleList(
            [DiTransformerBlock(d_model, d_model, num_heads, d_ff) for _ in range(num_layers)]
        )

        self.time_encoding = SinusoidalEncoding(_TIME_ENCODING_DIM)
        self.projection = projection
        self.projection_penalty = projection_penalty

    def apply_dropout(
        self,
        z: Float[Tensor, "batch slots dim"],
        rate: float = 0.1,
        keep_mask: Bool[Tensor, _BATCH_SHAPE] | None = None,
    ) -> tuple[Float[Tensor, "batch slots dim"], Shaped[Tensor, _BATCH_SHAPE]]:
        """Replace dropped conditioning rows with the CFG token.

        :param z: Per-layer conditioning.
        :param rate: Per-row drop probability.
        :param keep_mask: Row keep mask; when given, nothing is drawn and ``rate`` is unused.
        :returns: Conditioning after dropout, and the keep mask (True = kept).
        """
        keep = torch.rand(z.shape[0], device=z.device) > rate if keep_mask is None else keep_mask
        return z.where(keep[:, None, None], self.cfg_dropout_token), keep

    def penalty(self) -> torch.Tensor:
        """Return the regulariser added to the training loss.

        :returns: Weighted projection sparsity penalty.
        """
        return self.projection.penalty() * self.projection_penalty

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        conditioning: torch.Tensor | None = None,
        *,
        control_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict the velocity.

        :param x: ``(batch, num_params)`` parameter state.
        :param t: ``(batch, 1)`` flow time.
        :param conditioning: Shared rank-2 or per-layer rank-3 conditioning; ``None`` uses
            the CFG token.
        :param control_tokens: Optional ``(batch, num_control_tokens, d_model)`` tokens
            appended to the sequence.
        :returns: ``(batch, num_params)`` velocity, read from the parameter tokens only.
        """
        if conditioning is None:
            conditioning = self.cfg_dropout_token.expand(x.shape[0], -1)

        x = self.projection.param_to_token(x)
        num_param_tokens = x.shape[1]

        t = self.time_encoding(t)

        layerwise_conditioning = False
        if conditioning.ndim == 3:
            t = t.unsqueeze(1).repeat(1, conditioning.shape[1], 1)
            layerwise_conditioning = True

        z = torch.cat((conditioning, t), dim=-1)
        z = self.conditioning_ffn(z)

        # Control tokens carry their own temporal encoding; parameter tokens stay position-free.
        if control_tokens is not None:
            x = torch.cat((x, control_tokens), dim=1)

        for i, layer in enumerate(self.layers):
            x = layer(x, z[:, i, :] if layerwise_conditioning else z)

        return self.projection.token_to_param(x[:, :num_param_tokens])


class JointSketchDiT(ApproxEquivTransformer):
    """Vector field of a joint-sketch model: the sketch has a flow time of its own.

    Sampling adds :meth:`sketch_time_embed` to every control token; training also reads
    ``sketch_head``, the sketch velocity, off the control-token states (:meth:`forward_joint`).
    """

    @jaxtyped(typechecker=beartype)
    def __init__(self, *args: object, sketch_channels: int, **kwargs: object) -> None:
        """Build the field, the sketch time embedding and the sketch head.

        :param *args: Positional :class:`ApproxEquivTransformer` arguments.
        :param sketch_channels: Sketch channels per frame.
        :param **kwargs: Keyword :class:`ApproxEquivTransformer` arguments.
        """
        super().__init__(*args, **kwargs)  # pyright: ignore[reportArgumentType]
        self.sketch_time_encoding = SinusoidalEncoding(_TIME_ENCODING_DIM)
        self.sketch_time_ffn = nn.Sequential(
            nn.Linear(_TIME_ENCODING_DIM, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.sketch_head = nn.Linear(self.d_model, sketch_channels)
        # Zero, so a clean sketch at time one reads as the conditional model's control tokens.
        last = self.sketch_time_ffn[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    @jaxtyped(typechecker=beartype)
    def sketch_time_embed(
        self, sketch_time: Float[Tensor, "batch 1"]
    ) -> Float[Tensor, "batch 1 d_model"]:
        """Embed the sketch flow time: 1 is the clean sketch, 0 pure noise.

        :param sketch_time: Sketch flow time per row.
        :returns: One embedding per row, added to every control token.
        """
        return self.sketch_time_ffn(self.sketch_time_encoding(sketch_time)).unsqueeze(1)

    @jaxtyped(typechecker=beartype)
    def forward_joint(
        self,
        x: Float[Tensor, "batch params"],
        t: Float[Tensor, "batch 1"],
        conditioning: Float[Tensor, "batch ..."] | None,
        control_tokens: Float[Tensor, "batch tokens d_model"],
    ) -> tuple[Float[Tensor, "batch params"], Float[Tensor, "batch channels tokens"]]:
        """Predict the parameter velocity and the sketch velocity from one pass.

        The pass is :meth:`ApproxEquivTransformer.forward`'s; ``forward`` itself is left as
        is so the conditional models' compiled graph does not change.

        :param x: Parameter state.
        :param t: Parameter flow time.
        :param conditioning: Content conditioning, or ``None`` for the CFG token.
        :param control_tokens: Sketch tokens, already carrying their flow-time embedding.
        :returns: The parameter velocity as :meth:`forward` returns it, and the sketch
            velocity shaped ``(batch, channels, tokens)``.
        """
        if conditioning is None:
            conditioning = self.cfg_dropout_token.expand(x.shape[0], -1)
        tokens = self.projection.param_to_token(x)
        num_param_tokens = tokens.shape[1]
        time = self.time_encoding(t)
        layerwise_conditioning = conditioning.ndim == 3
        if layerwise_conditioning:
            time = time.unsqueeze(1).repeat(1, conditioning.shape[1], 1)
        z = self.conditioning_ffn(torch.cat((conditioning, time), dim=-1))
        tokens = torch.cat((tokens, control_tokens), dim=1)
        for i, layer in enumerate(self.layers):
            tokens = layer(tokens, z[:, i, :] if layerwise_conditioning else z)
        params = self.projection.token_to_param(tokens[:, :num_param_tokens])
        sketch = self.sketch_head(tokens[:, num_param_tokens:]).transpose(1, 2)
        return params, sketch


def make_sin_pos_enc(max_len: int, d_enc: int) -> torch.Tensor:
    """Build a sinusoidal positional encoding.

    :param max_len: Positions covered.
    :param d_enc: Encoding width.
    :returns: ``(1, max_len, d_enc)`` encoding, sine and cosine interleaved.
    """
    pe = torch.zeros(max_len, d_enc)
    position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_enc, 2, dtype=torch.float32) * (-math.log(10000.0) / d_enc)
    )
    pe[:, 0::2] = torch.sin(position * div_term)
    # An odd width has one fewer cosine column than sine.
    if d_enc // 2:
        pe[:, 1::2] = torch.cos(position * div_term[: d_enc // 2])
    return pe.unsqueeze(0)


class SketchControlTokens(nn.Module):
    """Turn sketch controls into control tokens with a temporal encoding.

    Each group is pooled to ``num_control_tokens`` frames, zeroed unless kept, and projected by
    its own zero-initialised bias-free layer (after FlashFoley and Sketch2Sound).

    .. attribute :: positional_encoding
        Fixed ``(1, num_control_tokens, d_model)`` sinusoidal encoding.
    """

    positional_encoding: torch.Tensor

    @jaxtyped(typechecker=beartype)
    def __init__(
        self,
        d_model: int,
        num_control_tokens: int = 32,
        profile: SketchControlProfile = "music",
    ) -> None:
        """Build the per-group projections and the temporal encoding.

        :param d_model: Token width.
        :param num_control_tokens: Control tokens along the time axis.
        :param profile: Channel layout.
        """
        super().__init__()
        self.layout: SketchControlLayout = sketch_control_layout(profile)
        projections = {
            group: nn.Linear(width, d_model, bias=False)
            for group, width in zip(self.layout.group_names, self.layout.group_widths, strict=True)
        }
        # Zero projections: at initialisation the controls contribute nothing.
        for projection in projections.values():
            nn.init.zeros_(projection.weight)
        self.projections = nn.ModuleDict(projections)
        self.register_buffer("positional_encoding", make_sin_pos_enc(num_control_tokens, d_model))

    @jaxtyped(typechecker=beartype)
    def unconditional(self, batch_size: int) -> Float[torch.Tensor, "batch tokens d_model"]:
        """Return the encoding-only tokens of the CFG unconditional branch.

        :param batch_size: Rows.
        :returns: ``(batch_size, num_control_tokens, d_model)`` positional encoding.
        """
        return self.positional_encoding.expand(batch_size, -1, -1)

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        controls: Float[torch.Tensor, "batch channels frames"],
        keep: Bool[torch.Tensor, "batch groups"],
    ) -> Float[torch.Tensor, "batch tokens d_model"]:
        """Tokenize a sketch-control batch.

        :param controls: ``(batch, channels, frames)`` controls in profile order.
        :param keep: Per-group keep mask in layout order (True = kept).
        :returns: Control tokens with the temporal encoding added.
        :raises ValueError: The channel or group count does not match the profile.
        """
        if controls.shape[1] != self.layout.num_controls:
            raise ValueError(
                f"{self.layout.profile} sketch requires {self.layout.num_controls} channels, "
                f"got {controls.shape[1]}"
            )
        if keep.shape[1] != len(self.layout.group_names):
            raise ValueError(
                f"{self.layout.profile} sketch requires {len(self.layout.group_names)} "
                f"keep groups, got {keep.shape[1]}"
            )
        keep_values = keep.to(controls.dtype)
        num_tokens = self.positional_encoding.shape[1]
        if self.layout.profile == "music":
            temporal_controls = pool_sketch_controls(controls, num_tokens)
        else:
            temporal_controls = F.adaptive_avg_pool1d(controls, num_tokens)

        tokens = self.unconditional(controls.shape[0])
        for group_index, (group, channel_slice) in enumerate(
            zip(self.layout.group_names, self.layout.group_slices, strict=True)
        ):
            channels = temporal_controls[:, channel_slice]
            channels = channels * keep_values[:, group_index, None, None]
            tokens = tokens + self.projections[group](channels.transpose(1, 2))
        return tokens
