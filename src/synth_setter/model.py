"""Conditional flow-matching LightningModule over synth parameters.

Training regresses the velocity ``x1 - x0`` between noise ``x0`` and target parameters ``x1``
at a uniform random time, conditioned on the encoded mel and, with a sketch, on control tokens.
Sampling integrates the field from noise under classifier-free guidance: two branches without
a sketch, three with one.

CFG dropout differs by path: one content draw without a sketch; with one, independent draws
per sketch group and for content, plus a global draw that drops everything.
"""

from __future__ import annotations

import math
import numbers
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal

import torch
from beartype import beartype
from jaxtyping import Bool, Float, Shaped, jaxtyped
from lightning import LightningModule
from lightning.pytorch.utilities import grad_norm

from synth_setter import networks, utils
from synth_setter.metrics import (
    BestSwapParamMSE,
    NumberGroupOptimalAssignmentParamMSE,
    has_midi_pitch,
    midi_pitch_residuals,
)
from synth_setter.networks import JointSketchDiT, SketchControlTokens
from synth_setter.pitch_metrics import (
    PITCH_TOLERANCE_CENTS,
    raw_pitch_and_chroma_accuracy,
    strongest_pitch_bins,
)
from synth_setter.sketch import (
    SKETCH_CTRL_FIELD,
    SKETCH_PITCH_BINS_PER_SEMITONE,
    SKETCH_PITCH_SLICE,
    SketchControls,
    resolve_sketch_controls,
)
from synth_setter.sketch_loss import (
    SketchLossTerms,
    grouped_transport_sketch_loss,
    pitch_transport_semitones,
    validate_pitch_windows,
)
from synth_setter.synths import UNRECORDED_PARAM_SPEC, resolve_param_spec
from synth_setter.utils import install_dynamo_typecheck_bypass, local_file

# Checkpoints of the full synth-setter repository pickle their networks and scheduler under
# these module paths; the classes are the ones in the modules they map to.
_FULL_REPOSITORY_MODULES: Final = {
    "synth_setter.models.components.transformer": networks,
    "synth_setter.models.components.joint_sketch_transformer": networks,
    "synth_setter.utils.lr_scheduler": utils,
}
for _name, _module in _FULL_REPOSITORY_MODULES.items():
    sys.modules.setdefault(_name, _module)
# Hyperparameters of such a checkpoint that this model fixes, with the only value it supports.
_FULL_REPOSITORY_FIXED: Final = {
    "conditioning": "mel",
    "warmup_steps": 0,
    "rectified_sigma_min": 0.0,
    "parameterization": "velocity",
    "endpoint_loss": "mse",
    "endpoint_time_weighting": "uniform",
    "seeded_evaluation": False,
    "sketch_noise_level": 1.0,
}
# Encoder settings a checkpoint's weights do not show; the values of every config here.
_ENCODER_HEADS: Final = 8

_BATCH_SHAPE = "batch"
_BATCH_ANY_SHAPE = "batch ..."
_BATCH_TIME_SHAPE = "batch 1"
_PARAM_SHAPE = "params"
_SampleBatch = Mapping[str, Shaped[torch.Tensor, _BATCH_ANY_SHAPE] | None]


@jaxtyped(typechecker=beartype)
def _normalize_cfg_strength(value: object, name: str) -> float:
    """Return a guidance scale as ``float``; Hydra composes a bare CLI ``1`` as ``int``.

    :param value: Composed guidance scale.
    :param name: Hyperparameter name, quoted in the error.
    :returns: ``value`` as a float.
    :raises TypeError: If ``value`` is boolean or not a real number.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    return float(value)


_FIXED_TIME_PERCENT_CENTERS = tuple(range(5, 100, 10))


# torch 2.11 Inductor's loop reordering after fusion reads stale memory in the compiled
# bf16 encoder, which then emits garbage rows on some steps.
_INDUCTOR_OPTIONS: Final = {"loop_ordering_after_fusion": False}


@dataclass(frozen=True)
class ConditioningKeepMasks:
    """Keep masks for the content stream and each sketch group (True = kept).

    .. attribute :: content
       ``(batch,)`` content keep mask.
    .. attribute :: sketch_groups
       ``(batch, groups)`` per-sketch-group keep mask.
    """

    content: Bool[torch.Tensor, _BATCH_SHAPE]
    sketch_groups: Bool[torch.Tensor, "batch groups"]


@dataclass(frozen=True)
class ControlTokenBranches:
    """Control tokens for the CFG sampling branches.

    .. attribute :: conditional
       Full sketch tokens, for the sketch and content-plus-sketch branches.
    .. attribute :: unconditional
       Positional-encoding-only tokens, for the unconditional branch.
    """

    conditional: Float[torch.Tensor, "batch tokens d_model"]
    unconditional: Float[torch.Tensor, "batch tokens d_model"]


@dataclass(frozen=True)
class TrainStepOutputs:
    """Loss terms of one training step.

    .. attribute :: loss
       Flow-matching loss.
    .. attribute :: per_param_flow_mse
       Velocity MSE for each encoded parameter column.
    .. attribute :: per_param_endpoint_mse
       One-step endpoint MSE for each encoded parameter column.
    .. attribute :: penalty
       Vector-field regularization penalty.
    .. attribute :: step_logs
       Detached diagnostics to log for this step, by logger key; outside the loss.
    """

    loss: torch.Tensor
    per_param_flow_mse: Float[torch.Tensor, _PARAM_SHAPE]
    per_param_endpoint_mse: Float[torch.Tensor, _PARAM_SHAPE]
    penalty: torch.Tensor
    step_logs: Mapping[str, torch.Tensor] = field(default_factory=dict)


type _TimeField = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
# What a joint-sketch model does with a sketch group that is not kept. It never trained
# without one group: "ignore" keeps it, "noise" replaces it with the noise sketch's.
type JointDrop = Literal["ignore", "noise"]
type SampleMethod = Literal["rk4", "euler"]


@jaxtyped(typechecker=beartype)
def joint_cfg_velocity(
    conditional_field: _TimeField,
    unconditional_field: _TimeField,
    cfg_strength: float,
) -> _TimeField:
    """Build the two-branch classifier-free-guidance velocity.

    :param conditional_field: Conditional field.
    :param unconditional_field: Unconditional field.
    :param cfg_strength: Guidance scale.
    :returns: Guided velocity field over ``(x, t)``.
    """
    return lambda x, t: (
        (1 - cfg_strength) * unconditional_field(x, t) + cfg_strength * conditional_field(x, t)
    )


@jaxtyped(typechecker=beartype)
def multi_cfg_velocity(
    unconditional_field: _TimeField,
    sketch_field: _TimeField,
    content_sketch_field: _TimeField,
    *,
    sketch_cfg_strength: float,
    content_cfg_strength: float,
) -> _TimeField:
    """Build the three-branch velocity with separate sketch and content guidance.

    :param unconditional_field: Field without content or sketch.
    :param sketch_field: Field conditioned on the sketch only.
    :param content_sketch_field: Field conditioned on content and sketch.
    :param sketch_cfg_strength: Guidance scale for the sketch.
    :param content_cfg_strength: Guidance scale for the content.
    :returns: Guided velocity field over ``(x, t)``.
    """

    @jaxtyped(typechecker=beartype)
    def guided(
        x: Shaped[torch.Tensor, "batch ..."],
        t: Shaped[torch.Tensor, "batch 1"],
    ) -> Shaped[torch.Tensor, "batch ..."]:
        """Evaluate each branch once and combine them.

        :param x: Trajectory point.
        :param t: Flow time.
        :returns: Unconditional velocity plus the scaled sketch and content deltas.
        """
        unconditional = unconditional_field(x, t)
        sketch = sketch_field(x, t)
        content_sketch = content_sketch_field(x, t)
        return (
            unconditional
            + sketch_cfg_strength * (sketch - unconditional)
            + content_cfg_strength * (content_sketch - sketch)
        )

    return guided


@jaxtyped(typechecker=beartype)
def build_guided_velocity(
    field: torch.nn.Module,
    conditioning: Shaped[torch.Tensor, "batch ..."],
    cfg_strength: float,
    *,
    sketch_cfg_strength: float,
    control_tokens: ControlTokenBranches | None = None,
) -> _TimeField:
    """Build the guided velocity: two branches without control tokens, three with.

    :param field: Model velocity field.
    :param conditioning: Encoded content conditioning.
    :param cfg_strength: Content guidance scale.
    :param sketch_cfg_strength: Sketch guidance scale; unused without control tokens.
    :param control_tokens: Both control-token branches, or ``None`` without a sketch.
    :returns: Guided velocity field over ``(x, t)``.
    """
    if control_tokens is None:
        return joint_cfg_velocity(
            _bind_branch(field, conditioning, None),
            _bind_branch(field, None, None),
            cfg_strength,
        )
    unconditional = _bind_branch(field, None, control_tokens.unconditional)
    sketch = _bind_branch(field, None, control_tokens.conditional)
    return multi_cfg_velocity(
        unconditional,
        sketch,
        _bind_branch(field, conditioning, control_tokens.conditional),
        sketch_cfg_strength=sketch_cfg_strength,
        content_cfg_strength=cfg_strength,
    )


@jaxtyped(typechecker=beartype)
def _bind_branch(
    field: torch.nn.Module,
    conditioning: Shaped[torch.Tensor, "batch ..."] | None,
    control_tokens: Float[torch.Tensor, "batch tokens d_model"] | None,
) -> _TimeField:
    """Bind one CFG branch's conditioning into a field over ``(x, t)``.

    :param field: Model velocity field.
    :param conditioning: Encoded content conditioning, or ``None`` to drop it.
    :param control_tokens: This branch's control tokens, or ``None`` without a sketch.
    :returns: Velocity field over ``(x, t)``.
    """

    @jaxtyped(typechecker=beartype)
    def evaluate(
        x: Shaped[torch.Tensor, "batch ..."],
        t: Shaped[torch.Tensor, "batch 1"],
    ) -> Shaped[torch.Tensor, "batch ..."]:
        """Evaluate the branch.

        :param x: Trajectory point.
        :param t: Flow time.
        :returns: Field output.
        """
        return (
            field(x, t, conditioning)
            if control_tokens is None
            else field(x, t, conditioning, control_tokens=control_tokens)
        )

    return evaluate


@jaxtyped(typechecker=beartype)
def fixed_sketch_noise(
    sketch_tokens: SketchControlTokens, frames: int
) -> Float[torch.Tensor, "1 channels frames"]:
    """Return the noise sketch a joint-sketch model samples its unconditional branch from.

    One fixed draw for every clip, so a sample depends on its own row only. The full
    repository seeds its draw from the bytes of the whole batch's sketch.

    :param sketch_tokens: The model's control tokenizer.
    :param frames: Frames per sketch row.
    :returns: Standard-normal ``(1, channels, frames)`` sketch.
    """
    generator = torch.Generator(device="cpu").manual_seed(0)
    return torch.randn(1, sketch_tokens.layout.num_controls, frames, generator=generator)


@jaxtyped(typechecker=beartype)
def control_token_branches(
    field: torch.nn.Module,
    sketch_tokens: SketchControlTokens,
    controls: Float[torch.Tensor, "batch channels frames"],
    keep: Bool[torch.Tensor, "batch groups"],
    sketch_noise: Float[torch.Tensor, "rows channels frames"] | None = None,
    joint_drop: JointDrop = "ignore",
) -> ControlTokenBranches:
    """Build both control-token branches for sampling.

    A conditional field zeroes a group that is not kept, as its training did, and drops the
    sketch to the positional encoding. A joint-sketch field holds the sketch at sketch time 1
    and contrasts it with a noise sketch at time 0.

    :param field: Model velocity field; its class selects the branch pair.
    :param sketch_tokens: The model's control tokenizer.
    :param controls: Reference sketch.
    :param keep: Per-group keep mask of the conditional branch (True = kept).
    :param sketch_noise: Noise sketch of a joint-sketch field, one row or one per batch
        row; ``None`` draws :func:`fixed_sketch_noise`. Unused by a conditional field.
    :param joint_drop: What a joint-sketch field does with a group that is not kept.
    :returns: Conditional and unconditional control tokens.
    """
    rows = controls.shape[0]
    if not isinstance(field, JointSketchDiT):
        return ControlTokenBranches(
            conditional=sketch_tokens(controls, keep),
            unconditional=sketch_tokens.unconditional(rows),
        )
    if sketch_noise is None:
        sketch_noise = fixed_sketch_noise(sketch_tokens, controls.shape[2]).to(controls)
    noise = sketch_noise.expand(rows, -1, -1)
    if joint_drop == "noise":
        widths = sketch_tokens.layout.group_widths
        channels = [keep[:, index, None].expand(-1, width) for index, width in enumerate(widths)]
        controls = torch.where(torch.cat(channels, dim=1)[:, :, None], controls, noise)
    every_group = torch.ones_like(keep)
    clean = torch.ones(rows, 1, dtype=controls.dtype, device=controls.device)
    return ControlTokenBranches(
        conditional=sketch_tokens(controls, every_group) + field.sketch_time_embed(clean),
        unconditional=sketch_tokens(noise, every_group)
        + field.sketch_time_embed(torch.zeros_like(clean)),
    )


@jaxtyped(typechecker=beartype)
def _encoder_from_weights(
    state: Mapping[str, Shaped[torch.Tensor, ...]],
) -> networks.AudioSpectrogramTransformer:
    """Rebuild the encoder of a checkpoint that stores its weights and not the module.

    Widths and depths are read from the weights. Head count, patch stride and mel shape are
    not in them: the stride and shape of another encoder fail the load, another head count
    does not.

    :param state: The checkpoint's state dict.
    :returns: Freshly initialised encoder with the checkpoint's shapes.
    """
    kernel = state["encoder.patch_embed.projection.weight"]
    blocks = {key.split(".")[2] for key in state if key.startswith("encoder.blocks.")}
    return networks.AudioSpectrogramTransformer(
        d_model=kernel.shape[0],
        n_heads=_ENCODER_HEADS,
        n_layers=len(blocks),
        n_conditioning_outputs=state["encoder.embed_tokens"].shape[1],
        patch_size=kernel.shape[-1],
        input_channels=kernel.shape[1],
    )


@jaxtyped(typechecker=beartype)
def rk4_step(
    f: _TimeField,
    x: Float[torch.Tensor, "batch params"],
    t: Float[torch.Tensor, "batch 1"],
    dt: float | Float[torch.Tensor, "batch 1"],
) -> Float[torch.Tensor, "batch params"]:
    """Advance ``x`` by one classical RK4 step.

    :param f: Velocity field over ``(x, t)``.
    :param x: Current state.
    :param t: Current flow time.
    :param dt: Step size.
    :returns: State after the step.
    """
    k1 = f(x, t)
    k2 = f(x + dt * k1 / 2, t + dt / 2)
    k3 = f(x + dt * k2 / 2, t + dt / 2)
    k4 = f(x + dt * k3, t + dt)

    return x + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


@jaxtyped(typechecker=beartype)
def euler_step(
    f: _TimeField,
    x: Float[torch.Tensor, "batch params"],
    t: Float[torch.Tensor, "batch 1"],
    dt: float | Float[torch.Tensor, "batch 1"],
) -> Float[torch.Tensor, "batch params"]:
    """Advance ``x`` by one explicit Euler step.

    :param f: Velocity field over ``(x, t)``.
    :param x: Current state.
    :param t: Current flow time.
    :param dt: Step size.
    :returns: State after the step.
    """
    return x + dt * f(x, t)


# One field evaluation per step for euler, four for rk4.
_STEPPERS: Final = {"rk4": rk4_step, "euler": euler_step}


@jaxtyped(typechecker=beartype)
def _require_sample_method(value: object) -> None:
    """Reject an unknown integrator at construction, not at the first validation.

    :param value: Composed ``sample_method``.
    :raises ValueError: ``value`` names no integrator.
    """
    if value not in _STEPPERS:
        raise ValueError(f"sample_method must be one of {sorted(_STEPPERS)}, got {value!r}")


@jaxtyped(typechecker=beartype)
def integrate_flow(
    velocity: _TimeField,
    noise: Float[torch.Tensor, "batch params"],
    steps: int,
    method: SampleMethod = "rk4",
) -> Float[torch.Tensor, "batch params"]:
    """Integrate a velocity field from noise at t=0 to a sample at t=1.

    :param velocity: Velocity field over ``(x, t)``.
    :param noise: ``(batch, params)`` initial state.
    :param steps: Number of equal steps.
    :param method: Integrator.
    :returns: State at t=1.
    """
    step = _STEPPERS[method]
    t = torch.zeros(noise.shape[0], 1, device=noise.device)
    dt = 1.0 / steps
    sample = noise

    for _ in range(steps):
        next_t = t + dt
        sample = step(velocity, sample, t, next_t - t)
        t = next_t

    return sample


class VSTFlowMatchingModule(LightningModule):
    """Flow-matching LightningModule predicting synth parameters from audio."""

    def __init__(
        self,
        encoder: torch.nn.Module,
        vector_field: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        # Keyword-only: a stale positional caller would silently train at a bogus width.
        *,
        num_params: int,
        param_spec: str = UNRECORDED_PARAM_SPEC,
        sketch_controls: SketchControls = None,
        sample_method: SampleMethod = "rk4",
        sketch_dropout_rate: float = 0.1,
        all_conditioning_dropout_rate: float = 0.1,
        cfg_dropout_rate: float = 0.1,
        validation_sample_steps: int = 50,
        validation_cfg_strength: float = 4.0,
        validation_sketch_cfg_strength: float,
        test_sample_steps: int = 100,
        test_cfg_strength: float = 4.0,
        test_sketch_cfg_strength: float,
        sample_dropped_groups: Sequence[str] = (),
        sample_sketch_time: float = 1.0,
        sample_content_dropped: bool = False,
        compile: bool = False,
    ) -> None:
        """Store the networks and hyperparameters.

        :param encoder: Mel encoder producing the content conditioning.
        :param vector_field: Network predicting the velocity.
        :param optimizer: Optimizer factory (Hydra ``_partial_: true``).
        :param scheduler: Scheduler factory (Hydra ``_partial_: true``).
        :param num_params: Parameter-vector width.
        :param param_spec: Registered name of the spec the rows are encoded with; saved in
            the checkpoint.
        :param sketch_controls: Sketch-control spec, or ``None`` for the baseline.
        :param sample_method: Integrator for validation, test and prediction.
        :param sketch_dropout_rate: Per-sketch-group drop probability.
        :param all_conditioning_dropout_rate: Probability of dropping content and every
            sketch group together.
        :param cfg_dropout_rate: Content drop probability.
        :param validation_sample_steps: Integration steps at validation.
        :param validation_cfg_strength: Content guidance scale at validation.
        :param validation_sketch_cfg_strength: Sketch guidance scale at validation.
        :param test_sample_steps: Integration steps at test and prediction.
        :param test_cfg_strength: Content guidance scale at test and prediction.
        :param test_sketch_cfg_strength: Sketch guidance scale at test and prediction.
        :param sample_dropped_groups: Sketch groups the conditional branch does not keep when
            sampling, through the keep mask training drops them with.
        :param sample_sketch_time: Joint-sketch field only: flow time of the whole sketch
            when sampling, between the noise sketch (0) and the sketch (1), stamped as such.
            At 0 the sketch branch is the unconditional one, so sketch guidance does nothing.
        :param sample_content_dropped: Sample with the content conditioning dropped as
            training drops it; the content branch then equals the sketch branch.
        :param compile: Compile the encoder and vector field at fit setup.
        :raises ValueError: ``param_spec`` is not registered, or is not ``num_params`` wide;
            or a sampling group option names no group of the sketch, or does not fit the field.
        """
        super().__init__()
        spec = resolve_param_spec(param_spec)
        if spec.encoded_width != num_params:
            raise ValueError(
                f"{param_spec} encoded width {spec.encoded_width} "
                f"does not match num_params {num_params}"
            )

        validation_cfg_strength = _normalize_cfg_strength(
            validation_cfg_strength, "validation_cfg_strength"
        )
        validation_sketch_cfg_strength = _normalize_cfg_strength(
            validation_sketch_cfg_strength, "validation_sketch_cfg_strength"
        )
        test_cfg_strength = _normalize_cfg_strength(test_cfg_strength, "test_cfg_strength")
        test_sketch_cfg_strength = _normalize_cfg_strength(
            test_sketch_cfg_strength, "test_sketch_cfg_strength"
        )

        self.save_hyperparameters(ignore=["encoder"], logger=False)
        # load_from_checkpoint rebuilds the encoder from hyperparameters.
        self.hparams["encoder"] = encoder
        _require_sample_method(sample_method)

        self.encoder = encoder
        self.vector_field = vector_field
        self._sketch_controls = resolve_sketch_controls(sketch_controls)
        self.sketch_tokens = (
            SketchControlTokens(
                d_model=vector_field.d_model,
                num_control_tokens=self._sketch_controls.num_control_tokens,
                profile=self._sketch_controls.profile,
            )
            if self._sketch_controls is not None
            else None
        )

        self._sample_dropped_groups = tuple(sample_dropped_groups)
        groups = self.sketch_tokens.layout.group_names if self.sketch_tokens is not None else ()
        if set(self._sample_dropped_groups) - set(groups):
            raise ValueError(
                f"sample_dropped_groups {list(self._sample_dropped_groups)} are not all in {groups}"
            )
        if sample_sketch_time != 1.0 and not isinstance(vector_field, JointSketchDiT):
            raise ValueError("sample_sketch_time needs a joint-sketch field")
        if not 0.0 <= sample_sketch_time <= 1.0:
            raise ValueError(f"sample_sketch_time must be in [0, 1], got {sample_sketch_time}")
        self._sample_sketch_time = float(sample_sketch_time)
        self._sample_content_dropped = sample_content_dropped

        self._param_spec = spec
        # Batch-size-weighted sums of the two per-parameter error vectors over the epoch.
        self._epoch_param_mse: torch.Tensor | None = None
        self._epoch_param_mse_rows = 0
        self.val_param_mse_best_swap = BestSwapParamMSE()
        self.test_param_mse_best_swap = BestSwapParamMSE()
        self.val_param_mse_number_group_optimal_assignment = NumberGroupOptimalAssignmentParamMSE(
            self._param_spec
        )
        self.test_param_mse_number_group_optimal_assignment = NumberGroupOptimalAssignmentParamMSE(
            self._param_spec
        )

    @classmethod
    @jaxtyped(typechecker=beartype)
    def load_from_checkpoint(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls, checkpoint_path: str | os.PathLike[str], *args: Any, **kwargs: Any
    ) -> VSTFlowMatchingModule:
        """Load a checkpoint named by a local path or a Hugging Face URI.

        A checkpoint of the full synth-setter repository loads as is: its weights fit this
        model, and the hyperparameters this ``__init__`` does not take are dropped. One
        saved without its encoder module gets the encoder its weights describe.

        :param checkpoint_path: Local path or ``hf://<repo_id>[@<revision>]/<file>``.
        :param *args: Passed to ``LightningModule.load_from_checkpoint``.
        :param **kwargs: Passed to ``LightningModule.load_from_checkpoint``.
        :returns: The module with the checkpoint's weights and hyperparameters.
        """
        path = local_file(checkpoint_path)
        # Memory-mapped: only the hyperparameters and a few shapes are read.
        stored = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        if "encoder" not in stored["hyper_parameters"]:
            kwargs.setdefault("encoder", _encoder_from_weights(stored["state_dict"]))
        return super().load_from_checkpoint(path, *args, **kwargs)

    @jaxtyped(typechecker=beartype)
    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Reject a checkpoint of another spec, or of a setting this model lacks.

        :param checkpoint: Checkpoint mapping about to be restored.
        :raises ValueError: The checkpoint's spec is not this model's, or a dropped hyperparameter
            differs from the value this model fixes.
        """
        hparams = checkpoint.get("hyper_parameters", {})
        for name, fixed in _FULL_REPOSITORY_FIXED.items():
            if hparams.get(name, fixed) != fixed:
                raise ValueError(
                    f"checkpoint has {name}={hparams[name]!r}; this model has {fixed!r}"
                )
        spec = hparams.get("param_spec", UNRECORDED_PARAM_SPEC)
        if spec != self.hparams["param_spec"]:
            raise ValueError(
                f"checkpoint param_spec {spec!r} is not this model's "
                f"{self.hparams['param_spec']!r}"
            )

    def _sample_time(self, n: int, device: torch.device) -> torch.Tensor:
        return torch.rand(n, 1, device=device)

    def _probability_path(
        self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """Interpolate linearly between noise and data.

        :param x0: Noise sample.
        :param x1: Target parameters.
        :param t: Flow time shaped ``(batch, 1)``.
        :returns: Trajectory point ``x_t``.
        """
        return x0 * (1 - t) + x1 * t

    def _mel_from_batch(self, batch: _SampleBatch) -> torch.Tensor:
        mel = batch["mel"]
        if mel is None:
            raise ValueError("batch conditioning field 'mel' must contain a tensor")
        return mel

    @jaxtyped(typechecker=beartype)
    def _sample_conditioning_keep_masks(
        self, batch_size: int, device: torch.device
    ) -> ConditioningKeepMasks:
        """Draw the sketch-path keep masks: independent per stream, then one global drop.

        :param batch_size: Rows in the batch.
        :param device: Device the masks are drawn on.
        :returns: Content and per-sketch-group keep masks.
        """
        content = torch.rand(batch_size, device=device) > self.hparams.cfg_dropout_rate
        sketch_groups = (
            torch.rand(batch_size, len(self.sketch_tokens.layout.group_names), device=device)
            > self.hparams.sketch_dropout_rate
        )
        global_keep = (
            torch.rand(batch_size, device=device) > self.hparams.all_conditioning_dropout_rate
        )
        return ConditioningKeepMasks(
            content=content & global_keep,
            sketch_groups=sketch_groups & global_keep.unsqueeze(-1),
        )

    @jaxtyped(typechecker=beartype)
    def _prepare_conditioning(
        self, batch: dict[str, Shaped[torch.Tensor, ...] | None]
    ) -> tuple[
        Shaped[torch.Tensor, "batch ..."],
        Float[torch.Tensor, "batch tokens d_model"] | None,
    ]:
        """Encode the mel and apply this step's CFG dropout.

        :param batch: Model batch; carries ``sketch_ctrl`` when a sketch is configured.
        :returns: Conditioning after dropout, and control tokens (``None`` without a sketch).
        """
        conditioning = self.encoder(self._mel_from_batch(batch))
        if conditioning.shape[1] > 1 and self._is_trainer_logging_step():
            self._log_slot_cosine(conditioning.detach())
        if self.sketch_tokens is None:
            # apply_dropout draws its own mask here: a different RNG stream from the sketch
            # path. Do not unify them.
            z, _ = self.vector_field.apply_dropout(conditioning, self.hparams.cfg_dropout_rate)
            return z, None

        keep = self._sample_conditioning_keep_masks(conditioning.shape[0], conditioning.device)
        z, _ = self.vector_field.apply_dropout(conditioning, keep_mask=keep.content)
        return z, self.sketch_tokens(batch[SKETCH_CTRL_FIELD], keep.sketch_groups)

    @jaxtyped(typechecker=beartype)
    def _control_token_branches_from_batch(
        self,
        batch: _SampleBatch,
        sketch_noise: Float[torch.Tensor, "rows channels frames"] | None = None,
    ) -> ControlTokenBranches | None:
        """Build both control-token branches for sampling.

        Every sketch group is kept and clean unless ``sample_dropped_groups`` or
        ``sample_sketch_time`` say otherwise.

        :param batch: Model batch.
        :param sketch_noise: Noise sketch of a joint-sketch field; see
            :func:`control_token_branches`.
        :returns: Both control-token branches, or ``None`` without a sketch.
        :raises ValueError: A sketch is configured and the batch's ``sketch_ctrl`` is ``None``.
        """
        if self.sketch_tokens is None:
            return None
        controls = batch[SKETCH_CTRL_FIELD]
        if controls is None:
            raise ValueError("batch sketch_ctrl field must contain a tensor")
        layout = self.sketch_tokens.layout
        keep = torch.ones(
            controls.shape[0], len(layout.group_names), dtype=torch.bool, device=controls.device
        )
        for group in self._sample_dropped_groups:
            keep[:, layout.group_names.index(group)] = False
        if sketch_noise is None and isinstance(self.vector_field, JointSketchDiT):
            sketch_noise = fixed_sketch_noise(self.sketch_tokens, controls.shape[2]).to(controls)
        branches = control_token_branches(
            self.vector_field, self.sketch_tokens, controls, keep, sketch_noise, joint_drop="noise"
        )
        time = self._sample_sketch_time
        if time == 1.0:
            return branches
        assert sketch_noise is not None
        state = time * controls + (1 - time) * sketch_noise
        stamp = torch.full(
            (controls.shape[0], 1), time, dtype=controls.dtype, device=controls.device
        )
        return ControlTokenBranches(
            conditional=self.sketch_tokens(state, torch.ones_like(keep))
            + self.vector_field.sketch_time_embed(stamp),
            unconditional=branches.unconditional,
        )

    @jaxtyped(typechecker=beartype)
    def _is_trainer_logging_step(self) -> bool:
        """Whether this step falls on Lightning's logging cadence.

        :returns: True on the logging cadence; False when detached from a trainer.
        """
        # self.trainer raises when detached; the private attribute does not.
        if self._trainer is None:
            return False
        every = self.trainer.log_every_n_steps
        return every > 0 and self.trainer.global_step % every == 0

    @jaxtyped(typechecker=beartype)
    def _log_slot_cosine(self, conditioning: Float[torch.Tensor, "batch slots dim"]) -> None:
        """Log the mean cosine between conditioning slots; near one means they collapsed.

        :param conditioning: Detached per-layer conditioning.
        """
        slots = torch.nn.functional.normalize(conditioning, dim=-1)
        gram = slots @ slots.transpose(-2, -1)
        count = gram.shape[-1]
        off_diagonal = gram.sum(dim=(-2, -1)) - gram.diagonal(dim1=-2, dim2=-1).sum(-1)
        mean = (off_diagonal / (count * (count - 1))).mean()
        self.log("train/slot_cosine", mean, on_step=True, on_epoch=False)

    def _train_step(self, batch: dict[str, torch.Tensor]) -> TrainStepOutputs:
        """Run one training forward pass.

        :param batch: Model batch.
        :returns: Flow loss, its per-parameter breakdowns, and the penalty.
        :raises ValueError: The field is a joint-sketch one, whose objective is not this.
        """
        if isinstance(self.vector_field, JointSketchDiT):
            raise ValueError("a joint-sketch field trains with JointSketchFlowMatchingModule")
        params = batch["params"]
        # Noise is drawn, and optimal-transport matched to the params, by the data loader.
        noise = batch["noise"]

        z, control_tokens = self._prepare_conditioning(batch)

        with torch.no_grad():
            t = self._sample_time(params.shape[0], params.device)

            x0 = noise
            x1 = params

            x_t = self._probability_path(x0, x1, t)
            target = x1 - x0

        if control_tokens is None:
            prediction = self.vector_field(x_t, t, z)
        else:
            prediction = self.vector_field(x_t, t, z, control_tokens=control_tokens)

        squared_flow_error = (prediction - target).square()
        per_param_flow_mse = squared_flow_error.mean(dim=0)
        endpoint_estimate = self._one_step_estimate(x_t, t, prediction)
        per_param_endpoint_mse = (endpoint_estimate - x1).square().mean(dim=0)
        loss = squared_flow_error.mean(dim=-1, keepdim=True).mean()

        return TrainStepOutputs(
            loss=loss,
            per_param_flow_mse=per_param_flow_mse,
            per_param_endpoint_mse=per_param_endpoint_mse,
            penalty=self.vector_field.penalty(),
        )

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        outputs = self._train_step(batch)
        self.log("train/loss", outputs.loss, on_step=True, on_epoch=True, prog_bar=True)
        self._accumulate_param_mse(outputs, batch["params"].shape[0])

        self.log("train/penalty", outputs.penalty, on_step=True, on_epoch=True, prog_bar=True)
        if outputs.step_logs:
            self.log_dict(dict(outputs.step_logs), on_step=True, on_epoch=False)
        return outputs.loss + outputs.penalty

    @jaxtyped(typechecker=beartype)
    def _accumulate_param_mse(self, outputs: TrainStepOutputs, batch_size: int) -> None:
        """Add one step's per-parameter errors to the epoch totals.

        Logged once per epoch: logging every parameter every step is slow.

        :param outputs: This step's loss terms.
        :param batch_size: Rows in the step; its weight in the epoch mean.
        """
        step = torch.stack((outputs.per_param_flow_mse, outputs.per_param_endpoint_mse))
        step = step.detach().float() * batch_size
        self._epoch_param_mse = (
            step if self._epoch_param_mse is None else self._epoch_param_mse + step
        )
        self._epoch_param_mse_rows += batch_size

    @jaxtyped(typechecker=beartype)
    def on_train_epoch_start(self) -> None:
        """Reset the epoch's per-parameter error totals."""
        self._epoch_param_mse, self._epoch_param_mse_rows = None, 0

    @jaxtyped(typechecker=beartype)
    def on_train_epoch_end(self) -> None:
        """Log the epoch means of the per-parameter errors, per parameter and overall."""
        if self._epoch_param_mse is None:
            return
        flow, endpoint = self._epoch_param_mse / self._epoch_param_mse_rows
        metrics = {
            "train/weighted_velocity_mse": flow.mean(),
            "train/velocity_endpoint_mse": endpoint.mean(),
        }
        for param, span in self._param_spec.encoded_slices():
            metrics[f"train/per_param_weighted_velocity_mse/{param.name}"] = flow[span].mean()
            metrics[f"train/per_param_velocity_endpoint_mse/{param.name}"] = endpoint[span].mean()
        self.log_dict(metrics, on_step=False, on_epoch=True, sync_dist=True)

    @jaxtyped(typechecker=beartype)
    def _one_step_estimate(
        self,
        x_t: Float[torch.Tensor, "batch params"],
        t: Float[torch.Tensor, _BATCH_TIME_SHAPE],
        prediction: Float[torch.Tensor, "batch params"],
    ) -> Float[torch.Tensor, "batch params"]:
        """Extrapolate the endpoint from a velocity prediction.

        :param x_t: Trajectory point.
        :param t: Flow time.
        :param prediction: Velocity at ``(x_t, t)``.
        :returns: Estimate of ``x1``.
        """
        remaining = 1 - t
        # Not simplified to 1: t + (1 - t) rounds, and existing logged values divide by it.
        return (x_t + remaining * prediction) / (t + remaining)

    def _sample(
        self,
        mel: torch.Tensor,
        noise: torch.Tensor,
        steps: int,
        cfg_strength: float,
        *,
        sketch_cfg_strength: float,
        control_tokens: ControlTokenBranches | None = None,
    ) -> torch.Tensor:
        """Sample parameters from ``noise`` conditioned on ``mel``.

        :param mel: Normalised mel spectrogram.
        :param noise: Initial state shaped ``(batch, num_params)``.
        :param steps: Integration steps.
        :param cfg_strength: Content guidance scale.
        :param sketch_cfg_strength: Sketch guidance scale.
        :param control_tokens: Both control-token branches, or ``None`` without a sketch.
        :returns: Sampled model-space parameters.
        """
        conditioning = self.encoder(mel)
        if self._sample_content_dropped:
            dropped = torch.zeros(conditioning.shape[0], dtype=torch.bool, device=mel.device)
            conditioning, _ = self.vector_field.apply_dropout(conditioning, keep_mask=dropped)
        guided_velocity = build_guided_velocity(
            self.vector_field,
            conditioning,
            cfg_strength,
            sketch_cfg_strength=sketch_cfg_strength,
            control_tokens=control_tokens,
        )
        return integrate_flow(guided_velocity, noise, steps, self.hparams.sample_method)

    @torch.inference_mode()
    @jaxtyped(typechecker=beartype)
    def sample_batch(
        self,
        batch: _SampleBatch,
        *,
        noise: Float[torch.Tensor, "batch params"],
        content_cfg_strength: float,
        sketch_cfg_strength: float,
        sample_steps: int | None = None,
        sketch_noise: Float[torch.Tensor, "rows channels frames"] | None = None,
    ) -> Float[torch.Tensor, "batch params"]:
        """Sample model-space parameters from caller-supplied noise.

        :param batch: Model batch.
        :param noise: Finite float32 ``(batch, num_params)`` initial state on the batch's device.
        :param content_cfg_strength: Non-negative content guidance scale.
        :param sketch_cfg_strength: Non-negative sketch guidance scale.
        :param sample_steps: Positive integration steps; ``None`` uses ``test_sample_steps``.
        :param sketch_noise: Noise sketch of a joint-sketch field; see
            :func:`control_token_branches`.
        :returns: Sampled model-space parameters.
        :raises ValueError: Noise, a guidance scale, or the step count is invalid.
        """
        conditioning = self._mel_from_batch(batch)
        expected_shape = (conditioning.shape[0], self.hparams.num_params)
        if tuple(noise.shape) != expected_shape:
            raise ValueError(f"noise shape must be {expected_shape}, got {tuple(noise.shape)}")
        if noise.dtype is not torch.float32:
            raise ValueError(f"noise dtype must be float32, got {noise.dtype}")
        if noise.device != conditioning.device:
            raise ValueError(f"noise device must be {conditioning.device}, got {noise.device}")
        if not torch.isfinite(noise).all():
            raise ValueError("noise must contain only finite values")
        for name, strength in (
            ("content_cfg_strength", content_cfg_strength),
            ("sketch_cfg_strength", sketch_cfg_strength),
        ):
            if not math.isfinite(strength) or strength < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        steps = self.hparams.test_sample_steps if sample_steps is None else sample_steps
        if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
            raise ValueError("sample_steps must be a positive integer")

        return self._sample(
            conditioning,
            noise,
            steps,
            content_cfg_strength,
            sketch_cfg_strength=sketch_cfg_strength,
            control_tokens=self._control_token_branches_from_batch(batch, sketch_noise),
        )

    @jaxtyped(typechecker=beartype)
    def _log_validation_pitch_residuals(
        self,
        predicted: Float[torch.Tensor, "batch params"],
        target: Float[torch.Tensor, "batch params"],
    ) -> None:
        """Log mean signed pitch residuals in semitones.

        :param predicted: Sampled model-space parameters.
        :param target: Ground-truth model-space parameters.
        """
        residuals = midi_pitch_residuals(predicted, target, self._param_spec)
        for decode_policy, values in residuals.items():
            self.log(
                f"val/pitch_residual_{decode_policy}_mean_semitones",
                values.mean(),
                on_step=False,
                on_epoch=True,
                batch_size=predicted.shape[0],
                sync_dist=True,
            )

    @torch.inference_mode()
    @jaxtyped(typechecker=beartype)
    def _fixed_time_endpoint_mse(
        self,
        batch: dict[str, Shaped[torch.Tensor, ...]],
        noise: Float[torch.Tensor, "batch params"] | None = None,
    ) -> dict[str, Shaped[torch.Tensor, ""]]:
        """Score one-step endpoint estimates at fixed flow times, guidance scale 1.

        :param batch: Held-out batch.
        :param noise: Initial state reused at every time; defaults to the batch noise.
        :returns: MSE per time and their mean.
        """
        x1 = batch["params"]
        x0 = batch["noise"] if noise is None else noise
        conditioning = self.encoder(self._mel_from_batch(batch))
        control_branches = self._control_token_branches_from_batch(batch)
        velocity_field = build_guided_velocity(
            self.vector_field,
            conditioning,
            1.0,
            sketch_cfg_strength=1.0,
            control_tokens=control_branches,
        )
        prefix = "velocity_endpoint_mse"
        metrics: dict[str, Shaped[torch.Tensor, ""]] = {}
        bin_values: list[Shaped[torch.Tensor, ""]] = []
        for index in _FIXED_TIME_PERCENT_CENTERS:
            t = torch.full((x1.shape[0], 1), index / 100, dtype=x1.dtype, device=x1.device)
            x_t = self._probability_path(x0, x1, t)
            endpoint = self._one_step_estimate(x_t, t, velocity_field(x_t, t))
            mse = (endpoint - x1).square().mean()
            metrics[f"{prefix}/t_{index:02d}"] = mse
            bin_values.append(mse)
        metrics[f"{prefix}/equal_bin_mean"] = torch.stack(bin_values).mean()
        return metrics

    @jaxtyped(typechecker=beartype)
    def _log_fixed_time_endpoint_mse(
        self,
        stage: Literal["test", "val"],
        batch: dict[str, Shaped[torch.Tensor, ...]],
        noise: Float[torch.Tensor, "batch params"],
    ) -> None:
        """Log the fixed-time endpoint metrics, weighted by batch size.

        :param stage: Metric namespace.
        :param batch: Held-out batch.
        :param noise: Initial state reused at every time.
        """
        metrics = {
            f"{stage}/{name}": value
            for name, value in self._fixed_time_endpoint_mse(batch, noise).items()
        }
        self.log_dict(
            metrics,
            on_step=False,
            on_epoch=True,
            batch_size=batch["params"].shape[0],
            sync_dist=True,
        )

    def _evaluation_step(
        self,
        stage: str,
        batch: dict[str, torch.Tensor],
        steps: int,
        cfg_strength: float,
        sketch_cfg_strength: float,
    ) -> dict[str, torch.Tensor]:
        """Sample one held-out batch and log its parameter-error metrics.

        :param stage: ``"val"`` or ``"test"``; the metric namespace.
        :param batch: Held-out batch.
        :param steps: Integration steps.
        :param cfg_strength: Content guidance scale.
        :param sketch_cfg_strength: Sketch guidance scale.
        :returns: ``param_mse`` and the sampled ``preds``, which the audio probe reads.
        """
        # Drawn from the global RNG, so validation cadence is part of the training seed.
        noise = torch.randn_like(batch["params"])
        pred_params = self._sample(
            self._mel_from_batch(batch),
            noise,
            steps,
            cfg_strength,
            sketch_cfg_strength=sketch_cfg_strength,
            control_tokens=self._control_token_branches_from_batch(batch),
        )

        self._log_fixed_time_endpoint_mse(stage, batch, noise)
        if stage == "val" and has_midi_pitch(self._param_spec):
            self._log_validation_pitch_residuals(pred_params, batch["params"])
        number_group_metric = getattr(self, f"{stage}_param_mse_number_group_optimal_assignment")
        best_swap_metric = getattr(self, f"{stage}_param_mse_best_swap")
        param_mse = (pred_params - batch["params"]).square().mean(dim=0).mean()
        self.log(f"{stage}/param_mse", param_mse, on_step=False, on_epoch=True, prog_bar=True)

        best_swap_metric.update(pred_params, batch["params"])
        self.log(f"{stage}/param_mse_best_swap", best_swap_metric, on_step=False, on_epoch=True)
        number_group_metric.update(pred_params, batch["params"])
        self.log(
            f"{stage}/param_mse_number_group_optimal_assignment",
            number_group_metric,
            on_step=False,
            on_epoch=True,
        )
        return {"param_mse": param_mse, "preds": pred_params}

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int):
        return self._evaluation_step(
            "val",
            batch,
            self.hparams.validation_sample_steps,
            self.hparams.validation_cfg_strength,
            self.hparams.validation_sketch_cfg_strength,
        )

    def test_step(self, batch: dict[str, torch.Tensor], batch_idx: int):
        return self._evaluation_step(
            "test",
            batch,
            self.hparams.test_sample_steps,
            self.hparams.test_cfg_strength,
            self.hparams.test_sketch_cfg_strength,
        )

    def predict_step(
        self, batch: dict[str, Shaped[torch.Tensor, _BATCH_ANY_SHAPE]], batch_idx: int
    ):
        conditioning = self._mel_from_batch(batch)
        return (
            self._sample(
                conditioning,
                torch.randn(
                    conditioning.shape[0],
                    self.hparams.num_params,
                    device=conditioning.device,
                ),
                self.hparams.test_sample_steps,
                self.hparams.test_cfg_strength,
                sketch_cfg_strength=self.hparams.test_sketch_cfg_strength,
                control_tokens=self._control_token_branches_from_batch(batch),
            ),
            batch,
        )

    def setup(self, stage: str) -> None:
        if self.hparams.compile and stage == "fit":
            install_dynamo_typecheck_bypass()
            self.vector_field.compile(options=_INDUCTOR_OPTIONS)
            self.encoder.compile(options=_INDUCTOR_OPTIONS)

    def on_before_optimizer_step(self, optimizer) -> None:
        # Off the logging cadence the values are dropped, and every norm is a read-back.
        if not self.trainer._logger_connector.should_update_logs:
            return
        vf_norms = grad_norm(self.vector_field, 2.0)
        encoder_norms = grad_norm(self.encoder, 2.0)

        vf_norms = {f"vector_field/{k}": v for k, v in vf_norms.items()}
        encoder_norms = {f"encoder/{k}": v for k, v in encoder_norms.items()}

        self.log_dict(vf_norms, on_step=True, on_epoch=False)
        self.log_dict(encoder_norms, on_step=True, on_epoch=False)

    @jaxtyped(typechecker=beartype)
    def configure_gradient_clipping(
        self,
        optimizer: torch.optim.Optimizer,
        gradient_clip_val: int | float | None = None,
        gradient_clip_algorithm: str | None = None,
    ) -> None:
        """Raise on a non-finite gradient norm, which clipping would spread to every weight.

        Not for use with an AMP ``GradScaler``, which produces transient infs by design.

        :param optimizer: Optimizer whose gradients are clipped.
        :param gradient_clip_val: Clip threshold from the trainer.
        :param gradient_clip_algorithm: Clip algorithm from the trainer.
        :raises ValueError: The total gradient norm is not finite.
        """
        # One norm and one read-back; a per-tensor check costs a read-back per tensor.
        gradients = [p.grad for p in self.parameters() if p.grad is not None]
        total_norm = torch.nn.utils.get_total_norm(gradients)
        if not torch.isfinite(total_norm):
            raise ValueError(
                f"non-finite gradients (total norm {total_norm.item()}); rejecting the step at "
                "its source rather than letting clipping scale every parameter by NaN"
            )
        super().configure_gradient_clipping(
            optimizer,
            gradient_clip_val=gradient_clip_val,
            gradient_clip_algorithm=gradient_clip_algorithm,
        )

    def configure_optimizers(self) -> dict[str, object]:
        trainable_parameters = (
            parameter for parameter in self.trainer.model.parameters() if parameter.requires_grad
        )
        optimizer = self.hparams.optimizer(params=trainable_parameters)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": self.hparams.scheduler(optimizer=optimizer),
                "interval": "step",
                "frequency": 1,
            },
        }


SKETCH_TIME_REGIONS: Final = ("clean", "noised", "dropped")
# Times parameters and sketch are both noised to when validation scores the sketch head.
VALIDATION_SKETCH_TIMES: Final = (0.25, 0.5, 0.75)
# Sketch-time bands the training pitch transport is logged over, by key suffix, as
# ``(low, high)`` with ``low <= t < high``. Clean rows (``t = 1``) score exactly 0 and are
# in none. Dropped rows (``t = 0``) get their own band; the two halves of the noised range
# are centred on the first and last validation time and each draws about a fifth of a batch.
_TRAIN_SKETCH_TIME_BANDS: Final[Mapping[str, tuple[float, float]]] = {
    "t_below_100": (0.0, 1.0),
    "t_00": (0.0, 1e-4),
    "t_00_50": (1e-4, 0.5),
    "t_50_100": (0.5, 1.0),
}
_VALIDATION_SKETCH_SEED: Final = 20261210


@jaxtyped(typechecker=beartype)
def sample_sketch_time(
    n: int, weights: Mapping[str, float], *, device: torch.device
) -> Float[torch.Tensor, _BATCH_TIME_SHAPE]:
    """Draw sketch flow times from a clean / uniformly noised / dropped mixture.

    :param n: Rows to draw.
    :param weights: Non-negative weights over :data:`SKETCH_TIME_REGIONS`.
    :param device: Device the times are drawn on, from its global generator.
    :returns: ``(n, 1)`` times: exactly 1 for clean, 0 for dropped, inside (0, 1) for noised.
    :raises ValueError: A weight is negative or unknown, or every weight is zero.
    """
    unknown = set(weights) - set(SKETCH_TIME_REGIONS)
    if unknown:
        raise ValueError(f"sketch_time_weights has unknown regions {sorted(unknown)}")
    if any(weight < 0 for weight in weights.values()):
        raise ValueError(f"sketch_time_weights must be non-negative, got {dict(weights)}")
    regions = [region for region in SKETCH_TIME_REGIONS if weights.get(region, 0.0) > 0]
    if not regions:
        raise ValueError("sketch_time_weights must give positive weight to one region")
    probabilities = torch.tensor([weights[region] for region in regions], device=device)
    choice = torch.multinomial(probabilities, n, replacement=True)
    # The open interval keeps noised rows off both edges, which have their own regions.
    times = torch.rand(n, 1, device=device).clamp(1e-4, 1 - 1e-4)
    for index, region in enumerate(regions):
        if region != "noised":
            value = 1.0 if region == "clean" else 0.0
            times = torch.where((choice == index).unsqueeze(1), value, times)
    return times


class JointSketchFlowMatchingModule(VSTFlowMatchingModule):
    """Flow matching with the sketch controls a second flow state, not an observed condition.

    Training noises the sketch on its own time axis and regresses its velocity from the
    control-token states alongside the parameter velocity; the sketch term is the grouped
    transport loss of the one-step clean-sketch estimate. Sketch dropout is replaced by
    noising, so ``sketch_dropout_rate`` must be zero.
    """

    @jaxtyped(typechecker=beartype)
    def __init__(
        self,
        encoder: torch.nn.Module,
        vector_field: JointSketchDiT,
        optimizer: Callable[..., torch.optim.Optimizer],
        scheduler: Callable[..., object],
        *,
        num_params: int,
        sketch_time_weights: Mapping[str, float],
        sketch_loss_weight: float,
        param_loss_weight: float,
        sketch_pitch_windows: Mapping[int, float],
        sketch_pitch_time_weight: float,
        **base_kwargs: Any,
    ) -> None:
        """Validate the sketch objective and build the conditional base.

        :param encoder: Mel encoder producing the content conditioning.
        :param vector_field: Joint-sketch field with the sketch head and time embedding.
        :param optimizer: Optimizer factory (Hydra ``_partial_: true``).
        :param scheduler: Scheduler factory (Hydra ``_partial_: true``).
        :param num_params: Parameter-vector width.
        :param sketch_time_weights: Mixture over :data:`SKETCH_TIME_REGIONS` the training
            sketch time is drawn from.
        :param sketch_loss_weight: Weight on the sketch term.
        :param param_loss_weight: Weight on the parameter velocity term; positive.
        :param sketch_pitch_windows: Pitch pooling window in frames mapped to its weight.
        :param sketch_pitch_time_weight: Weight on the pitch mass's time transport.
        :param **base_kwargs: Remaining :class:`VSTFlowMatchingModule` options; must carry
            ``sketch_controls``.
        :raises ValueError: A weight is out of range, ``sketch_controls`` is missing, sketch
            dropout is requested, or the sketch head's width differs from the sketch layout.
        """
        sample_sketch_time(1, sketch_time_weights, device=torch.device("cpu"))
        if not math.isfinite(param_loss_weight) or param_loss_weight <= 0:
            raise ValueError(f"param_loss_weight must be positive, got {param_loss_weight}")
        if not math.isfinite(sketch_loss_weight) or sketch_loss_weight < 0:
            raise ValueError(f"sketch_loss_weight must be non-negative, got {sketch_loss_weight}")
        if sketch_pitch_time_weight < 0:
            raise ValueError(
                f"sketch_pitch_time_weight must be non-negative, got {sketch_pitch_time_weight}"
            )
        if base_kwargs.get("sketch_controls") is None:
            raise ValueError("the joint sketch objective needs sketch_controls")
        if base_kwargs.get("sketch_dropout_rate") != 0:
            raise ValueError("sketch dropout is replaced by sketch noising; set it to 0")
        super().__init__(
            encoder, vector_field, optimizer, scheduler, **base_kwargs, num_params=num_params
        )  # pyright: ignore[reportArgumentType]
        assert self.sketch_tokens is not None and self._sketch_controls is not None
        validate_pitch_windows(dict(sketch_pitch_windows), self._sketch_controls.num_frames)
        layout = self.sketch_tokens.layout
        if vector_field.sketch_head.out_features != layout.num_controls:
            raise ValueError(
                f"vector_field.sketch_channels={vector_field.sketch_head.out_features} does not "
                f"match the {layout.profile} sketch layout's {layout.num_controls} channels"
            )
        self._sketch_time_weights = dict(sketch_time_weights)
        self._sketch_loss_weight = sketch_loss_weight
        self._param_loss_weight = param_loss_weight
        self._sketch_pitch_windows = dict(sketch_pitch_windows)
        self._sketch_pitch_time_weight = sketch_pitch_time_weight

    @jaxtyped(typechecker=beartype)
    def _train_step(self, batch: dict[str, Shaped[torch.Tensor, "batch ..."]]) -> TrainStepOutputs:
        """Regress the parameter velocity and the sketch velocity from one pass.

        :param batch: Model batch with ``params``, ``noise``, ``mel`` and ``sketch_ctrl``.
        :returns: Weighted loss, its per-parameter breakdowns, and the penalty.
        """
        x1 = batch["params"]
        # Noise is drawn, and optimal-transport matched to the params, by the data loader.
        x0 = batch["noise"]
        s1 = batch[SKETCH_CTRL_FIELD]
        # The clean-sketch control tokens built here are replaced by the noised ones below.
        z, _ = self._prepare_conditioning(batch)
        assert self.sketch_tokens is not None

        with torch.no_grad():
            t = self._sample_time(x1.shape[0], x1.device)
            x_t = self._probability_path(x0, x1, t)
            target = x1 - x0
            t_sketch = sample_sketch_time(s1.shape[0], self._sketch_time_weights, device=s1.device)
            sketch_time = t_sketch.view(-1, 1, 1)
            s_t = self._probability_path(torch.randn_like(s1), s1, sketch_time)

        control_tokens = self._sketch_tokens_at(s_t, t_sketch)
        prediction, sketch_velocity = self.vector_field.forward_joint(x_t, t, z, control_tokens)

        squared_flow_error = (prediction - target).square()
        per_param_flow_mse = squared_flow_error.mean(dim=0)
        endpoint_estimate = self._one_step_estimate(x_t, t, prediction)
        per_param_endpoint_mse = (endpoint_estimate - x1).square().mean(dim=0)
        param_loss = squared_flow_error.mean(dim=-1, keepdim=True).mean()
        # The head predicts velocity; transport scores the clean-sketch estimate it implies.
        sketch_estimate = s_t + (1 - sketch_time) * sketch_velocity
        sketch_terms = self._sketch_terms(sketch_estimate, s1)
        loss = self._param_loss_weight * param_loss + self._sketch_loss_weight * sketch_terms.total
        step_logs: dict[str, torch.Tensor] = {}
        if self.training and self._is_trainer_logging_step():
            step_logs = self._banded_pitch_transport(sketch_estimate.detach(), s1, t_sketch)
            self.log_dict(
                {
                    "train/param_flow_loss": param_loss,
                    "train/sketch_flow_loss": sketch_terms.total,
                    "train/sketch_loudness_loss": sketch_terms.loudness,
                    "train/sketch_centroid_loss": sketch_terms.centroid,
                    "train/sketch_pitch_loss": sketch_terms.pitch,
                    **{
                        f"train/sketch_pitch_loss_w{window}": value
                        for window, value in sketch_terms.pitch_scales.items()
                    },
                    **{
                        f"train/sketch_{name}_loss": value
                        for name, value in sketch_terms.groups.items()
                    },
                },
                on_step=True,
                on_epoch=False,
            )
        return TrainStepOutputs(
            loss=loss,
            per_param_flow_mse=per_param_flow_mse,
            per_param_endpoint_mse=per_param_endpoint_mse,
            penalty=self.vector_field.penalty(),
            step_logs=step_logs,
        )

    @jaxtyped(typechecker=beartype)
    def _sketch_tokens_at(
        self,
        sketch_state: Float[torch.Tensor, "batch channels frames"],
        t_sketch: Float[torch.Tensor, _BATCH_TIME_SHAPE],
    ) -> Float[torch.Tensor, "batch tokens d_model"]:
        """Tokenize a sketch state, every group kept, and stamp its flow time.

        :param sketch_state: Sketch controls at time ``t_sketch``.
        :param t_sketch: Sketch flow time per row.
        :returns: Control tokens carrying the sketch time embedding.
        """
        assert self.sketch_tokens is not None
        every_group = torch.ones(
            sketch_state.shape[0],
            len(self.sketch_tokens.layout.group_names),
            dtype=torch.bool,
            device=sketch_state.device,
        )
        return self.sketch_tokens(sketch_state, every_group) + self.vector_field.sketch_time_embed(
            t_sketch
        )

    @jaxtyped(typechecker=beartype)
    def _sketch_terms(
        self,
        estimate: Float[torch.Tensor, "batch channels frames"],
        target: Float[torch.Tensor, "batch channels frames"],
    ) -> SketchLossTerms:
        """Score a clean-sketch estimate with the configured grouped transport loss.

        :param estimate: One-step clean-sketch estimate.
        :param target: Clean sketch.
        :returns: The group terms and their mean.
        """
        assert self.sketch_tokens is not None
        return grouped_transport_sketch_loss(
            estimate,
            target,
            pitch_windows=self._sketch_pitch_windows,
            bins_per_semitone=SKETCH_PITCH_BINS_PER_SEMITONE,
            pitch_time_weight=self._sketch_pitch_time_weight,
            layout=self.sketch_tokens.layout,
        )

    @torch.no_grad()
    @jaxtyped(typechecker=beartype)
    def _banded_pitch_transport(
        self,
        estimate: Float[torch.Tensor, "batch channels frames"],
        target: Float[torch.Tensor, "batch channels frames"],
        t_sketch: Float[torch.Tensor, _BATCH_TIME_SHAPE],
    ) -> dict[str, Float[torch.Tensor, ""]]:
        """Score the pitch transport, in semitones, over the rows of each sketch-time band.

        :param estimate: Detached one-step clean-sketch estimate.
        :param target: Clean sketch.
        :param t_sketch: Sketch flow time per row.
        :returns: ``train/sketch_pitch_transport_semitones/<band>`` for every band of
            :data:`_TRAIN_SKETCH_TIME_BANDS` holding a row with pitch.
        """
        times = t_sketch.view(-1)
        has_pitch = target[:, SKETCH_PITCH_SLICE].flatten(1).amax(dim=1) > 0
        logs = {}
        for band, (low, high) in _TRAIN_SKETCH_TIME_BANDS.items():
            rows = (times >= low) & (times < high) & has_pitch
            if bool(rows.any()):
                logs[f"train/sketch_pitch_transport_semitones/{band}"] = pitch_transport_semitones(
                    estimate[rows],
                    target[rows],
                    pitch_windows=self._sketch_pitch_windows,
                    bins_per_semitone=SKETCH_PITCH_BINS_PER_SEMITONE,
                )
        return logs

    @torch.no_grad()
    @jaxtyped(typechecker=beartype)
    def _validation_sketch_terms(
        self, batch: Mapping[str, Shaped[torch.Tensor, "batch ..."] | None], batch_idx: int
    ) -> tuple[dict[str, Float[torch.Tensor, ""]], dict[str, Float[torch.Tensor, ""]], int]:
        """Score the sketch head on a held-out batch at each of the fixed sketch times.

        Parameters and sketch are noised to the same time, the mel is given, nothing is
        dropped, and both noises come from a generator seeded by the batch position, so the
        global generator training draws from is not advanced.

        :param batch: Held-out batch with ``params``, ``mel`` and ``sketch_ctrl``.
        :param batch_idx: Loader position; seeds the noise.
        :returns: Per-time terms keyed ``<term>/t_<percent>``: the sketch loss terms and the
            pitch transport in semitones, to weight by rows; the Raw Pitch Accuracy of the
            clean-sketch estimate, to weight by target-voiced frames; and that frame count.
        """
        assert self._sketch_controls is not None
        x1 = batch["params"]
        s1 = batch[SKETCH_CTRL_FIELD]
        assert x1 is not None and s1 is not None
        generator = torch.Generator(device="cpu").manual_seed(_VALIDATION_SKETCH_SEED + batch_idx)
        x0 = torch.randn(x1.shape, generator=generator).to(x1)
        s0 = torch.randn(s1.shape, generator=generator).to(s1)
        z = self.encoder(self._mel_from_batch(batch))
        threshold = self._sketch_controls.pitch_zero_threshold
        target_bins, target_voiced = strongest_pitch_bins(s1[:, SKETCH_PITCH_SLICE], threshold)
        per_row: dict[str, Float[torch.Tensor, ""]] = {}
        per_voiced_frame: dict[str, Float[torch.Tensor, ""]] = {}
        for time in VALIDATION_SKETCH_TIMES:
            t = s1.new_full((s1.shape[0], 1), time)
            s_t = self._probability_path(s0, s1, t.view(-1, 1, 1))
            x_t = self._probability_path(x0, x1, t)
            _, sketch_velocity = self.vector_field.forward_joint(
                x_t, t, z, self._sketch_tokens_at(s_t, t)
            )
            estimate = s_t + (1 - time) * sketch_velocity
            terms = self._sketch_terms(estimate, s1)
            at = f"t_{round(100 * time):02d}"
            per_row |= {
                f"sketch_flow_loss/{at}": terms.total,
                f"sketch_loudness_loss/{at}": terms.loudness,
                f"sketch_centroid_loss/{at}": terms.centroid,
                f"sketch_pitch_loss/{at}": terms.pitch,
                **{f"sketch_{name}_loss/{at}": value for name, value in terms.groups.items()},
                f"sketch_pitch_transport_semitones/{at}": pitch_transport_semitones(
                    estimate,
                    s1,
                    pitch_windows=self._sketch_pitch_windows,
                    bins_per_semitone=SKETCH_PITCH_BINS_PER_SEMITONE,
                ),
            }
            estimate_bins, _ = strongest_pitch_bins(estimate[:, SKETCH_PITCH_SLICE], threshold)
            per_voiced_frame[f"sketch_pitch_rpa_{PITCH_TOLERANCE_CENTS}c/{at}"] = (
                raw_pitch_and_chroma_accuracy(target_bins, target_voiced, estimate_bins)[0]
            )
        return per_row, per_voiced_frame, int(target_voiced.sum())

    @jaxtyped(typechecker=beartype)
    def validation_step(
        self, batch: dict[str, Shaped[torch.Tensor, "batch ..."] | None], batch_idx: int
    ) -> dict[str, Shaped[torch.Tensor, ...]]:
        """Score held-out parameters, then the sketch head at the fixed sketch times.

        :param batch: Held-out batch.
        :param batch_idx: Loader position.
        :returns: The parameter metrics of the base step.
        """
        outputs = super().validation_step(batch, batch_idx)  # pyright: ignore[reportArgumentType]
        per_row, per_voiced_frame, voiced_frames = self._validation_sketch_terms(batch, batch_idx)
        self.log_dict(
            {f"val/{name}": value for name, value in per_row.items()},
            on_step=False,
            on_epoch=True,
            batch_size=outputs["preds"].shape[0],
            sync_dist=True,
        )
        if voiced_frames > 0:
            # Weighting each batch by its voiced frames makes the epoch value the pooled one.
            self.log_dict(
                {f"val/{name}": value for name, value in per_voiced_frame.items()},
                on_step=False,
                on_epoch=True,
                batch_size=voiced_frames,
                sync_dist=True,
            )
        return outputs
