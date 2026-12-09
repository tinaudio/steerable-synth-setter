"""The method: a conditional flow-matching LightningModule over synth parameters.

Training regresses the straight-line velocity ``x1 - x0`` between Gaussian noise ``x0`` and the
target parameter vector ``x1`` at a uniformly sampled time, conditioned on the encoded mel and,
on the sketch paths, on sketch control tokens. Inference integrates the learnt field from noise
with RK4 (or Euler, ``sample_method``) under classifier-free guidance: two branches without a
sketch, three with one.

The three experiments differ only in ``sketch_controls``:

- baseline: ``None``. Content is dropped with one 10% draw.
- sketch: 386 control channels in three groups (loudness, centroid, pitch).
- sketch-mel: the same plus a 128-channel mel group (514 channels, four groups).

On the sketch paths every group and the content stream are dropped independently, and a
further global draw drops everything at once, so content is absent about 19% of the time.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final, Literal

import torch
from beartype import beartype
from jaxtyping import Bool, Float, Shaped, jaxtyped
from lightning import LightningModule
from lightning.pytorch.utilities import grad_norm

from synth_setter.metrics import (
    BestSwapParamMSE,
    NumberGroupOptimalAssignmentParamMSE,
    midi_pitch_residuals,
)
from synth_setter.networks import SketchControlTokens
from synth_setter.params import SURGE_SIMPLE_PARAM_SPEC
from synth_setter.sketch import SKETCH_CTRL_FIELD, SketchControls, resolve_sketch_controls
from synth_setter.utils import install_dynamo_typecheck_bypass

_BATCH_SHAPE = "batch"
_BATCH_ANY_SHAPE = "batch ..."
_BATCH_TIME_SHAPE = "batch 1"
_PARAM_SHAPE = "params"
_SampleBatch = Mapping[str, Shaped[torch.Tensor, _BATCH_ANY_SHAPE] | None]


@jaxtyped(typechecker=beartype)
def _normalize_cfg_strength(value: object, name: str) -> float:
    """Widen a composed guidance scale to the ``float`` the jaxtyped sampling boundary requires.

    Hydra composes a bare CLI ``0``/``1``/``2`` as ``int``, which then reaches sampling
    unchanged and fails the first validation batch rather than the override (#3023).

    :param value: Composed guidance scale.
    :param name: Hyperparameter name, quoted in the error.
    :returns: ``value`` as a float.
    :raises TypeError: If ``value`` is boolean or not a real number.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    return float(value)


_FIXED_TIME_PERCENT_CENTERS = tuple(range(5, 100, 10))


# torch 2.11 Inductor's loop reordering after fusion reads stale memory in stacked
# transformer training graphs: the AST's bf16 output turns to garbage rows on some steps.
_INDUCTOR_OPTIONS: Final = {"loop_ordering_after_fusion": False}


@dataclass(frozen=True)
class ConditioningKeepMasks:
    """Positive keep state for every identity-bearing conditioning stream.

    .. attribute :: content
       Content-conditioning keep state shaped ``(batch,)``.
    .. attribute :: sketch_groups
       Per-sketch-group keep state shaped ``(batch, 3)``.
    """

    content: Bool[torch.Tensor, _BATCH_SHAPE]
    sketch_groups: Bool[torch.Tensor, "batch groups"]


@dataclass(frozen=True)
class ControlTokenBranches:
    """Full-sketch and PE-only control-token states for CFG sampling.

    .. attribute :: conditional
       Full sketch-control tokens used by sketch-only and content-plus-sketch branches.
    .. attribute :: unconditional
       PE-only tokens used by the unconditional branch.
    """

    conditional: Float[torch.Tensor, "batch tokens d_model"]
    unconditional: Float[torch.Tensor, "batch tokens d_model"]


@dataclass(frozen=True)
class TrainStepOutputs:
    """Loss terms produced by one training step.

    .. attribute :: loss
       Flow-matching loss.
    .. attribute :: per_param_flow_mse
       Velocity MSE for each encoded parameter column.
    .. attribute :: per_param_endpoint_mse
       One-step endpoint MSE for each encoded parameter column.
    .. attribute :: penalty
       Vector-field regularization penalty.
    """

    loss: torch.Tensor
    per_param_flow_mse: Float[torch.Tensor, _PARAM_SHAPE]
    per_param_endpoint_mse: Float[torch.Tensor, _PARAM_SHAPE]
    penalty: torch.Tensor


type _TimeField = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
type SampleMethod = Literal["rk4", "euler"]


@jaxtyped(typechecker=beartype)
def joint_cfg_velocity(
    conditional_field: _TimeField,
    unconditional_field: _TimeField,
    cfg_strength: float,
) -> _TimeField:
    """Build one joint two-branch classifier-free-guidance velocity.

    :param conditional_field: Content-plus-sketch conditional time field.
    :param unconditional_field: Unconditional time field.
    :param cfg_strength: Joint classifier-free-guidance scale.
    :returns: Two-argument guided velocity field.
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
    """Build a three-branch field with independent sketch and content guidance.

    :param unconditional_field: Field without content or sketch controls.
    :param sketch_field: Field conditioned only on sketch controls.
    :param content_sketch_field: Field conditioned on content and sketch controls.
    :param sketch_cfg_strength: Guidance scale for adding sketch controls.
    :param content_cfg_strength: Guidance scale for adding content conditioning.
    :returns: Two-argument guided velocity field.
    """

    @jaxtyped(typechecker=beartype)
    def guided(
        x: Shaped[torch.Tensor, "batch ..."],
        t: Shaped[torch.Tensor, "batch 1"],
    ) -> Shaped[torch.Tensor, "batch ..."]:
        """Evaluate each branch once and combine its guidance delta.

        :param x: Shared trajectory point evaluated by every branch.
        :param t: Shared flow time evaluated by every branch.
        :returns: Unconditional velocity plus separately scaled sketch and content deltas.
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
    """Bind content and optional control tokens into classifier-free-guidance branches.

    :param field: Model velocity field.
    :param conditioning: Encoded content conditioning for the conditional branch.
    :param cfg_strength: Classifier-free-guidance scale for content conditioning.
    :param sketch_cfg_strength: Guidance scale for sketch controls; unused without them.
    :param control_tokens: Complete full-sketch and PE-only control-token state.
    :returns: Two-argument guided velocity field.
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
    """Bind one CFG branch's conditioning into a two-argument time field.

    :param field: Model velocity field.
    :param conditioning: Encoded content conditioning, or ``None`` for the
        unconditional branch.
    :param control_tokens: This branch's control tokens, or ``None`` without sketch support.
    :returns: Two-argument velocity field over parameter state and time.
    """

    @jaxtyped(typechecker=beartype)
    def evaluate(
        x: Shaped[torch.Tensor, "batch ..."],
        t: Shaped[torch.Tensor, "batch 1"],
    ) -> Shaped[torch.Tensor, "batch ..."]:
        """Evaluate one bound guidance branch.

        :param x: Shared trajectory point.
        :param t: Shared flow time.
        :returns: Raw field output.
        """
        return (
            field(x, t, conditioning)
            if control_tokens is None
            else field(x, t, conditioning, control_tokens=control_tokens)
        )

    return evaluate


@jaxtyped(typechecker=beartype)
def rk4_step(
    f: _TimeField,
    x: Float[torch.Tensor, "batch params"],
    t: Float[torch.Tensor, "batch 1"],
    dt: float | Float[torch.Tensor, "batch 1"],
) -> Float[torch.Tensor, "batch params"]:
    """Advance a two-argument time field by one classical RK4 step.

    :param f: Time field accepting only parameter state and time.
    :param x: Current parameter state.
    :param t: Current flow time.
    :param dt: Integration step in warped time.
    :returns: Parameter state after one RK4 step.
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
    """Advance a two-argument time field by one explicit Euler step.

    :param f: Time field accepting only parameter state and time.
    :param x: Current parameter state.
    :param t: Current flow time.
    :param dt: Integration step in warped time.
    :returns: Parameter state after one Euler step.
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

    :param velocity: Two-argument time field over parameter state and time.
    :param noise: Initial state shaped ``(batch, params)``.
    :param steps: Number of equal integration steps.
    :param method: Integrator applied at every step.
    :returns: Terminal parameter state.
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
    """Flow-matching LightningModule for VST parameter prediction (CFG + ODE sampling)."""

    def __init__(
        self,
        encoder: torch.nn.Module,
        vector_field: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        # Keyword-only: a stale positional caller would silently train at a bogus width.
        *,
        num_params: int,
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
        compile: bool = False,
    ) -> None:
        """Wire the encoder/vector-field and persist the flow-matching hyperparameters.

        :param encoder: Mel encoder producing the content conditioning.
        :param vector_field: Network predicting the flow velocity field.
        :param optimizer: ``functools.partial``-style optimizer factory (Hydra
            ``_partial_: true``); invoked in :meth:`configure_optimizers`.
        :param scheduler: ``functools.partial``-style scheduler factory.
        :param num_params: Parameter-vector width the field operates on.
        :param sketch_controls: Optional sketch-control spec enabling control-token
            injection into the vector field.
        :param sample_method: Integrator for validation, test and prediction sampling;
            the ``*_sample_steps`` counts are its steps.
        :param sketch_dropout_rate: Independent per-sketch-group drop probability.
        :param all_conditioning_dropout_rate: Probability of dropping content and
            every sketch group in one global event.
        :param cfg_dropout_rate: Independent content-conditioning drop probability
            during training (CFG).
        :param validation_sample_steps: RK4 integration steps used at validation.
        :param validation_cfg_strength: Content guidance strength at validation.
        :param validation_sketch_cfg_strength: Sketch guidance strength at validation.
        :param test_sample_steps: RK4 integration steps used at test.
        :param test_cfg_strength: Content guidance strength at test and prediction.
        :param test_sketch_cfg_strength: Sketch guidance strength at test and prediction.
        :param compile: Whether to compile the encoder and vector field during fit setup.
        :raises ValueError: The parameter spec width differs from ``num_params``.
        """
        super().__init__()
        if SURGE_SIMPLE_PARAM_SPEC.encoded_width != num_params:
            raise ValueError(
                f"surge_simple encoded width {SURGE_SIMPLE_PARAM_SPEC.encoded_width} "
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

        self._param_spec = SURGE_SIMPLE_PARAM_SPEC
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

    def _sample_time(self, n: int, device: torch.device) -> torch.Tensor:
        return torch.rand(n, 1, device=device)

    def _probability_path(
        self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """Interpolate between noise and data along the rectified path.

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
        """Draw independent stream keeps and apply the global all-drop event (sketch paths only).

        :param batch_size: Rows in the current batch.
        :param device: Device the masks are drawn on.
        :returns: Positive content and per-sketch-group keep masks.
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
        """Encode the content stream and apply this step's sampled dropout policy.

        :param batch: Model batch carrying content conditioning, plus ``sketch_ctrl``
            whenever a sketch spec is configured.
        :returns: Post-dropout conditioning, and sketch control tokens (``None`` without a
            configured spec).
        """
        conditioning = self.encoder(self._mel_from_batch(batch))
        if conditioning.shape[1] > 1 and self._is_trainer_logging_step():
            self._log_slot_cosine(conditioning.detach())
        if self.sketch_tokens is None:
            # Legacy path: apply_dropout draws its own mask, keeping the no-sketch
            # RNG stream identical to runs from before sketch support.
            z, _ = self.vector_field.apply_dropout(conditioning, self.hparams.cfg_dropout_rate)
            return z, None

        keep = self._sample_conditioning_keep_masks(conditioning.shape[0], conditioning.device)
        z, _ = self.vector_field.apply_dropout(conditioning, keep_mask=keep.content)
        return z, self.sketch_tokens(batch[SKETCH_CTRL_FIELD], keep.sketch_groups)

    @jaxtyped(typechecker=beartype)
    def _control_token_branches_from_batch(
        self, batch: _SampleBatch
    ) -> ControlTokenBranches | None:
        """Build complete full-sketch and PE-only control branches for inference.

        :param batch: Model batch carrying sketch controls when configured.
        :returns: Both control-token branches, or ``None`` without sketch support.
        :raises ValueError: The active sketch-control field is ``None``.
        """
        if self.sketch_tokens is None:
            return None
        controls = batch[SKETCH_CTRL_FIELD]
        if controls is None:
            raise ValueError("batch sketch_ctrl field must contain a tensor")
        keep = torch.ones(
            controls.shape[0],
            len(self.sketch_tokens.layout.group_names),
            dtype=torch.bool,
            device=controls.device,
        )
        return ControlTokenBranches(
            conditional=self.sketch_tokens(controls, keep),
            unconditional=self.sketch_tokens.unconditional(controls.shape[0]),
        )

    @jaxtyped(typechecker=beartype)
    def _is_trainer_logging_step(self) -> bool:
        """Whether this step falls on Lightning's own logging cadence.

        :returns: True on the logging cadence; False when detached from a trainer.
        """
        # self.trainer raises when detached, so the private attribute is the only probe
        # that works for direct _train_step calls outside a fit loop.
        if self._trainer is None:
            return False
        every = self.trainer.log_every_n_steps
        return every > 0 and self.trainer.global_step % every == 0

    @jaxtyped(typechecker=beartype)
    def _log_slot_cosine(self, conditioning: Float[torch.Tensor, "batch slots dim"]) -> None:
        """Log how far apart the per-layer conditioning slots sit before dropout.

        A value approaching one means nominally separate slots have converged to the same read, so
        the extra slots carry nothing the field's layers can distinguish.

        :param conditioning: Detached layerwise conditioning.
        """
        slots = torch.nn.functional.normalize(conditioning, dim=-1)
        gram = slots @ slots.transpose(-2, -1)
        count = gram.shape[-1]
        off_diagonal = gram.sum(dim=(-2, -1)) - gram.diagonal(dim1=-2, dim2=-1).sum(-1)
        mean = (off_diagonal / (count * (count - 1))).mean()
        self.log("train/slot_cosine", mean, on_step=True, on_epoch=False)

    def _train_step(self, batch: dict[str, torch.Tensor]) -> TrainStepOutputs:
        """Run one training forward pass and assemble every term the logger consumes.

        :param batch: Batch carrying mel, params, noise, and sketch controls when configured.
        :returns: Flow loss, its per-parameter breakdowns, and the regularization penalty.
        """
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
        return outputs.loss + outputs.penalty

    @jaxtyped(typechecker=beartype)
    def _accumulate_param_mse(self, outputs: TrainStepOutputs, batch_size: int) -> None:
        """Add one step's per-parameter errors to the epoch totals.

        One vector add per series per step, with no read-back: logging each parameter's mean every
        step costs hundreds of tiny kernels and logger updates.

        :param outputs: This step's loss terms.
        :param batch_size: Rows the step's means were taken over, the epoch mean's weight.
        """
        step = torch.stack((outputs.per_param_flow_mse, outputs.per_param_endpoint_mse))
        step = step.detach().float() * batch_size
        self._epoch_param_mse = (
            step if self._epoch_param_mse is None else self._epoch_param_mse + step
        )
        self._epoch_param_mse_rows += batch_size

    @jaxtyped(typechecker=beartype)
    def on_train_epoch_start(self) -> None:
        """Start the epoch's per-parameter error totals from zero."""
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
        """Integrate the guided field from ``noise`` conditioned on ``mel``.

        :param mel: Normalised mel spectrogram.
        :param noise: Initial state shaped ``(batch, num_params)``.
        :param steps: Integration steps.
        :param cfg_strength: Content guidance scale.
        :param sketch_cfg_strength: Sketch guidance scale.
        :param control_tokens: Both control-token branches, or ``None`` without a sketch.
        :returns: Sampled model-space parameters.
        """
        guided_velocity = build_guided_velocity(
            self.vector_field,
            self.encoder(mel),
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
    ) -> Float[torch.Tensor, "batch params"]:
        """Sample model-space parameters from explicit reusable noise.

        :param batch: Model batch carrying content and sketch conditioning.
        :param noise: Float32 initial state shaped ``(batch, num_params)``.
        :param content_cfg_strength: Non-negative content guidance scale.
        :param sketch_cfg_strength: Non-negative sketch guidance scale.
        :param sample_steps: Positive integration steps, or the checkpoint test default.
        :returns: Sampled model-space parameter rows.
        :raises ValueError: Noise, guidance, or integration steps violate the checkpoint contract.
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
            control_tokens=self._control_token_branches_from_batch(batch),
        )

    @jaxtyped(typechecker=beartype)
    def _log_validation_pitch_residuals(
        self,
        predicted: Float[torch.Tensor, "batch params"],
        target: Float[torch.Tensor, "batch params"],
    ) -> None:
        """Log row-weighted signed pitch residual means in semitones.

        :param predicted: Sampled model-space parameter vectors.
        :param target: Ground-truth model-space parameter vectors.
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
        """Score one-step endpoints at fixed time centers with conditional inference.

        :param batch: Held-out batch carrying targets and conditioning.
        :param noise: Fixed initial state reused at every center; defaults to batch noise.
        :returns: Per-center unweighted MSE and their equal-bin mean.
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
        """Accumulate fixed-time endpoint diagnostics with row-aware DDP reduction.

        :param stage: Evaluation split namespace.
        :param batch: Held-out batch.
        :param noise: Fixed initial state shared across all time centers.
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
        if stage == "val":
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
        # on_step values are dropped off the logging cadence, and every norm is a read-back.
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
        """Reject a non-finite gradient before clipping rescales every parameter by NaN.

        ``clip_grad_norm_`` defaults to ``error_if_nonfinite=False``, so one overflowing
        row turns the total norm into NaN and poisons all weights; the failure then
        surfaces a step later as a diverged parameter estimate. Runs under 32-bit
        precision only — an AMP ``GradScaler`` produces transient infs by design.

        :param optimizer: Optimizer whose gradients are about to be clipped.
        :param gradient_clip_val: Clip threshold Lightning resolves from the trainer.
        :param gradient_clip_algorithm: Clip algorithm Lightning resolves from the trainer.
        :raises ValueError: The total gradient norm is not finite: some gradient is non-finite,
            or the norm itself overflows.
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
