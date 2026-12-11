"""What a sketch is: the control channels, their groups, and the configured spec.

A sketch is a ``(channels, frames)`` matrix of time-varying controls extracted from audio:
loudness, spectral centroid and a pitch activation block (``music``), plus a group derived from
the stored mel spectrogram (``music_mel``).

Typical usage::

    spec = resolve_sketch_controls({"num_frames": 32, "profile": "music_mel"})
    spec.layout.num_controls  # 514
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from beartype import beartype
from jaxtyping import Float, jaxtyped
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

# Model-batch key of the stacked control matrix.
SKETCH_CTRL_FIELD: str = "sketch_ctrl"
# Stored Lance struct column and its children.
SKETCH_STRUCT_FIELD: str = "sketch"
SKETCH_LOUDNESS_CHILD: str = "loudness"
SKETCH_CENTROID_CHILD: str = "centroid"
SKETCH_PITCH_CHILD: str = "pitch"
# PESTO mir-1k_g7 activation width: 128 semitones x 3 bins.
SKETCH_PITCH_BINS: int = 384
SKETCH_PITCH_BINS_PER_SEMITONE: int = 3
# Scalar tracks precede the pitch block.
NUM_SKETCH_TRACK_ROWS: int = 2
NUM_SKETCH_CONTROLS: int = NUM_SKETCH_TRACK_ROWS + SKETCH_PITCH_BINS
SKETCH_STORAGE_FRAMES: int = 32
SKETCH_LOUDNESS_ROW: int = 0
SKETCH_CENTROID_ROW: int = 1
SKETCH_PITCH_SLICE: slice = slice(NUM_SKETCH_TRACK_ROWS, NUM_SKETCH_CONTROLS)
# Mel bins of the stored ``mel_spec`` column.
MEL_SKETCH_CONTROLS: int = 128
MEL_SKETCH_GROUP: str = "mel"
MUSIC_MEL_CONTROLS: int = NUM_SKETCH_CONTROLS + MEL_SKETCH_CONTROLS

type SketchControlProfile = Literal["music", "music_mel"]


@dataclass(frozen=True)
class SketchControlLayout:
    """Define channel groups for one sketch-control profile.

    .. attribute :: profile
        Profile discriminator.
    .. attribute :: group_names
        Projection and dropout group names in channel order.
    .. attribute :: group_slices
        Non-overlapping channel slices in group order.
    """

    profile: SketchControlProfile
    group_names: tuple[str, ...]
    group_slices: tuple[slice, ...]

    @property
    def group_widths(self) -> tuple[int, ...]:
        """Return projection input widths in group order."""
        return tuple(group.stop - group.start for group in self.group_slices)

    @property
    def num_controls(self) -> int:
        """Return the required input channel count."""
        return self.group_slices[-1].stop


_MUSIC_GROUP_NAMES = (SKETCH_LOUDNESS_CHILD, SKETCH_CENTROID_CHILD, SKETCH_PITCH_CHILD)
_MUSIC_GROUP_SLICES = (
    slice(SKETCH_LOUDNESS_ROW, SKETCH_LOUDNESS_ROW + 1),
    slice(SKETCH_CENTROID_ROW, SKETCH_CENTROID_ROW + 1),
    SKETCH_PITCH_SLICE,
)
_SKETCH_CONTROL_LAYOUTS: Mapping[SketchControlProfile, SketchControlLayout] = {
    "music": SketchControlLayout(
        profile="music",
        group_names=_MUSIC_GROUP_NAMES,
        group_slices=_MUSIC_GROUP_SLICES,
    ),
    "music_mel": SketchControlLayout(
        profile="music_mel",
        group_names=(*_MUSIC_GROUP_NAMES, MEL_SKETCH_GROUP),
        group_slices=(*_MUSIC_GROUP_SLICES, slice(NUM_SKETCH_CONTROLS, MUSIC_MEL_CONTROLS)),
    ),
}


def sketch_control_layout(profile: SketchControlProfile) -> SketchControlLayout:
    """Return the channel layout for a sketch profile.

    :param profile: Profile discriminator.
    :returns: Immutable group names and channel slices.
    """
    return _SKETCH_CONTROL_LAYOUTS[profile]


class SketchControlSpec(BaseModel):
    """Select the stored sketch-control column and its token budget.

    .. attribute :: model_config
        Strict immutable Pydantic model configuration.
    .. attribute :: column
        Stored Lance struct column name.
    .. attribute :: profile
        Channel layout: ``music`` (386 channels) or ``music_mel`` (514 channels).
    .. attribute :: num_frames
        Frames per stored control row.
    .. attribute :: num_control_tokens
        Control tokens the time axis is resampled to.
    .. attribute :: pitch_zero_threshold
        Pitch activations below this zero-bin at batch preparation.
    .. attribute :: pitch_pooling
        How pitch activations reach the stored frames: their maximum, the only one here.
    """

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    column: str = Field(default=SKETCH_STRUCT_FIELD, min_length=1)
    profile: SketchControlProfile = "music"
    num_frames: PositiveInt
    num_control_tokens: PositiveInt = 32
    # Below 0 would disable binning; above 1 would zero the whole pitch block.
    pitch_zero_threshold: float = Field(default=0.1, ge=0.0, le=1.0)
    pitch_pooling: Literal["max"] = "max"

    @property
    def has_mel_group(self) -> bool:
        """Whether a group is derived from the stored ``mel_spec`` column."""
        return MEL_SKETCH_GROUP in self.layout.group_names

    @property
    def layout(self) -> SketchControlLayout:
        """Return the selected profile's channel layout."""
        return sketch_control_layout(self.profile)

    @model_validator(mode="after")
    def temporal_layout_matches_token_budget(self) -> "SketchControlSpec":
        """Reject a token budget that differs from pooled storage frames.

        :returns: The validated sketch-control specification.
        :raises ValueError: Stored frames and model token counts disagree.
        """
        if (
            self.num_frames == SKETCH_STORAGE_FRAMES
            and self.num_control_tokens != SKETCH_STORAGE_FRAMES
        ):
            raise ValueError(
                f"pooled sketch storage requires num_control_tokens={SKETCH_STORAGE_FRAMES}"
            )
        return self


type SketchControls = SketchControlSpec | Mapping[str, object] | None


def resolve_sketch_controls(sketch: SketchControls) -> SketchControlSpec | None:
    """Resolve optional sketch-control configuration from Hydra or code.

    :param sketch: ``None``, a parsed spec, or a Hydra mapping.
    :returns: Parsed spec, or ``None`` when sketch conditioning is off.
    :raises TypeError: If ``sketch`` is neither ``None``, a spec, nor a mapping.
    """
    if sketch is None or isinstance(sketch, SketchControlSpec):
        return sketch
    if not isinstance(sketch, Mapping):
        raise TypeError(f"sketch must be None, a spec, or a mapping, got {sketch!r}")
    return SketchControlSpec.model_validate(dict(sketch))


@jaxtyped(typechecker=beartype)
def pool_sketch_controls(
    controls: Float[torch.Tensor, f"batch {NUM_SKETCH_CONTROLS} frames"],
    output_frames: int = SKETCH_STORAGE_FRAMES,
) -> Float[torch.Tensor, f"batch {NUM_SKETCH_CONTROLS} output_frames"]:
    """Pool controls with track and pitch means.

    :param controls: Loudness, centroid, and pitch controls on any temporal grid.
    :param output_frames: Frames retained along the pooled time axis.
    :returns: Controls with averaged tracks and averaged pitch activations.
    :raises ValueError: The source grid is empty or output frames are nonpositive.
    """
    if controls.shape[-1] == 0 or output_frames <= 0:
        raise ValueError("Sketch pooling requires nonempty input and positive output frames")
    if controls.shape[-1] == output_frames:
        return controls.clone()
    return F.adaptive_avg_pool1d(controls, output_frames)


@jaxtyped(typechecker=beartype)
def pool_stored_sketch(
    controls: Float[torch.Tensor, f"batch {NUM_SKETCH_CONTROLS} frames"],
    output_frames: int = SKETCH_STORAGE_FRAMES,
) -> Float[torch.Tensor, f"batch {NUM_SKETCH_CONTROLS} output_frames"]:
    """Pool extracted controls onto the storage grid: tracks averaged, pitch max-pooled.

    The pooling ``SketchControlSpec.pitch_pooling`` records. Not
    :func:`pool_sketch_controls`, which averages pitch too.

    :param controls: Extracted loudness, centroid and pitch controls on the mel frame grid.
    :param output_frames: Frames of the stored grid.
    :returns: Controls as a dataset stores them.
    """
    tracks = F.adaptive_avg_pool1d(controls[:, :NUM_SKETCH_TRACK_ROWS], output_frames)
    pitch = F.adaptive_max_pool1d(controls[:, SKETCH_PITCH_SLICE], output_frames)
    return torch.cat((tracks, pitch), dim=1)
