"""SurgePy renders the surge_simple patch into audio of the dataset's shape."""

from pathlib import Path

import numpy as np
import pytest

from synth_setter.params import SURGE_SIMPLE_PARAM_SPEC, require_note_params
from synth_setter.render import RenderConfig, SurgePyRenderer

pytestmark = pytest.mark.requires_surgepy

_REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def renderer() -> SurgePyRenderer:
    """Build the renderer the probe and eval use, against the committed preset.

    :returns: Renderer for 4 s of stereo audio at 44.1 kHz.
    """
    return SurgePyRenderer(
        RenderConfig(
            sample_rate=44100,
            channels=2,
            velocity=100,
            signal_duration_seconds=4.0,
            plugin_state_path=str(_REPO_ROOT / "presets" / "surge-simple.fxp"),
            synth_version="1.3.master.f7b97c68",
        )
    )


def _render(renderer: SurgePyRenderer, seed: int) -> np.ndarray:
    synth_params, note_params = SURGE_SIMPLE_PARAM_SPEC.sample(np.random.default_rng(seed))
    note = require_note_params(note_params)
    return renderer.render(synth_params, note["pitch"], 100, note["note_start_and_end"])


def test_render_has_dataset_shape_and_is_finite(renderer: SurgePyRenderer) -> None:
    audio = _render(renderer, seed=0)

    assert audio.shape == (2, 176_400)
    assert audio.dtype == np.float32
    assert np.isfinite(audio).all()
    assert np.abs(audio).max() <= 1.0


def test_some_sampled_patch_is_audible(renderer: SurgePyRenderer) -> None:
    peaks = [float(np.abs(_render(renderer, seed)).max()) for seed in range(4)]

    assert max(peaks) > 1e-3, peaks


def test_different_patches_render_different_audio(renderer: SurgePyRenderer) -> None:
    # Surge is not bit-reproducible across renders of one patch, so "same patch, same
    # bytes" is not a property this test can claim; distinct patches differing is.
    first, second = _render(renderer, seed=0), _render(renderer, seed=1)

    assert not np.array_equal(first, second)
