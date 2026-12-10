"""The validation audio probe renders and scores on local disk without touching training."""

import json
import math
import time
from collections.abc import Callable
from pathlib import Path

import lance
import pandas as pd
import pytest
import torch

from tests.conftest import PRESET_OVERRIDE, WCLAP_OVERRIDES, read_metrics

pytestmark = pytest.mark.requires_surgepy

_SHORT = ("trainer.max_steps=6", "trainer.min_steps=6", "trainer.val_check_interval=6")
_PROBE_ON = (
    "training.val_audio_probe=true",
    "training.val_audio_probe_samples=2",
    PRESET_OVERRIDE,
)
_PROBE_TIMEOUT_SECONDS = 600


def _wait_for(path: Path) -> None:
    # The probe runs on a background thread and outlives the fit that launched it.
    deadline = time.monotonic() + _PROBE_TIMEOUT_SECONDS
    while not path.is_file():
        assert time.monotonic() < deadline, f"probe never wrote {path}"
        time.sleep(1.0)


@pytest.fixture(scope="module")
def probe_runs(run_training: Callable[..., Path]) -> dict[str, Path]:
    """Train sketch-mel twice from one seed, with the probe on and off.

    :param run_training: Training helper.
    :returns: Run directories keyed ``on`` / ``off``.
    """
    return {
        "on": run_training("sketch_mel", *_SHORT, *_PROBE_ON),
        "off": run_training("sketch_mel", *_SHORT),
    }


def test_probe_writes_renders_audio_metrics_and_sketch_adherence(
    probe_runs: dict[str, Path],
) -> None:
    probe_dir = probe_runs["on"] / "val_audio_probe" / "step-6"
    _wait_for(probe_dir / "metrics" / "sketch_adherence.json")
    _wait_for(probe_dir / "mismatched" / "metrics" / "sketch_adherence.json")

    for condition in (probe_dir, probe_dir / "mismatched"):
        staged = lance.dataset(str(condition / "predictions" / "predictions.lance"))
        assert staged.to_table(columns=["source_row"])["source_row"].to_pylist() == [0, 1]
        samples = sorted((condition / "audio").glob("sample_*"))
        assert len(samples) == 2
        assert all((s / name).is_file() for s in samples for name in ("pred.wav", "target.wav"))
        aggregated = pd.read_csv(condition / "metrics" / "aggregated_metrics.csv", index_col=0)
        assert {"mss", "wmfcc", "sot", "rms"} <= set(aggregated.index)
        assert bool(aggregated["mean"].map(math.isfinite).all())
        adherence = json.loads((condition / "metrics" / "sketch_adherence.json").read_text())
        assert adherence and all(math.isfinite(value) for value in adherence.values())


@pytest.mark.requires_wclap
def test_probe_renders_and_scores_through_the_wclap_backend(
    run_training: Callable[..., Path],
) -> None:
    run = run_training("sketch_mel", *_SHORT, *_PROBE_ON, *WCLAP_OVERRIDES)
    probe_dir = run / "val_audio_probe" / "step-6"
    _wait_for(probe_dir / "metrics" / "sketch_adherence.json")

    assert len(sorted((probe_dir / "audio").glob("sample_*/pred.wav"))) == 2
    aggregated = pd.read_csv(probe_dir / "metrics" / "aggregated_metrics.csv", index_col=0)
    assert bool(aggregated["mean"].map(math.isfinite).all())


def test_probe_does_not_change_the_training_run(probe_runs: dict[str, Path]) -> None:
    on, off = read_metrics(probe_runs["on"]), read_metrics(probe_runs["off"])

    assert on["train/loss_step"] == off["train/loss_step"]
    assert on["val/param_mse"] == off["val/param_mse"]
    weights = [
        torch.load(run / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=False)[
            "state_dict"
        ]
        for run in (probe_runs["on"], probe_runs["off"])
    ]
    assert all(torch.equal(weights[0][key], weights[1][key]) for key in weights[0])
