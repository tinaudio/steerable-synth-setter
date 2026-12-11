"""The eval entrypoint scores a trained checkpoint and, with SurgePy, renders and scores audio."""

import json
import math
from pathlib import Path

import pytest
from hydra.errors import InstantiationException

from synth_setter.eval import evaluate
from tests.conftest import PATHS, WCLAP_OVERRIDES, compose_cfg


def _eval_cfg(path: str, run_dir: Path, dataset_root: Path, output_dir: Path, *overrides: str):
    return compose_cfg(
        "eval",
        output_dir,
        [
            f"experiment={path}",
            "debug=smoke",
            f"datamodule.dataset_root={dataset_root}",
            f"ckpt_path={run_dir / 'checkpoints' / 'last.ckpt'}",
            *overrides,
        ],
    )


@pytest.mark.parametrize("path", PATHS)
def test_test_mode_writes_finite_parameter_metrics(
    path: str, trained_runs: dict[str, Path], dataset_root: Path, tmp_path: Path
) -> None:
    evaluate(_eval_cfg(path, trained_runs[path], dataset_root, tmp_path))

    metrics = json.loads((tmp_path / "metrics" / "metrics.json").read_text())
    expected = {
        "test/param_mse",
        "test/param_mse_best_swap",
        "test/param_mse_number_group_optimal_assignment",
        "test/velocity_endpoint_mse/equal_bin_mean",
        "test/velocity_endpoint_mse/t_05",
        "test/velocity_endpoint_mse/t_95",
    }
    assert expected <= metrics.keys()
    assert all(math.isfinite(metrics[key]) for key in expected)
    # Trained on this data, the model beats a sample that ignores the target (4/3).
    assert metrics["test/param_mse"] < 1.0


def test_seeded_evaluation_is_repeatable(
    trained_runs: dict[str, Path], dataset_root: Path, tmp_path: Path
) -> None:
    results = []
    for name in ("first", "second"):
        output_dir = tmp_path / name
        output_dir.mkdir()
        evaluate(_eval_cfg("sketch", trained_runs["sketch"], dataset_root, output_dir, "seed=7"))
        results.append(json.loads((output_dir / "metrics" / "metrics.json").read_text()))

    assert results[0] == results[1]


def test_euler_sample_method_changes_the_seeded_test_metrics(
    trained_runs: dict[str, Path], dataset_root: Path, tmp_path: Path
) -> None:
    results = {}
    for method in ("rk4", "euler"):
        output_dir = tmp_path / method
        output_dir.mkdir()
        evaluate(
            _eval_cfg(
                "sketch",
                trained_runs["sketch"],
                dataset_root,
                output_dir,
                "seed=7",
                f"model.sample_method={method}",
            )
        )
        metrics = json.loads((output_dir / "metrics" / "metrics.json").read_text())
        results[method] = metrics["test/param_mse"]

    assert all(math.isfinite(value) for value in results.values())
    assert results["euler"] != results["rk4"]


def test_unknown_sample_method_is_rejected_before_sampling(
    trained_runs: dict[str, Path], dataset_root: Path, tmp_path: Path
) -> None:
    cfg = _eval_cfg(
        "baseline", trained_runs["baseline"], dataset_root, tmp_path, "model.sample_method=heun"
    )

    with pytest.raises(InstantiationException, match="sample_method must be one of"):
        evaluate(cfg)


@pytest.mark.parametrize(
    "backend_overrides",
    [
        pytest.param((), marks=pytest.mark.requires_surgepy, id="surgepy"),
        pytest.param(WCLAP_OVERRIDES, marks=pytest.mark.requires_wclap, id="wclap"),
    ],
)
def test_predict_mode_renders_and_scores_audio(
    trained_runs: dict[str, Path],
    dataset_root: Path,
    tmp_path: Path,
    backend_overrides: tuple[str, ...],
) -> None:
    cfg = _eval_cfg(
        "sketch_mel",
        trained_runs["sketch_mel"],
        dataset_root,
        tmp_path,
        "mode=predict",
        "evaluation.render_vst=true",
        "evaluation.compute_metrics=true",
        *backend_overrides,
    )

    evaluate(cfg)

    assert (tmp_path / "predictions" / "pred-0.pt").is_file()
    samples = sorted((tmp_path / "audio").glob("sample_*"))
    assert len(samples) == 8
    assert all(
        (sample / name).is_file() for sample in samples for name in ("pred.wav", "target.wav")
    )
    metrics = json.loads((tmp_path / "metrics" / "metrics.json").read_text())
    audio = {key: value for key, value in metrics.items() if key.startswith("audio/")}
    assert {
        "audio/mss_mean",
        "audio/wmfcc_mean",
        "audio/sot_mean",
        "audio/rms_mean",
    } <= audio.keys()
    assert all(math.isfinite(value) for value in audio.values())


@pytest.mark.requires_surgepy
def test_predict_mode_renders_every_sample_with_a_worker_pool(
    trained_runs: dict[str, Path], dataset_root: Path, tmp_path: Path
) -> None:
    cfg = _eval_cfg(
        "sketch_mel",
        trained_runs["sketch_mel"],
        dataset_root,
        tmp_path,
        "mode=predict",
        "evaluation.render_vst=true",
        "evaluation.render_workers=2",
    )

    evaluate(cfg)

    samples = sorted((tmp_path / "audio").glob("sample_*"))
    assert len(samples) == 8
    assert all(
        (sample / name).is_file() for sample in samples for name in ("pred.wav", "target.wav")
    )
