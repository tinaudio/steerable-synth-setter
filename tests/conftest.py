"""Shared fixtures: the on-disk dataset and helpers that run the real entrypoints."""

import csv
import importlib.util
import os
import shutil
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_module
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

from synth_setter.train import train
from synth_setter.utils import close_loggers
from tests.fixture import write_dataset

PATHS = ("baseline", "sketch", "sketch_mel")
REPO_ROOT = Path(__file__).resolve().parents[1]
# The wclap tests need module.wasm (`make wclap-module`), the bridge (`make wclap-bridge`), Node.
WCLAP_MODULE = os.environ.get(
    "SYNTH_SETTER_WCLAP_MODULE", str(REPO_ROOT / "wclap" / "module.wasm")
)
NODE = os.environ.get("SYNTH_SETTER_NODE", "node")
WCLAP_OVERRIDES = (
    "render.backend=wclap",
    f"render.wclap.module_path={WCLAP_MODULE}",
    f"render.wclap.node_path={NODE}",
)
# Set in CI: an unavailable wclap backend fails instead of skipping.
_REQUIRE_WCLAP_ENV = "SYNTH_SETTER_REQUIRE_WCLAP"

# Local runs execute the model on the GPU; CI has none.
ACCELERATOR = "gpu" if torch.cuda.is_available() else "cpu"

# An unbounded pool oversubscribes shared runners.
torch.set_num_threads(min(4, os.cpu_count() or 1))


def _wclap_unavailable() -> str | None:
    """Name what the wclap backend lacks on this machine.

    :returns: Skip reason, or ``None`` when Node, the module and the bridge bundle exist.
    """
    if shutil.which(NODE) is None:
        return f"Node.js {NODE!r} not found (set SYNTH_SETTER_NODE)"
    if not Path(WCLAP_MODULE).is_file():
        return f"{WCLAP_MODULE} does not exist (run `make wclap-module`)"
    if not (REPO_ROOT / "third_party" / "opendaw" / "opendaw-bridge.mjs").is_file():
        return "the openDAW bridge bundle is not built (run `make wclap-bridge`)"
    return None


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip rendering tests whose engine is not available on this machine.

    :param items: Collected tests.
    :raises pytest.UsageError: The wclap backend is required here and unavailable.
    """
    unavailable = {}
    if importlib.util.find_spec("surgepy") is None:
        unavailable["requires_surgepy"] = "surgepy is not installed"
    wclap_reason = _wclap_unavailable()
    if wclap_reason is not None:
        if os.environ.get(_REQUIRE_WCLAP_ENV):
            raise pytest.UsageError(f"{_REQUIRE_WCLAP_ENV} is set, but {wclap_reason}")
        unavailable["requires_wclap"] = wclap_reason
    for item in items:
        for marker, reason in unavailable.items():
            if marker in item.keywords:
                item.add_marker(pytest.mark.skip(reason=reason))


@pytest.fixture(autouse=True)
def _wandb_offline(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep W&B offline and finish each test's run, which a later ``WandbLogger`` would reuse.

    :param monkeypatch: Pytest monkeypatch fixture. :yields: Control to the test.
    """
    monkeypatch.setenv("WANDB_MODE", "offline")
    yield
    close_loggers()


@pytest.fixture(scope="session")
def dataset_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write the tiny dataset once per test session.

    :param tmp_path_factory: Pytest session temp factory.
    :returns: Dataset root directory.
    """
    return write_dataset(tmp_path_factory.mktemp("dataset"))


def compose_cfg(config_name: str, output_dir: Path, overrides: Sequence[str]) -> DictConfig:
    """Compose an entrypoint config as the CLI would, with a pinned output directory.

    :param config_name: ``train`` or ``eval``.
    :param output_dir: Run directory standing in for Hydra's runtime output dir.
    :param overrides: Hydra overrides.
    :returns: Composed config.
    """
    GlobalHydra.instance().clear()
    with initialize_config_module("synth_setter.configs", version_base="1.3"):
        return compose(
            f"{config_name}.yaml",
            overrides=[
                *overrides,
                f"paths.output_dir={output_dir}",
                f"paths.root_dir={output_dir}",
            ],
        )


def read_metrics(run_dir: Path) -> dict[str, list[tuple[int, float]]]:
    """Read a run's CSV logger output as ``{metric: [(step, value), ...]}``.

    :param run_dir: Run output directory.
    :returns: Every logged series in step order.
    """
    series: dict[str, list[tuple[int, float]]] = {}
    with (run_dir / "csv" / "version_0" / "metrics.csv").open() as handle:
        for row in csv.DictReader(handle):
            for key, value in row.items():
                if key not in ("step", "epoch") and value != "":
                    series.setdefault(key, []).append((int(row["step"]), float(value)))
    return series


@pytest.fixture(scope="session")
def run_training(
    dataset_root: Path, tmp_path_factory: pytest.TempPathFactory
) -> Callable[..., Path]:
    """Return a function that trains one path with the smoke config and returns its run dir.

    :param dataset_root: Tiny dataset.
    :param tmp_path_factory: Pytest session temp factory.
    :returns: ``run(path, *overrides) -> run_dir``.
    """

    def run(path: str, *overrides: str) -> Path:
        output_dir = tmp_path_factory.mktemp(f"train-{path}")
        cfg = compose_cfg(
            "train",
            output_dir,
            [
                f"experiment={path}",
                "debug=smoke",
                f"datamodule.dataset_root={dataset_root}",
                *overrides,
            ],
        )
        torch.set_float32_matmul_precision(cfg.float32_matmul_precision)
        train(cfg)
        return output_dir

    return run


@pytest.fixture(scope="session")
def trained_runs(run_training: Callable[..., Path]) -> dict[str, Path]:
    """Train each of the three paths once and share the run directories.

    :param run_training: Training helper.
    :returns: Run directory per path.
    """
    return {path: run_training(path) for path in PATHS}
