"""The joint-sketch objective reproduces the full repository's loss and trains end to end.

``tests/data/native_joint_mel_loss.npz`` is the full repository's ``_train_step`` on the tiny
``native_joint_mel`` checkpoint (``scripts/models/joint_loss_fixture.py``): same weights, same
batch, same global seed, so every random draw of the step lines up.
"""

import importlib.util
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch

from synth_setter.model import JointSketchFlowMatchingModule, VSTFlowMatchingModule
from synth_setter.networks import JointSketchDiT
from tests.conftest import read_metrics

_DATA = Path(__file__).parent / "data"
_FIXTURE_SCRIPT = Path(__file__).parents[1] / "scripts" / "models" / "joint_loss_fixture.py"
# The record's own sketch-objective hyperparameters; the rest are the base module's.
_JOINT_HPARAMS = (
    "sketch_time_weights",
    "sketch_loss_weight",
    "param_loss_weight",
    "sketch_pitch_windows",
    "sketch_pitch_time_weight",
)


def _fixture_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("joint_loss_fixture", _FIXTURE_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _native_joint_module(cfg_dropout_rate: float) -> JointSketchFlowMatchingModule:
    """Build this repository's joint module with the native checkpoint's weights and settings.

    :param cfg_dropout_rate: Content dropout of the recorded step.
    :returns: The module in training mode.
    """
    path = _DATA / "native_joint_mel.ckpt"
    stored = torch.load(path, map_location="cpu", weights_only=False)["hyper_parameters"]
    loaded = VSTFlowMatchingModule.load_from_checkpoint(
        path, map_location="cpu", weights_only=False
    )
    field = loaded.vector_field
    assert isinstance(field, JointSketchDiT)
    model = JointSketchFlowMatchingModule(
        loaded.encoder,
        field,
        partial(torch.optim.Adam, lr=1e-4),
        partial(torch.optim.lr_scheduler.CosineAnnealingLR, T_max=10),
        num_params=stored["num_params"],
        sketch_controls=stored["sketch_controls"],
        sketch_dropout_rate=stored["sketch_dropout_rate"],
        all_conditioning_dropout_rate=stored["all_conditioning_dropout_rate"],
        cfg_dropout_rate=cfg_dropout_rate,
        validation_sketch_cfg_strength=stored["validation_sketch_cfg_strength"],
        test_sketch_cfg_strength=stored["test_sketch_cfg_strength"],
        **{name: stored[name] for name in _JOINT_HPARAMS},
    )
    model.load_state_dict(loaded.state_dict())
    return model.train()


def test_joint_train_step_with_native_weights_and_draws_matches_full_repository_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = _fixture_script()
    record = np.load(_DATA / "native_joint_mel_loss.npz")
    batch = script.joint_batch(script.ROWS, script.BATCH_SEED)
    assert script.batch_digest(batch) == str(record["batch_sha256"])
    model = _native_joint_module(script.CFG_DROPOUT_RATE)
    logged: dict[str, float] = {}

    def capture(name: str, value: torch.Tensor, *_: object, **__: object) -> None:
        logged[name] = float(value)

    monkeypatch.setattr(model, "log", capture)
    monkeypatch.setattr(
        model, "log_dict", lambda values, **_: [capture(k, v) for k, v in values.items()]
    )
    monkeypatch.setattr(model, "_is_trainer_logging_step", lambda: True)

    torch.manual_seed(script.TORCH_SEED)
    outputs = model._train_step({name: torch.from_numpy(value) for name, value in batch.items()})

    recorded_terms = {
        key.removeprefix("logged:").replace(":", "/"): float(record[key])
        for key in record.files
        if key.startswith("logged:")
    }
    assert logged.keys() == recorded_terms.keys()
    actual = {
        "loss": outputs.loss,
        "penalty": outputs.penalty,
        "per_param_flow_mse": outputs.per_param_flow_mse,
        "per_param_endpoint_mse": outputs.per_param_endpoint_mse,
        **{name: torch.tensor(value) for name, value in logged.items()},
    }
    expected = {
        name: torch.from_numpy(np.asarray(record[name]))
        for name in ("loss", "penalty", "per_param_flow_mse", "per_param_endpoint_mse")
    }
    expected |= {name: torch.tensor(value) for name, value in recorded_terms.items()}
    for name, value in actual.items():
        torch.testing.assert_close(value.detach().float(), expected[name].float(), msg=name)


def test_joint_experiment_smoke_training_reduces_loss_and_reloads_for_sampling(
    run_training: Callable[..., Path],
) -> None:
    run_dir = run_training("joint_mel")
    metrics = read_metrics(run_dir)
    loss = [value for _, value in metrics["train/loss_step"]]
    assert len(loss) == 400
    assert np.isfinite(loss).all()
    assert np.mean(loss[-20:]) < 0.8 * np.mean(loss[:20])
    assert {"train/sketch_flow_loss", "train/param_flow_loss"} <= metrics.keys()

    model = VSTFlowMatchingModule.load_from_checkpoint(
        run_dir / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=False
    )
    assert type(model) is VSTFlowMatchingModule
    assert isinstance(model.vector_field, JointSketchDiT)
    last = model.vector_field.sketch_time_ffn[-1]
    assert isinstance(last, torch.nn.Linear)
    # The sketch time embedding was zero-initialised; training must have moved it.
    assert bool(last.weight.abs().sum() > 0)
