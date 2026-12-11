"""Steering: another row's sketch as the control, its adherence, and the group options."""

import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import pytest
import torch
from hydra.errors import InstantiationException

from synth_setter.data import (
    CONTROL_PARAMS_FIELD,
    REFERENCE_SKETCH_FIELD,
    LanceVSTDataModule,
    control_rows,
)
from synth_setter.eval import evaluate
from synth_setter.model import VSTFlowMatchingModule, control_token_branches, fixed_sketch_noise
from synth_setter.networks import JointSketchDiT
from synth_setter.sketch import MEL_SKETCH_GROUP, NUM_SKETCH_CONTROLS, SKETCH_CTRL_FIELD
from tests.conftest import compose_cfg
from tests.fixture import SPLIT_ROWS
from tests.test_eval_e2e import _eval_cfg

_SKETCH = {"column": "sketch", "num_frames": 32, "num_control_tokens": 32}


def _predict_batch(dataset_root: Path, control_seed: int | None) -> dict[str, torch.Tensor]:
    datamodule = LanceVSTDataModule(
        dataset_root, batch_size=16, sketch=_SKETCH, control_seed=control_seed
    )
    datamodule.setup("predict")
    return next(iter(datamodule.predict_dataloader()))


def _module(experiment: str, *overrides: str) -> VSTFlowMatchingModule:
    cfg = compose_cfg(
        "train",
        Path("unused"),
        [f"experiment={experiment}", "debug=smoke", "datamodule.dataset_root=unused", *overrides],
    )
    model = hydra.utils.instantiate(cfg.model)
    # Zero-initialised output layers would hide what a branch is conditioned on.
    torch.manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.1)
    return model


def test_control_rows_pair_every_row_with_one_other_row_by_seed() -> None:
    rows = control_rows(50, seed=3)

    assert sorted(rows.tolist()) == list(range(50))
    assert not (rows == np.arange(50)).any()
    assert np.array_equal(rows, control_rows(50, seed=3))
    assert not np.array_equal(rows, control_rows(50, seed=4))


def test_paired_predict_batch_takes_its_sketch_and_control_parameters_from_the_control_row(
    dataset_root: Path,
) -> None:
    own = _predict_batch(dataset_root, None)
    paired = _predict_batch(dataset_root, 0)
    control = torch.from_numpy(control_rows(SPLIT_ROWS["test"], 0))

    assert torch.equal(paired[SKETCH_CTRL_FIELD], own[SKETCH_CTRL_FIELD][control])
    assert torch.equal(paired[REFERENCE_SKETCH_FIELD], own[SKETCH_CTRL_FIELD])
    assert torch.equal(paired[CONTROL_PARAMS_FIELD], own["params"][control])
    assert torch.equal(paired["mel"], own["mel"])
    assert torch.equal(paired["params"], own["params"])
    assert REFERENCE_SKETCH_FIELD not in own and CONTROL_PARAMS_FIELD not in own


@pytest.mark.requires_surgepy
def test_paired_predict_mode_scores_adherence_to_both_sketches_beside_the_audio_metrics(
    trained_runs: dict[str, Path], dataset_root: Path, tmp_path: Path
) -> None:
    cfg = _eval_cfg(
        "sketch",
        trained_runs["sketch"],
        dataset_root,
        tmp_path,
        "mode=predict",
        "seed=7",
        "datamodule.control_seed=0",
        "evaluation.render_vst=true",
        "evaluation.compute_metrics=true",
        "evaluation.num_workers=2",
    )

    evaluate(cfg)

    staged = torch.load(tmp_path / "predictions" / "sketch-0.pt")
    control = control_rows(SPLIT_ROWS["test"], 0)
    own = _predict_batch(dataset_root, None)[SKETCH_CTRL_FIELD]
    assert torch.equal(staged, own[control])
    assert np.array_equal(
        np.load(tmp_path / "audio" / "sample_3" / "sketch.npy"), own[control[3]].numpy()
    )
    per_sample = pd.read_csv(tmp_path / "metrics" / "metrics.csv", index_col=0)
    assert len(per_sample) == SPLIT_ROWS["test"]
    for column in (
        "wmfcc",
        "silent",
        "sketch_loudness_l1",
        "sketch_centroid_l1",
        "sketch_pitch_voiced_frames",
        "reference_sketch_loudness_l1",
        "reference_sketch_pitch_voiced_frames",
    ):
        assert per_sample[column].notna().to_numpy().all(), column
    metrics = json.loads((tmp_path / "metrics" / "metrics.json").read_text())
    assert {"audio/sketch_loudness_l1_mean", "audio/silent_mean"} <= metrics.keys()


def test_dropped_mel_group_is_left_out_through_the_keep_mask() -> None:
    model = _module("sketch_mel", f"model.sample_dropped_groups=[{MEL_SKETCH_GROUP}]")
    assert model.sketch_tokens is not None
    names = model.sketch_tokens.layout.group_names
    controls = torch.randn(3, model.sketch_tokens.layout.num_controls, 32)
    keep = torch.ones(3, len(names), dtype=torch.bool)
    keep[:, names.index(MEL_SKETCH_GROUP)] = False

    branches = model._control_token_branches_from_batch({SKETCH_CTRL_FIELD: controls})
    expected = control_token_branches(model.vector_field, model.sketch_tokens, controls, keep)

    assert branches is not None
    assert torch.equal(branches.conditional, expected.conditional)
    assert torch.equal(branches.unconditional, expected.unconditional)


def test_joint_sketch_time_zero_makes_the_sketch_branch_the_unconditional_one() -> None:
    model = _module("joint_mel", "model.sample_sketch_time=0")
    assert model.sketch_tokens is not None
    controls = torch.randn(3, model.sketch_tokens.layout.num_controls, 32)

    branches = model._control_token_branches_from_batch({SKETCH_CTRL_FIELD: controls})

    assert branches is not None
    assert torch.equal(branches.conditional, branches.unconditional)


def test_joint_sketch_time_half_conditions_on_the_midpoint_sketch_stamped_half() -> None:
    model = _module("joint_mel", "model.sample_sketch_time=0.5")
    assert model.sketch_tokens is not None and isinstance(model.vector_field, JointSketchDiT)
    layout = model.sketch_tokens.layout
    controls = torch.randn(3, layout.num_controls, 32)
    noise = fixed_sketch_noise(model.sketch_tokens, 32)
    every_group = torch.ones(3, len(layout.group_names), dtype=torch.bool)
    clean = _module("joint_mel")

    branches = model._control_token_branches_from_batch({SKETCH_CTRL_FIELD: controls})
    ends = clean._control_token_branches_from_batch({SKETCH_CTRL_FIELD: controls})
    midpoint = model.sketch_tokens(0.5 * controls + 0.5 * noise, every_group)
    stamp = model.vector_field.sketch_time_embed(torch.full((3, 1), 0.5))

    assert branches is not None and ends is not None
    torch.testing.assert_close(branches.conditional, midpoint + stamp)
    assert torch.equal(branches.unconditional, ends.unconditional)
    assert not torch.allclose(branches.conditional, ends.conditional)
    assert not torch.allclose(branches.conditional, ends.unconditional)


@pytest.mark.parametrize(("dropped", "same"), [(True, True), (False, False)])
def test_dropped_content_makes_samples_independent_of_the_mel(dropped: bool, same: bool) -> None:
    model = _module("sketch", f"model.sample_content_dropped={str(dropped).lower()}").eval()
    torch.manual_seed(0)
    sketch = torch.rand(2, NUM_SKETCH_CONTROLS, 32)
    noise = torch.randn(2, model.hparams["num_params"])
    samples = [
        model.sample_batch(
            {"mel": torch.randn(2, 2, 128, 401), SKETCH_CTRL_FIELD: sketch},
            noise=noise,
            content_cfg_strength=2.0,
            sketch_cfg_strength=1.0,
            sample_steps=2,
        )
        for _ in range(2)
    ]

    assert torch.equal(samples[0], samples[1]) == same


def test_sample_sketch_time_on_a_conditional_field_is_rejected() -> None:
    with pytest.raises(InstantiationException, match="needs a joint-sketch field"):
        _module("sketch_mel", "model.sample_sketch_time=0")
