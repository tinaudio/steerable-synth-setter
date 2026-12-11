"""Opt-in: the real dataset on disk matches the layout the tiny test dataset imitates.

Set ``SYNTH_SETTER_DATASET_ROOT`` to the dataset directory to run it. It is the only guard
against the test fixture drifting from the real data.
"""

import os
from pathlib import Path

import pytest
import torch

from synth_setter.data import LanceVSTDataModule
from synth_setter.params import SURGE_SIMPLE_PARAM_SPEC
from tests.fixture import MEL_SHAPE

_ROOT = os.environ.get("SYNTH_SETTER_DATASET_ROOT")

pytestmark = pytest.mark.skipif(_ROOT is None, reason="SYNTH_SETTER_DATASET_ROOT is not set")


@pytest.mark.parametrize("profile,channels", [("music", 386), ("music_mel", 514)])
def test_one_real_training_batch_has_the_model_contract(profile: str, channels: int) -> None:
    datamodule = LanceVSTDataModule(
        Path(str(_ROOT)),
        batch_size=4,
        num_workers=0,
        pin_memory=False,
        sketch={"num_frames": 32, "profile": profile},
    )
    datamodule.setup("fit")

    batch = next(iter(datamodule.train_dataloader()))

    assert batch["mel"].shape == (4, *MEL_SHAPE)
    assert batch["params"].shape == (4, SURGE_SIMPLE_PARAM_SPEC.encoded_width)
    assert batch["noise"].shape == batch["params"].shape
    assert batch["sketch_ctrl"].shape == (4, channels, 32)
    assert all(
        tensor.dtype == torch.float32 and bool(torch.isfinite(tensor).all())
        for tensor in batch.values()
        if tensor is not None
    )
