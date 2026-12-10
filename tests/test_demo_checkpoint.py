"""The published demo's checkpoint loads from its Hugging Face URI as a local one does.

The checkpoint was written by the full synth-setter repository. ``scripts/sample_native.py``
recorded what that repository samples from it; ``scripts/demo_checkpoint_e2e.py`` is the local
run that compares the sound.
"""

import hashlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch

from synth_setter.model import VSTFlowMatchingModule
from synth_setter.train import train
from synth_setter.utils import local_file
from tests.conftest import compose_cfg, read_metrics

DEMO_CHECKPOINT = (
    "hf://khaledtin/surge-browser-comparison@16be86f391829413923322ff9f2185a5bad4d69c"
    "/checkpoints/simple-sketch/model.ckpt"
)
DEMO_SHA256 = "87a0fcb20f9efbcb56fffc6e3ee6e1c8743c47013c297e33516b472543468c07"
DEMO_STEP = 99_999
# The full repository's sample of the checkpoint on CPU; its step count is every sampler's here.
_RECORD = Path(__file__).parent / "data" / "demo_native_rk4.npz"
# The record is a CPU's; a GPU differs from it by 7e-4 at most, a wrong load by order 1.
_RECORD_ATOL = 2e-3
_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _record() -> tuple[np.ndarray, int]:
    with np.load(_RECORD) as record:
        return record["pred"], int(record["steps"])


def _seeded_features(rows: int, width: int) -> dict[str, torch.Tensor]:
    """Repeat ``seeded_features`` of ``scripts/sample_native.py``.

    :param rows: Batch size.
    :param width: Parameter-vector width.
    :returns: ``mel``, ``sketch_ctrl`` and ``noise`` on the test device.
    """
    rng = np.random.default_rng(0)
    shapes = {"mel": (rows, 2, 128, 401), "sketch_ctrl": (rows, 386, 32), "noise": (rows, width)}
    return {
        name: torch.from_numpy(rng.standard_normal(shape, dtype=np.float32)).to(_DEVICE)
        for name, shape in shapes.items()
    }


def test_hf_uri_resolves_to_the_pinned_checkpoint_bytes() -> None:
    digest = hashlib.sha256()
    with Path(local_file(DEMO_CHECKPOINT)).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)

    assert digest.hexdigest() == DEMO_SHA256


def test_hf_checkpoint_samples_what_the_native_load_recorded() -> None:
    recorded, steps = _record()
    model = VSTFlowMatchingModule.load_from_checkpoint(
        DEMO_CHECKPOINT, map_location=_DEVICE, weights_only=False
    ).eval()
    features = _seeded_features(*recorded.shape)

    with torch.inference_mode():
        sampled = model.sample_batch(
            {"mel": features["mel"], "sketch_ctrl": features["sketch_ctrl"]},
            noise=features["noise"],
            content_cfg_strength=2.0,
            sketch_cfg_strength=2.0,
            sample_steps=steps,
        )

    np.testing.assert_allclose(sampled.cpu().numpy(), recorded, atol=_RECORD_ATOL, rtol=0)


def test_training_resumes_from_the_hf_checkpoint_and_validates(
    dataset_root: Path, tmp_path: Path
) -> None:
    steps = 2
    cfg = compose_cfg(
        "train",
        tmp_path,
        [
            "experiment=sketch",
            f"ckpt_path='{DEMO_CHECKPOINT}'",
            f"datamodule.dataset_root={dataset_root}",
            "datamodule.batch_size=4",
            "datamodule.num_workers=0",
            "datamodule.persistent_workers=false",
            "model.compile=false",
            f"model.validation_sample_steps={_record()[1]}",
            f"trainer.accelerator={'gpu' if _DEVICE == 'cuda' else 'cpu'}",
            "trainer.precision=32",
            f"trainer.max_steps={DEMO_STEP + steps}",
            f"trainer.min_steps={DEMO_STEP + steps}",
            "trainer.val_check_interval=1",
            "trainer.limit_val_batches=1",
            "trainer.log_every_n_steps=1",
            "callbacks.model_summary=null",
            "callbacks.rich_progress_bar=null",
            "training.val_audio_probe=false",
        ],
    )

    train(cfg)

    metrics = read_metrics(tmp_path)
    # The first validation is the one the checkpoint was saved in, before any new step.
    assert [step for step, _ in metrics["val/param_mse"]][0] == DEMO_STEP + 1
    # The logger numbers a step by the batches stepped, one ahead of the checkpoint's count.
    assert [step for step, _ in metrics["train/loss_step"]] == [
        DEMO_STEP + 2 + step for step in range(steps)
    ]
    assert all(np.isfinite(value) for _, value in metrics["val/param_mse"])


def test_checkpoint_trained_with_another_conditioning_is_rejected(
    run_training: Callable[..., Path], tmp_path: Path
) -> None:
    run = run_training("baseline", "trainer.max_steps=2", "trainer.min_steps=2")
    checkpoint = torch.load(
        run / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=False
    )
    checkpoint["hyper_parameters"]["conditioning"] = "clap"
    torch.save(checkpoint, tmp_path / "other.ckpt")

    with pytest.raises(ValueError, match="conditioning"):
        VSTFlowMatchingModule.load_from_checkpoint(
            tmp_path / "other.ckpt", map_location="cpu", weights_only=False
        )
