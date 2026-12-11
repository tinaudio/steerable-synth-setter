"""A partial warm start copies only the named checkpoint tensors into a fresh model."""

import hashlib
from collections.abc import Sequence
from pathlib import Path

import pytest
import torch
from hydra.utils import instantiate

from synth_setter.train import train
from tests.conftest import compose_cfg

INTERFACES = (
    "encoder.",
    "vector_field.cfg_dropout_token",
    "vector_field.conditioning_ffn.",
    "vector_field.projection.",
)


def _cfg(tmp_path: Path, dataset_root: Path, overrides: Sequence[str]):
    return compose_cfg(
        "train",
        tmp_path,
        [
            "experiment=sketch",
            "debug=smoke",
            f"datamodule.dataset_root={dataset_root}",
            "train=false",
            *overrides,
        ],
    )


@pytest.fixture
def source_checkpoint(tmp_path: Path, dataset_root: Path) -> Path:
    """Write a checkpoint of the smoke sketch model whose weights differ from a fresh one.

    :param tmp_path: Per-test temp directory.
    :param dataset_root: Tiny dataset.
    :returns: Checkpoint path.
    """
    cfg = _cfg(tmp_path / "source", dataset_root, [])
    torch.manual_seed(1)
    model = instantiate(cfg.model)
    with torch.no_grad():
        for tensor in model.state_dict().values():
            if tensor.is_floating_point():
                tensor.add_(1.0)
    path = tmp_path / "source.ckpt"
    torch.save({"state_dict": model.state_dict(), "hyper_parameters": {}}, path)
    return path


def _warm_overrides(checkpoint: Path, digest: str) -> list[str]:
    return [
        f"training.init_checkpoint={checkpoint}",
        f"training.init_checkpoint_sha256={digest}",
        f"training.init_checkpoint_include=[{','.join(INTERFACES)}]",
    ]


def _built_state(tmp_path: Path, dataset_root: Path, overrides: Sequence[str]):
    _, objects = train(_cfg(tmp_path, dataset_root, overrides))
    return objects["model"].state_dict()


def test_warm_start_with_interface_prefixes_copies_only_those_tensors(
    tmp_path: Path, dataset_root: Path, source_checkpoint: Path
) -> None:
    digest = hashlib.sha256(source_checkpoint.read_bytes()).hexdigest()
    source = torch.load(source_checkpoint, weights_only=False)["state_dict"]
    fresh = _built_state(tmp_path / "fresh", dataset_root, [])

    warmed = _built_state(
        tmp_path / "warm", dataset_root, _warm_overrides(source_checkpoint, digest)
    )

    copied = {name for name in warmed if name.startswith(INTERFACES)}
    assert copied and copied != set(warmed)
    for name, tensor in warmed.items():
        expected = source[name] if name in copied else fresh[name]
        assert torch.equal(tensor, expected), name


def test_warm_start_with_wrong_digest_raises(
    tmp_path: Path, dataset_root: Path, source_checkpoint: Path
) -> None:
    with pytest.raises(ValueError, match="SHA-256"):
        _built_state(tmp_path, dataset_root, _warm_overrides(source_checkpoint, "0" * 64))


def test_warm_start_with_prefix_matching_no_tensor_raises(
    tmp_path: Path, dataset_root: Path, source_checkpoint: Path
) -> None:
    digest = hashlib.sha256(source_checkpoint.read_bytes()).hexdigest()
    overrides = [
        f"training.init_checkpoint={source_checkpoint}",
        f"training.init_checkpoint_sha256={digest}",
        "training.init_checkpoint_include=[no_such_module.]",
    ]
    with pytest.raises(ValueError, match="no_such_module"):
        _built_state(tmp_path, dataset_root, overrides)


def test_warm_start_combined_with_resume_raises(
    tmp_path: Path, dataset_root: Path, source_checkpoint: Path
) -> None:
    digest = hashlib.sha256(source_checkpoint.read_bytes()).hexdigest()
    overrides = [*_warm_overrides(source_checkpoint, digest), f"ckpt_path={source_checkpoint}"]
    with pytest.raises(ValueError, match="ckpt_path"):
        _built_state(tmp_path, dataset_root, overrides)
