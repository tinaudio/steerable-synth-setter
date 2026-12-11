"""Record the full synth-setter repository's joint-sketch training loss on a seeded batch.

Run with the full repository's interpreter and the training commit's ``src`` on the path::

    PYTHONPATH=/full-at-f612c003/src /full/.venv/bin/python scripts/models/joint_loss_fixture.py \\
        tests/data/native_joint_mel.ckpt tests/data/native_joint_mel_loss.npz

The module is the tiny ``native_joint_mel`` checkpoint with the abl2m joint run's CFG dropout.
Its ``_train_step`` runs once in training mode from a fixed global seed on a batch drawn from
:func:`joint_batch`; the loss, every term it logs, and the batch digest are recorded. The seed
draws clean, noised and dropped sketch rows and keeps the content of one row.
``tests/test_joint_objective.py`` repeats the batch and the seed in this repository.
"""

import argparse
import hashlib
from typing import Any

import numpy as np
import torch

ROWS = 16
BATCH_SEED = 7
TORCH_SEED = 2
CFG_DROPOUT_RATE = 0.9


def joint_batch(rows: int, seed: int) -> dict[str, np.ndarray]:
    """Draw a model batch whose sketch has the stored layout's value ranges.

    :param rows: Batch rows.
    :param seed: NumPy generator seed.
    :returns: ``mel``, ``params``, ``noise`` and the 514-channel ``sketch_ctrl``.
    """
    rng = np.random.default_rng(seed)
    tracks = rng.uniform(-1.0, 1.0, (rows, 2, 32))
    # Sparse non-negative pitch activations; one row is silent so the masked means skip it.
    pitch = np.maximum(rng.standard_normal((rows, 384, 32)), 0.0) * (
        rng.random((rows, 1, 32)) < 0.6
    )
    pitch[0] = 0.0
    mel_group = rng.standard_normal((rows, 128, 32))
    return {
        "mel": rng.standard_normal((rows, 2, 128, 401)).astype(np.float32),
        "params": rng.uniform(-1.0, 1.0, (rows, 92)).astype(np.float32),
        "noise": rng.standard_normal((rows, 92)).astype(np.float32),
        "sketch_ctrl": np.concatenate([tracks, pitch, mel_group], axis=1).astype(np.float32),
    }


def batch_digest(batch: dict[str, np.ndarray]) -> str:
    """Hash a batch so a recorded loss names the inputs it was computed from.

    :param batch: Arrays by field.
    :returns: SHA-256 over the fields in name order.
    """
    sha256 = hashlib.sha256()
    for name in sorted(batch):
        sha256.update(name.encode())
        sha256.update(np.ascontiguousarray(batch[name]).tobytes())
    return sha256.hexdigest()


def main() -> None:
    """Write the ``.npz`` record of the loss and its logged terms."""
    import hydra
    from native_fixture import model_config
    from synth_setter.models.joint_sketch_flow_matching_module import (
        JointSketchFlowMatchingModule,
    )

    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("checkpoint")
    parser.add_argument("record")
    args = parser.parse_args()

    model = JointSketchFlowMatchingModule.load_from_checkpoint(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
        encoder=hydra.utils.instantiate(model_config("joint")["encoder"]),
        cfg_dropout_rate=CFG_DROPOUT_RATE,
    ).train()
    logged: dict[str, float] = {}

    def capture(name: str, value: torch.Tensor, *_: object, **__: object) -> None:
        logged[name] = float(value)

    model.log = capture  # type: ignore[method-assign]
    model._is_trainer_logging_step = lambda: True  # type: ignore[method-assign]
    batch = joint_batch(ROWS, BATCH_SEED)
    torch.manual_seed(TORCH_SEED)
    outputs = model._train_step({name: torch.from_numpy(value) for name, value in batch.items()})
    evidence = model._step_evidence
    record: dict[str, Any] = dict(
        batch_sha256=batch_digest(batch),
        loss=float(outputs.loss),
        penalty=float(outputs.penalty),
        per_param_flow_mse=outputs.per_param_flow_mse.detach().numpy(),
        per_param_endpoint_mse=outputs.per_param_endpoint_mse.detach().numpy(),
        t=evidence["t"].numpy(),
        t_sketch=evidence["t_sketch"].numpy(),
        content_keep=outputs.conditioning_keep.content.numpy(),
        **{f"logged:{name.replace('/', ':')}": value for name, value in logged.items()},
    )
    np.savez(args.record, **record)


if __name__ == "__main__":
    main()
