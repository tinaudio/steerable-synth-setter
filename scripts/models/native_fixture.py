"""Write a tiny checkpoint with the full synth-setter repository's code, and its sample.

Run with the full repository's interpreter and the training commit's ``src`` on the path. The
module is built from the run's model config with every width shrunk, its weights redrawn from
a fixed seed (several are zero-initialised), and saved by Lightning. Recorded for the tests::

    PYTHONPATH=/full-at-8b804202/src /full/.venv/bin/python scripts/models/native_fixture.py \\
        cond tests/data/native_cond_mel.ckpt tests/data/native_cond_mel.npz
    PYTHONPATH=/full-at-f612c003/src /full/.venv/bin/python scripts/models/native_fixture.py \\
        joint tests/data/native_joint_mel.ckpt tests/data/native_joint_mel.npz
"""

import argparse

import hydra
import numpy as np
import torch
from lightning import Trainer

WIDTH = 16
LAYERS = 2
ROWS = 2
STEPS = 5
_TRANSFORMER = "synth_setter.models.components.transformer"
_MODULES = {
    "cond": (
        "synth_setter.models.vst_flow_matching_module.VSTFlowMatchingModule",
        f"{_TRANSFORMER}.ApproxEquivTransformer",
    ),
    "joint": (
        "synth_setter.models.joint_sketch_flow_matching_module.JointSketchFlowMatchingModule",
        "synth_setter.models.components.joint_sketch_transformer.JointSketchDiT",
    ),
}


def model_config(kind: str) -> dict[str, object]:
    """Return the abl2m runs' model config with small networks.

    :param kind: ``cond`` or ``joint``.
    :returns: Hydra config of the module.
    """
    module, field = _MODULES[kind]
    config: dict[str, object] = {
        "_target_": module,
        "encoder": {
            "_target_": f"{_TRANSFORMER}.AudioSpectrogramTransformer",
            "d_model": WIDTH,
            "n_heads": 8,
            "n_layers": 1,
            "n_conditioning_outputs": LAYERS,
            "patch_size": 16,
            "patch_stride": 10,
            "input_channels": 2,
            "spec_shape": [128, 401],
            "use_fixed_ast_padding": False,
        },
        "vector_field": {
            "_target_": field,
            "projection": {
                "_target_": f"{_TRANSFORMER}.LearntProjection",
                "d_model": WIDTH,
                "d_token": WIDTH,
                "num_params": 92,
                "num_tokens": 8,
                "initial_ffn": True,
                "final_ffn": False,
            },
            "num_layers": LAYERS,
            "d_model": WIDTH,
            "conditioning_dim": WIDTH,
            "num_heads": 2,
            "d_ff": WIDTH,
            "projection_penalty": 0.01,
            "learn_pe": False,
            "learn_projection": True,
            "pe_type": "none",
            "pe_penalty": 0,
            "time_encoding": "sinusoidal",
            "norm": "layer",
            "skip_first_norm": False,
            "adaln_mode": "basic",
            "zero_init": False,
            "outer_residual": False,
        },
        "optimizer": {"_target_": "torch.optim.Adam", "_partial_": True, "lr": 1e-4},
        "scheduler": {
            "_target_": "synth_setter.utils.lr_scheduler.ResumeAwareCosineAnnealingLR",
            "_partial_": True,
            "T_max": 10,
        },
        "num_params": 92,
        "param_spec": "surge_simple",
        "conditioning": "mel",
        "sketch_controls": {
            "column": "sketch",
            "num_frames": 32,
            "num_control_tokens": 32,
            "pitch_zero_threshold": 0.1,
            "profile": "music_mel",
        },
        "sketch_dropout_rate": 0.1,
        "warmup_steps": 0,
        "rectified_sigma_min": 0,
        "validation_cfg_strength": 2.0,
        "validation_sketch_cfg_strength": 2.0,
        "test_cfg_strength": 2.0,
        "test_sketch_cfg_strength": 2.0,
        "compile": False,
    }
    if kind == "joint":
        config["sketch_dropout_rate"] = 0.0
        vector_field = config["vector_field"]
        assert isinstance(vector_field, dict)
        vector_field["sketch_channels"] = 514
    return config


def main() -> None:
    """Write the checkpoint and an ``.npz`` of the RK4 sample of seeded features.

    ``tests/test_export_e2e.py`` repeats the feature draw.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("kind", choices=sorted(_MODULES))
    parser.add_argument("checkpoint")
    parser.add_argument("record")
    args = parser.parse_args()

    torch.manual_seed(0)
    model = hydra.utils.instantiate(model_config(args.kind)).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            # Strong sketch projections: every sketch group then moves the sample measurably.
            parameter.normal_(0.0, 2.0 if name.startswith("sketch_tokens.") else 0.2)
    trainer = Trainer(
        accelerator="cpu", logger=False, enable_checkpointing=False, enable_progress_bar=False
    )
    trainer.strategy.connect(model)
    trainer.save_checkpoint(args.checkpoint)

    rng = np.random.default_rng(0)
    batch = {
        "mel": torch.from_numpy(rng.standard_normal((ROWS, 2, 128, 401), dtype=np.float32)),
        "sketch_ctrl": torch.from_numpy(rng.standard_normal((ROWS, 514, 32), dtype=np.float32)),
    }
    noise = torch.from_numpy(rng.standard_normal((ROWS, 92), dtype=np.float32))
    with torch.inference_mode():
        pred = model.sample_batch(
            batch,
            noise=noise,
            content_cfg_strength=2.0,
            sketch_cfg_strength=2.0,
            sample_steps=STEPS,
        )
    record = {"pred": pred.numpy()}
    if args.kind == "joint":
        record["sketch_noise"] = model.sketch_noise(batch["sketch_ctrl"]).numpy()
    np.savez(args.record, steps=STEPS, **record)


if __name__ == "__main__":
    main()
