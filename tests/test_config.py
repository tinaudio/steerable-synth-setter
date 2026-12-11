"""The three experiments are one recipe that differs only in the sketch switch."""

from pathlib import Path

from omegaconf import OmegaConf

from tests.conftest import PATHS, compose_cfg


def _flat(node: object, prefix: str = "") -> dict[str, object]:
    if isinstance(node, dict):
        return {k2: v2 for k, v in node.items() for k2, v2 in _flat(v, f"{prefix}{k}.").items()}
    if isinstance(node, list):
        return {k2: v2 for i, v in enumerate(node) for k2, v2 in _flat(v, f"{prefix}{i}.").items()}
    return {prefix.rstrip("."): node}


def _resolved(path: str, tmp_path: Path) -> dict[str, object]:
    cfg = compose_cfg("train", tmp_path, [f"experiment={path}", "datamodule.dataset_root=/data"])
    return _flat(OmegaConf.to_container(cfg, resolve=True))


def test_experiments_differ_only_in_sketch_controls_and_run_name(tmp_path: Path) -> None:
    resolved = {path: _resolved(path, tmp_path) for path in PATHS}

    def is_switch(key: str) -> bool:
        return (
            key.startswith(("model.sketch_controls", "datamodule.sketch"))
            or key == "run_name"
            or key.startswith("tags.")
        )

    for path in ("sketch", "sketch_mel"):
        differing = {
            key
            for key in resolved["baseline"].keys() | resolved[path].keys()
            if resolved["baseline"].get(key) != resolved[path].get(key)
        }
        assert differing and all(is_switch(key) for key in differing), sorted(differing)


def test_sketch_switch_values(tmp_path: Path) -> None:
    resolved = {path: _resolved(path, tmp_path) for path in PATHS}

    assert resolved["baseline"]["model.sketch_controls"] is None
    assert resolved["sketch"]["model.sketch_controls.num_control_tokens"] == 32
    assert "model.sketch_controls.profile" not in resolved["sketch"]
    assert resolved["sketch_mel"]["model.sketch_controls.profile"] == "music_mel"
    # One key drives the loader and the model.
    for path in ("sketch", "sketch_mel"):
        model_side = {
            k: v for k, v in resolved[path].items() if k.startswith("model.sketch_controls")
        }
        data_side = {
            k.replace("datamodule.sketch", "model.sketch_controls"): v
            for k, v in resolved[path].items()
            if k.startswith("datamodule.sketch")
        }
        assert model_side == data_side


def test_production_recipe_is_pinned(tmp_path: Path) -> None:
    cfg = _resolved("sketch_mel", tmp_path)

    assert cfg["seed"] == 3407
    assert cfg["datamodule.batch_size"] == 128
    assert cfg["model.optimizer.lr"] == 1e-4
    assert cfg["trainer.max_steps"] == 2_000_000
    assert cfg["model.scheduler.T_max"] == 2_000_000
    assert cfg["trainer.precision"] == "bf16-mixed"
    assert cfg["trainer.gradient_clip_val"] == 0.5
    assert cfg["trainer.val_check_interval"] == 10_000
    assert cfg["trainer.limit_val_batches"] == 20
    assert cfg["model.compile"] is True
    assert cfg["model.sample_method"] == "rk4"
    assert cfg["render.backend"] == "surgepy"
    assert cfg["model.encoder.n_conditioning_outputs"] == cfg["model.vector_field.num_layers"]
