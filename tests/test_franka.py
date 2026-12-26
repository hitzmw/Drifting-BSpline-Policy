"""Real-robot data, normalization, and policy contracts for both Franka tasks."""

from pathlib import Path

import dill
import hydra
import numpy as np
import pytest
import torch
import zarr
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from bspline_policy.common.knots import encode_relative_knots
from bspline_policy.deployment.franka import FrankaPolicy, export_policy, validate_chunk
from bspline_policy.dataset.franka_bspline_image_dataset import FrankaBSplineImageDataset


def config(name):
    folder = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(folder)):
        cfg = compose(config_name=name)
    OmegaConf.resolve(cfg)
    return cfg


def _write_replay(path, with_gripper=False):
    root = zarr.open_group(str(path), mode="w")
    data = root.create_group("data")
    lengths = np.asarray([32, 36, 40, 44])
    ends = np.cumsum(lengths)
    steps = int(ends[-1])
    episode_ids = np.repeat(np.arange(4), lengths)
    time = np.concatenate([np.arange(n) for n in lengths])
    action_dim = 8 if with_gripper else 7
    # Linear trajectories make the oracle independent of fitting accuracy.
    control = episode_ids[:, None] * 10 + time[:, None] * 0.01 + np.arange(action_dim)
    data.create_dataset("control", data=control.astype(np.float64))
    data.create_dataset("joint_positions", data=control[:, :7] - 0.02)
    data.create_dataset("ee_pose", data=control[:, :6])
    if with_gripper:
        data.create_dataset("gripper_position", data=episode_ids * 0.01)
    for key in ("D455_color", "D405_color"):
        images = np.broadcast_to(
            episode_ids[:, None, None, None], (steps, 128, 128, 3)
        ).astype(np.uint8)
        data.create_dataset(key, data=images, chunks=(1, 128, 128, 3))
    root.create_group("meta").create_dataset("episode_ends", data=ends)


def _dataset(tmp_path, **kwargs):
    path = tmp_path / "replay.zarr"
    _write_replay(path, with_gripper=kwargs.pop("with_gripper", False))
    return FrankaBSplineImageDataset(
        zarr_path=str(path),
        val_ratio=0.25,
        cache_base_path=str(tmp_path / "cache"),
        **kwargs,
    )


@pytest.mark.parametrize("relative_knots", [False, True])
def test_interval_alignment_and_episode_boundary_clipping(tmp_path, relative_knots):
    dataset = _dataset(
        tmp_path, raw_action_concat=True,
        raw_action_sampling_mode="bspline_interval", relative_knots=relative_knots,
    )
    idx = len(dataset) - 1
    timestep = int(dataset.sampler.valid_timesteps[idx])
    episode = np.searchsorted(dataset.sampler.episode_ends, timestep, side="right")
    end = int(dataset.sampler.episode_ends[episode])
    parameters = np.zeros((16, 8), dtype=np.float32)
    # Fractional phase points extending beyond the last frame must stay in episode.
    parameters[:, 0] = np.r_[[-3, -2, -1], np.linspace(0.5, 8, 10), [9, 10, 11]]
    if relative_knots:
        parameters = encode_relative_knots(parameters, degree=3)
    actual = dataset._get_raw_action_sequence(idx, parameters)
    positions = np.minimum(timestep + np.linspace(0.5, 8, 16), end - 1)
    controls = np.asarray(dataset.replay_buffer["control"])
    expected = np.stack([
        np.interp(positions, np.arange(len(controls)), controls[:, channel])
        for channel in range(7)
    ], axis=-1)
    np.testing.assert_allclose(actual, expected, atol=3e-6)


def test_training_stats_and_validation_exclude_unused_episodes(tmp_path):
    dataset = _dataset(
        tmp_path, max_train_episodes=1, include_joint_positions=True,
        raw_action_concat=True, raw_action_sampling_mode="bspline_interval",
    )
    validation = dataset.get_validation_dataset()
    assert dataset.train_mask.sum() == validation.train_mask.sum() == 1
    assert not np.any(dataset.train_mask & validation.train_mask)
    ends = np.asarray(dataset.replay_buffer.episode_ends)
    selected = int(np.flatnonzero(dataset.train_mask)[0])
    start = 0 if selected == 0 else int(ends[selected - 1])
    end = int(ends[selected])
    normalizer = dataset.get_normalizer()
    for key in ("control", "ee_pose", "joint_positions"):
        stats = dataset._get_training_stats(key)
        values = np.asarray(dataset.replay_buffer[key][start:end], dtype=np.float32)
        np.testing.assert_array_equal(stats["min"], values.min(0))
        np.testing.assert_array_equal(stats["max"], values.max(0))
    action_stats = normalizer["action"].get_input_stats()
    np.testing.assert_allclose(
        action_stats["min"].detach().numpy().reshape(16, 15)[:, 8:],
        np.broadcast_to(dataset._get_training_stats("control")["min"], (16, 7)),
    )
    actions = dataset.get_all_actions()
    assert actions.shape == (len(dataset), 16, 15)
    torch.testing.assert_close(actions[-1], dataset[len(dataset) - 1]["action"])


@pytest.mark.parametrize("task", ["franka_bowl", "wipe_bb"])
def test_franka_train_and_decode(tmp_path, task):
    cfg = config(task)
    assert OmegaConf.is_missing(cfg.task.dataset, "zarr_path")
    path = tmp_path / "replay.zarr"
    bowl = task == "franka_bowl"
    _write_replay(path, with_gripper=bowl)
    cfg.task.dataset.zarr_path = str(path)
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    assert dataset[0]["action"].shape == (16, 17 if bowl else 15)
    assert set(dataset[0]["obs"]) == set(cfg.shape_meta.obs)
    # Keep both real image encoders; reduce only UNet width for the CPU check.
    cfg.policy.down_dims = [32, 64, 128]
    cfg.policy.diffusion_step_embed_dim = 32
    policy = hydra.utils.instantiate(cfg.policy)
    policy.set_normalizer(dataset.get_normalizer())
    sample = dataset[0]
    batch = {
        "obs": {key: value[None] for key, value in sample["obs"].items()},
        "action": sample["action"][None],
    }
    loss, metrics = policy.compute_loss(batch, return_info=True)
    assert torch.isfinite(loss)
    expected = metrics["drift_loss"]
    expected = expected + 0.1 * metrics["raw_action_consistency_loss"]
    torch.testing.assert_close(loss.detach(), expected)
    loss.backward()
    for module in (policy.model, policy.obs_encoder):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(grad).all() for grad in grads)
        assert any(torch.count_nonzero(grad) > 0 for grad in grads)
    policy.eval()
    torch.manual_seed(123)
    with torch.no_grad():
        result = policy.predict_action(batch["obs"])
    assert result["joint_action_pred"].shape == (1, 16, 17 if bowl else 15)
    assert result["bspline_action"].shape == (1, 16, 9 if bowl else 8)
    assert result["action"].shape == (1, 8, 8 if bowl else 7)
    assert torch.isfinite(result["action"]).all()

    # The exported EMA policy must reproduce the same actions for fixed noise.
    checkpoint = tmp_path / "training.ckpt"
    weights = tmp_path / "export.pt"
    torch.save({"cfg": cfg, "state_dicts": {"ema_model": policy.state_dict()}},
               checkpoint, pickle_module=dill)
    export_policy(checkpoint, weights)
    loaded = FrankaPolicy(weights, device="cpu")
    assert loaded.task == task
    frames = []
    for i in range(2):
        frame = {}
        for key, values in sample["obs"].items():
            x = values[i].numpy()
            if key.endswith("_image"):
                x = np.rint(x.transpose(1, 2, 0) * 255).astype(np.uint8)
            frame[key] = x
        frames.append(frame)
    torch.manual_seed(123)
    predicted = loaded.predict(frames)
    expected = validate_chunk(result["action"][0].numpy(), task)
    np.testing.assert_allclose(predicted, expected, atol=1e-5)


@pytest.mark.parametrize("task", ["franka_bowl", "wipe_bb"])
def test_deployment_selection_uses_combined_action_mse(tmp_path, task, monkeypatch):
    from bspline_policy.workspace.train_drifting_bspline_image_workspace import (
        TrainDriftingBSplineImageWorkspace,
    )

    workspace = TrainDriftingBSplineImageWorkspace.__new__(TrainDriftingBSplineImageWorkspace)
    workspace.cfg = config(task)
    workspace._output_dir = str(tmp_path)
    workspace.best_selection = None

    def save(path, use_thread):
        assert not use_thread
        path.parent.mkdir(exist_ok=True)
        path.write_text(str(workspace.epoch))

    monkeypatch.setattr(workspace, "save_checkpoint", save)
    # Each metric has a different minimum. The combined MSE selects best.ckpt.
    for epoch, raw, combined, val in [(0, 1, 3, 3), (25, 2, 1.5, 5), (50, 3, 4, 0)]:
        workspace.epoch = epoch
        workspace._select_for_deployment({
            "train_raw_action_mse_error": raw,
            "train_action_mse_error": combined,
            "val_loss": val,
        })
    assert workspace.best_selection == {
        "metric": "train_action_mse_error", "value": 1.5, "epoch": 25
    }
    assert workspace.get_checkpoint_path("best").read_text() == "25"
