"""Franka checkpoint export, camera preprocessing and local inference."""

from collections import deque
from pathlib import Path

import cv2
import dill
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from scipy.spatial.transform import Rotation

from bspline_policy.policy.drifting_unet_franka_bspline_image_policy import (
    DriftingUnetFrankaBSplineImagePolicy,
)


FORMAT = "franka-drifting-bspline-v1"
ACTION_DIMS = {"franka_bowl": 8, "wipe_bb": 7}
ALIASES = {
    "sideview_image": ("sideview_image", "D455_color"),
    "wrist_image": ("wrist_image", "D405_color"),
    "ee_pose": ("ee_pose",),
    "gripper_pos": ("gripper_pos", "gripper_position"),
    "joint_positions": ("joint_positions",),
}


def export_policy(checkpoint, output):
    """Extract weights, normalization and network settings from a trusted run."""
    payload = torch.load(checkpoint, map_location="cpu", pickle_module=dill)
    cfg = payload["cfg"]
    config = OmegaConf.to_container(cfg.policy, resolve=True)
    target = config.pop("_target_")
    cls = DriftingUnetFrankaBSplineImagePolicy
    if target != f"{cls.__module__}.{cls.__name__}":
        raise ValueError("Expected a Franka Drifting B-Spline checkpoint")
    if "policy_state_dict" in payload:
        weights = payload["policy_state_dict"]
    else:
        key = "ema_model" if cfg.training.use_ema else "model"
        weights = payload["state_dicts"][key]
    if "normalizer.params_dict.action.scale" not in weights:
        raise ValueError("The checkpoint is missing its action normalizer")
    bundle = {"format": FORMAT, "policy": config, "weights": dict(weights)}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as file:
        torch.save(bundle, file)


def _field(frame, key):
    for name in ALIASES[key]:
        if name in frame and frame[name] is not None:
            return frame[name]
    raise KeyError(f"Missing {key}")


def prepare_frame(frame, task, color_order="rgb"):
    """Make an independent copy before the acquisition buffers are reused."""
    if color_order not in ("rgb", "bgr"):
        raise ValueError("Expected rgb or bgr input")
    if task not in ACTION_DIMS:
        raise ValueError(f"Unsupported task {task}")
    obs = {}
    for key in ("sideview_image", "wrist_image"):
        image = np.asarray(_field(frame, key))
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected a uint8 HWC image for {key}")
        if color_order == "bgr":
            image = image[..., ::-1]
        if image.shape[:2] != (128, 128):
            if task == "wipe_bb":
                image = np.asarray(Image.fromarray(image).resize((128, 128), Image.Resampling.LANCZOS))
            else:
                image = cv2.resize(image, (128, 128))
        obs[key] = np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32) / 255.0

    pose = np.asarray(_field(frame, "ee_pose"), dtype=np.float64)
    if pose.shape == (4, 4):
        pose = np.r_[pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_euler("xyz")]
    obs["ee_pose"] = pose.astype(np.float32).reshape(6)
    key, size = ("gripper_pos", 1) if task == "franka_bowl" else ("joint_positions", 7)
    obs[key] = np.array(_field(frame, key), dtype=np.float32, copy=True).reshape(size)
    if not all(np.isfinite(x).all() for x in obs.values()):
        raise ValueError("Nonfinite robot observation")
    return obs


def validate_chunk(actions, task):
    actions = np.asarray(actions, dtype=np.float32)
    if actions.shape != (8, ACTION_DIMS[task]) or not np.isfinite(actions).all():
        raise ValueError("Invalid predicted Franka action chunk")
    if task == "franka_bowl":
        actions = actions.copy()
        actions[:, 7] = np.clip(actions[:, 7], -1, 1)
    return actions


class FramePolicy:
    """Keep the last two synchronized samples even between replanning ticks."""

    def __init__(self, task, color_order):
        self.task = task
        self.color_order = color_order
        self.history = deque(maxlen=2)

    def reset(self):
        self.history.clear()

    def _predict(self, frames):
        batch = {key: np.stack([f[key] for f in frames]) for key in frames[0]}
        return validate_chunk(self.predict_prepared(batch), self.task)

    def predict(self, frames):
        if len(frames) != 2:
            raise ValueError("Expected two consecutive frames, oldest first")
        return self._predict([prepare_frame(f, self.task, self.color_order) for f in frames])

    def observe(self, frame):
        self.history.append(prepare_frame(frame, self.task, self.color_order))

    def step(self, frame, infer=True):
        self.observe(frame)
        if infer and len(self.history) == 2:
            return self._predict(self.history)
        return None


class FrankaPolicy(FramePolicy):
    """Load an exported policy without the dataset, optimizer or training workspace."""

    def __init__(self, weights, device="cuda:0", color_order="rgb"):
        payload = torch.load(weights, map_location="cpu", weights_only=True)
        if payload["format"] != FORMAT:
            raise ValueError("Unexpected Franka policy export format")
        config = payload["policy"]
        meta = config["shape_meta"]
        task = "franka_bowl" if "gripper_pos" in meta["obs"] else "wipe_bb"
        super().__init__(task, color_order)
        if (meta["action"]["shape"] != [ACTION_DIMS[task]]
                or config["n_obs_steps"] != 2 or config["execution_action_steps"] != 8):
            raise ValueError("Unexpected Franka observation or control dimensions")
        self.model = DriftingUnetFrankaBSplineImagePolicy(**config)
        self.model.load_state_dict(payload["weights"], strict=True)
        self.model.to(device).eval()

    def reset(self):
        super().reset()
        self.model.reset()

    def _tensors(self, batch):
        return {
            key: torch.as_tensor(x, device=self.model.device, dtype=torch.float32)[None]
            for key, x in batch.items()
        }

    @torch.inference_mode()
    def predict_spline(self, batch):
        parameters = self.model.predict_parameters(self._tensors(batch))
        return parameters[0].cpu().numpy()

    @torch.inference_mode()
    def predict_prepared(self, batch):
        result = self.model.predict_action(self._tensors(batch))
        return result["action"][0].cpu().numpy()

    @staticmethod
    def example_frame():
        """Synthetic inputs for checking the pipeline without opening hardware."""
        return {
            "D455_color": np.zeros((128, 128, 3), dtype=np.uint8),
            "D405_color": np.zeros((128, 128, 3), dtype=np.uint8),
            "ee_pose": np.zeros(6),
            "joint_positions": np.zeros(7),
            "gripper_position": np.zeros(1),
        }

    def check(self):
        sample = self.example_frame()
        return self.predict([sample, sample]).shape
