"""Decode absolute joint targets and optional gripper commands at control ticks."""

from __future__ import annotations

import numpy as np
import torch
from scipy.interpolate import BSpline

from bspline_policy.policy.drifting_unet_bspline_image_policy import (
    DriftingUnetBSplineImagePolicy,
)


def _project_monotonic_knots(action_params: np.ndarray, delta: float = 1e-6):
    projected = np.asarray(action_params, dtype=np.float64).copy()
    if not np.isfinite(projected).all():
        raise ValueError("Invalid spline parameters")
    for i in range(1, len(projected)):
        projected[i, 0] = max(projected[i, 0], projected[i - 1, 0] + delta)
    return projected


def _decode_integer_times(parameters: np.ndarray, degree: int, num_actions: int):
    """Use integer ticks when the predicted interval spans a full action chunk."""
    knots = parameters[:, 0]
    control_points = parameters[: -(degree + 1), 1:]
    t_min = float(knots[degree])
    t_max = float(knots[-(degree + 1)])
    n = int(num_actions)
    if t_max <= t_min:
        raise ValueError(f"Invalid B-spline range: [{t_min}, {t_max}]")
    if n > 1 and t_max - t_min >= n - 1:
        start = min(max(0.0, t_min), t_max - (n - 1))
        t_eval = start + np.arange(n, dtype=np.float64)
    else:
        t_eval = np.linspace(t_min, t_max, n)
    decoded = BSpline(knots, control_points, degree, extrapolate=False)(t_eval)
    if np.isnan(decoded).any():
        decoded = BSpline(knots, control_points, degree, extrapolate=True)(t_eval)
    return decoded.astype(np.float32)


class DriftingUnetFrankaBSplineImagePolicy(
    DriftingUnetBSplineImagePolicy
):
    """Generate B-spline parameters once, then decode control actions."""

    def __init__(self, execution_action_steps: int = 8, **kwargs):
        super().__init__(**kwargs)
        self.execution_action_steps = int(execution_action_steps)

    def predict_action(self, obs_dict, generator=None):
        result = super().predict_action(obs_dict, generator=generator)
        return decode_franka_result(result, self.bspline_degree, self.execution_action_steps)


def decode_franka_result(result, degree, num_actions):
    """Preserve the spline parameters and return the decoded control sequence."""
    bspline_action = result["action"]
    projected_parameters = []
    decoded_actions = []
    for parameters in bspline_action.detach().cpu().numpy():
        projected = _project_monotonic_knots(parameters)
        projected_parameters.append(projected)
        decoded_actions.append(
            _decode_integer_times(
                projected,
                degree=degree,
                num_actions=num_actions,
            )
        )

    result["bspline_action"] = bspline_action
    result["projected_bspline_action"] = torch.as_tensor(
        np.stack(projected_parameters),
        device=bspline_action.device,
        dtype=bspline_action.dtype,
    )
    result["action"] = torch.as_tensor(
        np.stack(decoded_actions),
        device=bspline_action.device,
        dtype=bspline_action.dtype,
    )
    return result
