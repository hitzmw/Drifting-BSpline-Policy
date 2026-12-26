"""Nonblocking prediction and joint-space alignment of continuous Franka splines."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize_scalar

from bspline_policy.deployment.franka import ACTION_DIMS
from bspline_policy.policy.drifting_unet_franka_bspline_image_policy import (
    _project_monotonic_knots,
)


PERIOD = 1 / 20


class Segment:
    """A cubic prediction in demonstration ticks, with the valid interval rebased to zero."""

    def __init__(self, parameters, task):
        if np.shape(parameters) != (16, 1 + ACTION_DIMS[task]):
            raise ValueError("Invalid spline dimensions")
        params = _project_monotonic_knots(parameters)
        knots = params[:, 0] - params[3, 0]
        if not (np.isfinite(knots).all() and np.all(np.diff(knots) > 0)):
            raise ValueError("Invalid projected knots")
        self.end = float(knots[-4])
        self.curve = BSpline(knots, params[:-4, 1:], 3, extrapolate=False)
        self.gripper = task == "franka_bowl"

    def sample(self, phase):
        if not 0 <= phase <= self.end:
            raise TimeoutError("No fresh spline available at the control tick")
        target = self.curve(phase).astype(np.float32)
        if not np.isfinite(target).all():
            raise ValueError("Nonfinite spline sample")
        if self.gripper:
            target[7] = np.clip(target[7], -1, 1)
        return target

    def align(self, previous, elapsed_ticks, lead_ticks):
        """Search the leading portion of the incoming spline against the last command."""
        if previous is None:
            return 0.0
        limit = self.end * 0.5
        if self.end > lead_ticks + 0.1:
            limit = min(limit, self.end - lead_ticks - 0.1)
        joints = previous[:7]

        def distance(t):
            return float(np.abs(self.curve(t)[:7] - joints).sum())

        # Start with the inference delay. Expand the search if any joint differs
        # by more than 0.1 rad. The gripper never contributes to the distance.
        upper = min(max(elapsed_ticks, 1.0), limit)
        best = 0.0
        while True:
            grid = np.linspace(0, upper, 33)
            errors = np.abs(self.curve(grid)[:, :7] - joints).sum(axis=1)
            i = int(errors.argmin())
            bounds = (grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)])
            result = minimize_scalar(distance, bounds=bounds, method="bounded")
            if not result.success:
                raise RuntimeError("Spline alignment failed")
            best = float(min((best, grid[i], result.x), key=distance))
            if upper >= limit or np.abs(self.curve(best)[:7] - joints).max() <= 0.1:
                return best
            upper = min(1.5 * upper, limit)


def _infer(policy, frames):
    # Only the worker owns inference. The controller may already be observing
    # the next frame, so use a snapshot of the two immutable prepared frames.
    batch = {key: np.stack([frame[key] for frame in frames]) for key in frames[0]}
    return Segment(policy.predict_spline(batch), policy.task)


class AsyncPlanner:
    """One in-flight prediction per episode. Only the control thread changes plans."""

    def __init__(self, policy, lead_ms=60):
        if not np.isfinite(lead_ms) or lead_ms <= 0:
            raise ValueError("Expected a positive prediction lead time")
        self.policy = policy
        self.lead_ticks = lead_ms / (1000 * PERIOD)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="franka-inference")
        self.future = None
        self.active = None
        self.phase = 0.0
        self.requests = 0
        self.switches = 0

    def tick(self, frame, previous, now, steps_left):
        self.policy.observe(frame)
        if self.future is not None:
            elapsed = now - self.requested
            if elapsed > 1.0:
                raise TimeoutError("Franka prediction timed out")
            if self.future.done():
                incoming = self.future.result()
                self.future = None
                self.phase = incoming.align(previous, elapsed / PERIOD, self.lead_ticks)
                self.switches += int(self.active is not None)
                self.active = incoming

        target = None
        if self.active is not None:
            target = self.active.sample(self.phase)
            remaining = self.active.end - self.phase
            self.phase += 1.0
            needs_prediction = remaining <= self.lead_ticks and remaining < steps_left - 1
        else:
            needs_prediction = True

        if needs_prediction and self.future is None and len(self.policy.history) == 2:
            self.requested = now
            self.future = self.pool.submit(_infer, self.policy, tuple(self.policy.history))
            self.requests += 1
        return target

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
