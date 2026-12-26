"""Run the policy against a site's Franka controller at the demonstration rate."""

from collections import deque
import time

import numpy as np

from bspline_policy.deployment.franka import validate_chunk
from bspline_policy.deployment.segments import AsyncPlanner, PERIOD


def _vector(values):
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (7,) or not np.isfinite(array).all():
        raise ValueError("Expected seven finite joint values")
    return array


class JointLimits:
    """Reject commands outside the operator's joint and per-tick bounds."""

    def __init__(self, minimum, maximum, max_step):
        self.lower = _vector(minimum)
        self.upper = _vector(maximum)
        self.step = _vector(max_step)
        if np.any(self.lower >= self.upper) or np.any(self.step <= 0):
            raise ValueError("Invalid joint limits")

    def check(self, target, measured, previous):
        q = _vector(target[:7])
        if np.any(q < self.lower) or np.any(q > self.upper):
            raise ValueError("Joint position outside limits")
        if np.any(np.abs(q - _vector(measured)) > self.step):
            raise ValueError("Target too far from measured joints")
        if previous is not None and np.any(np.abs(q - previous) > self.step):
            raise ValueError("Joint target changed too quickly")


def run_episode(
    policy, robot, steps, *, execute=False, limits=None, cameras=None,
    mode="async", lead_ms=60,
):
    """Refresh history every tick. Only explicit execution may issue commands.

    The controller supplies get_observation(), command_joint_position(action)
    and stop(). Live observations include joint_positions and timestamp from
    time.monotonic() at acquisition. The controller owns its hardware watchdog.
    """
    if steps < 1:
        raise ValueError("Expected a positive step count")
    if execute and not isinstance(limits, JointLimits):
        raise ValueError("Provide joint limits before enabling execution")
    if execute and not all(callable(getattr(robot, k, None)) for k in (
        "get_observation", "command_joint_position", "stop"
    )):
        raise TypeError("Incomplete Franka controller interface")

    if mode not in ("async", "chunk"):
        raise ValueError("Unknown rollout mode")
    pending = deque()
    period = PERIOD
    previous = None
    count = 0
    last_stamps = None
    policy.reset()
    planner = AsyncPlanner(policy, lead_ms) if mode == "async" else None
    try:
        next_tick = time.monotonic()
        while count < steps:
            time.sleep(max(0.0, next_tick - time.monotonic()))
            deadline = next_tick + period
            frame = dict(robot.get_observation())
            stamps = [float(frame["timestamp"])] if execute else []
            if cameras is not None:
                for key, camera in zip(("sideview_image", "wrist_image"), cameras):
                    stamp_ns, _, bgr = camera.latest()
                    frame[key] = bgr[..., ::-1]
                    if execute:
                        stamps.append(stamp_ns / 1e9)
            if planner is not None:
                target = planner.tick(frame, previous, time.monotonic(), steps - count)
            else:
                actions = policy.step(frame, infer=not pending)
                if actions is not None:
                    pending.extend(validate_chunk(actions, policy.task))
                target = pending.popleft().copy() if pending else None
            if execute:
                now = time.monotonic()
                if (now > deadline or any(not 0 <= now - stamp <= period for stamp in stamps)
                        or (last_stamps is not None and
                            any(t <= old for t, old in zip(stamps, last_stamps)))):
                    raise TimeoutError("Stale observation or missed control deadline")
                last_stamps = stamps
            if target is not None:
                if execute:
                    limits.check(target, frame["joint_positions"], previous)
                    robot.command_joint_position(target.copy())
                previous = target[:7].copy()
                count += 1
            next_tick = deadline
            if time.monotonic() > deadline:
                if execute:
                    raise TimeoutError("Controller missed its next tick")
                next_tick = time.monotonic()
    finally:
        # Signal the controller before waiting for any outstanding inference.
        try:
            if execute:
                robot.stop()
        finally:
            if planner is not None:
                planner.close()
                print(
                    f"Spline requests={planner.requests}, aligned switches={planner.switches}, "
                    f"lead={planner.lead_ticks * PERIOD * 1000:.0f} ms"
                )
            policy.reset()
    return count
