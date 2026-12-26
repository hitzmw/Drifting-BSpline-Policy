"""Exercise the deployment path with in-memory observations and a test controller."""

import numpy as np
import pytest

from bspline_policy.deployment import rollout, transport
from bspline_policy.deployment.franka import FramePolicy, prepare_frame, validate_chunk


class TestPolicy(FramePolicy):
    __test__ = False

    def __init__(self, task):
        super().__init__(task, "rgb")
        self.windows = []

    def predict_prepared(self, obs):
        self.windows.append(obs["ee_pose"][:, 0].tolist())
        dim = 8 if self.task == "franka_bowl" else 7
        return np.zeros((8, dim), dtype=np.float32)


class Controller:
    def __init__(self):
        self.frames = 0
        self.commands = []
        self.stopped = False
        self.age = 0

    def get_observation(self):
        self.frames += 1
        return {
            "D455_color": np.zeros((240, 320, 3), dtype=np.uint8),
            "D405_color": np.zeros((240, 320, 3), dtype=np.uint8),
            "ee_pose": np.full(6, self.frames),
            "gripper_position": 0.0,
            "joint_positions": np.zeros(7),
            "timestamp": rollout.time.monotonic() - self.age,
        }

    def command_joint_position(self, command):
        self.commands.append(command)

    def stop(self):
        self.stopped = True


@pytest.fixture
def limits(monkeypatch):
    class Clock:
        now = 1.0

        def monotonic(self):
            return self.now

        def sleep(self, delay):
            self.now += delay

    monkeypatch.setattr(rollout, "time", Clock())
    return rollout.JointLimits([-1] * 7, [1] * 7, [0.1] * 7)


@pytest.mark.parametrize("task,dim", [("franka_bowl", 8), ("wipe_bb", 7)])
def test_history_and_commands(limits, task, dim):
    robot = Controller()
    policy = TestPolicy(task)
    rollout.run_episode(policy, robot, 9, mode="chunk")
    assert not robot.commands
    assert policy.windows == [[1, 2], [9, 10]]
    assert not policy.history
    rollout.run_episode(policy, robot, 9, execute=True, limits=limits, mode="chunk")
    assert robot.stopped
    assert np.stack(robot.commands).shape == (9, dim)
    assert policy.windows[-2:] == [[11, 12], [19, 20]]


def test_reject_stale_or_large_commands(limits):
    robot = Controller()
    policy = TestPolicy("franka_bowl")
    with pytest.raises(ValueError):
        rollout.run_episode(policy, robot, 1, execute=True)
    robot.age = 1.0
    with pytest.raises(TimeoutError):
        rollout.run_episode(policy, robot, 1, execute=True, limits=limits, mode="chunk")
    assert robot.stopped and not robot.commands
    robot.age = 0.0
    robot.stopped = False
    policy.predict_prepared = lambda obs: np.full((8, 8), 0.2)
    with pytest.raises(ValueError):
        rollout.run_episode(policy, robot, 1, execute=True, limits=limits, mode="chunk")
    assert robot.stopped and not robot.commands


def test_gripper_clipping_and_input_validation():
    commands = np.full((8, 8), 1.5)
    assert (validate_chunk(commands, "franka_bowl")[:, 7] == 1).all()
    assert (validate_chunk(commands[:, :7], "wipe_bb")[:, 6] == 1.5).all()
    frame = Controller().get_observation()
    frame["D455_color"][:, :, 0] = 255
    frame["ee_pose"] = np.eye(4)
    obs = prepare_frame(frame, "wipe_bb", "bgr")
    frame["D455_color"][:] = 0
    assert (obs["sideview_image"][2] == 1).all()
    assert not obs["ee_pose"].any()
    frame["joint_positions"][0] = np.nan
    with pytest.raises(ValueError):
        prepare_frame(frame, "wipe_bb")


def test_request_reply():
    policy = TestPolicy("wipe_bb")
    frame = prepare_frame(Controller().get_observation(), policy.task)
    parts = [b"wipe_bb"] + [
        np.stack([frame[k], frame[k]]).astype("<f4").tobytes()
        for k in transport._shapes(policy.task)
    ]
    status, actions = transport._reply(policy, parts)
    assert status == b"ok" and len(actions) == 8 * 7 * 4
    with pytest.raises(ValueError):
        transport._reply(policy, [b"franka_bowl", *parts[1:]])


def _linear_spline(offset=0.0, dim=7):
    # Uniform knots with a nonzero domain start. Greville abscissae give
    # a straight line with a known solution for the alignment search.
    params = np.zeros((16, dim + 1), dtype=np.float32)
    params[:, 0] = np.arange(16) + 5
    params[:, 1:8] = (np.arange(16)[:, None] - 1) * 0.01 + offset
    if dim == 8:
        params[:, 8] = 2.0
    return params


def test_continuous_alignment_and_limits():
    from bspline_policy.deployment.segments import Segment

    segment = Segment(_linear_spline(dim=8), "franka_bowl")
    assert segment.end == 9
    phase = segment.align(np.r_[np.full(7, 0.0075), -1], 1, 1.2)
    assert phase == pytest.approx(0.75, abs=1e-4)
    np.testing.assert_allclose(segment.sample(phase)[:7], 0.0075, atol=1e-6)
    assert segment.sample(phase)[7] == 1.0
    # Recover a match at 40% and stop at the midpoint for a later target.
    match = segment.align(segment.sample(3.6), 4, 1.2)
    assert match == pytest.approx(3.6, abs=1e-4)
    assert segment.align(np.ones(7), 2, 1.2) == pytest.approx(segment.end * 0.5)
    with pytest.raises(TimeoutError):
        segment.sample(9.01)
    bad = _linear_spline()
    bad[1, 1] = np.nan
    with pytest.raises(ValueError):
        Segment(bad, "wipe_bb")


def test_prediction_overlaps_sampling_and_aligns_at_handoff():
    from threading import Event, get_ident
    from bspline_policy.deployment.segments import AsyncPlanner

    start, release = Event(), Event()
    main = get_ident()
    policy = TestPolicy("wipe_bb")
    robot = Controller()

    def predict(batch):
        assert get_ident() != main
        policy.windows.append(batch["ee_pose"][:, 0].tolist())
        if len(policy.windows) == 1:
            return _linear_spline()
        start.set()
        assert release.wait(3)
        return _linear_spline(offset=0.08)

    policy.predict_spline = predict
    planner = AsyncPlanner(policy)
    previous = None

    def tick(i):
        nonlocal previous
        target = planner.tick(robot.get_observation(), previous, i * 0.05, 20 - i)
        if target is not None:
            previous = target[:7]
        return target

    try:
        assert tick(0) is None and tick(1) is None
        planner.future.result(timeout=3)
        for i in range(2, 11):
            np.testing.assert_allclose(tick(i), (i - 2) * 0.01, atol=1e-6)
        assert start.wait(3)
        # The next inference is deliberately blocked while the old spline advances.
        np.testing.assert_allclose(tick(11), 0.09, atol=1e-6)
        assert planner.requests == 2
        release.set()
        planner.future.result(timeout=3)
        np.testing.assert_allclose(tick(12), 0.09, atol=1e-6)
        np.testing.assert_allclose(tick(13), 0.10, atol=1e-6)
        assert policy.windows == [[1, 2], [10, 11]]
        assert planner.switches == 1
    finally:
        release.set()
        planner.close()


@pytest.mark.parametrize("task,dim", [("franka_bowl", 8), ("wipe_bb", 7)])
def test_async_expiry_stops_before_waiting_for_worker(limits, monkeypatch, task, dim):
    from concurrent.futures import Future
    from bspline_policy.deployment import segments

    robot = Controller()

    class SlowWorker:
        count = 0

        def __init__(self, **kwargs):
            pass

        def submit(self, *args):
            self.count += 1
            result = Future()
            if self.count == 1:
                result.set_result(segments.Segment(_linear_spline(dim=dim), task))
            return result

        def shutdown(self, **kwargs):
            assert robot.stopped

    monkeypatch.setattr(segments, "ThreadPoolExecutor", SlowWorker)
    policy = TestPolicy(task)
    with pytest.raises(TimeoutError, match="No fresh spline"):
        rollout.run_episode(policy, robot, 12, execute=True, limits=limits)
    assert len(robot.commands) == 10 and not policy.history
    np.testing.assert_allclose(robot.commands[-1][:7], 0.09, atol=1e-6)


def test_spline_wire_format():
    policy = TestPolicy("franka_bowl")
    policy.predict_spline = lambda obs: _linear_spline(dim=8)
    frame = prepare_frame(Controller().get_observation(), policy.task)
    parts = [b"spline/franka_bowl"] + [
        np.stack([frame[k], frame[k]]).astype("<f4").tobytes()
        for k in transport._shapes(policy.task)
    ]
    status, data = transport._reply(policy, parts)
    assert status == b"spline"
    np.testing.assert_array_equal(np.frombuffer(data, "<f4").reshape(16, 9), _linear_spline(dim=8))


@pytest.mark.parametrize("delay_ms, wait", [(31.6, 1), (56.0, 2)])
def test_fixed_lead_time(monkeypatch, delay_ms, wait):
    """The first prediction's latency must not change the 60 ms threshold."""
    from bspline_policy.deployment import segments

    class Worker:
        def __init__(self, **kwargs):
            self.sent = []

        def submit(self, *args):
            self.sent.append(tick)
            self.ready_ms = tick * 50 + delay_ms
            return self

        def done(self):
            return tick * 50 >= self.ready_ms

        def result(self):
            assert self.done()
            return segments.Segment(_linear_spline(), "wipe_bb")

        def shutdown(self, **kwargs):
            pass

    monkeypatch.setattr(segments, "ThreadPoolExecutor", Worker)
    planner = segments.AsyncPlanner(TestPolicy("wipe_bb"))
    robot = Controller()
    previous = None
    for tick in range(1 + wait + 8 + wait + 1):
        target = planner.tick(robot.get_observation(), previous, tick / 20, 30 - tick)
        if target is not None:
            previous = target
    # With nine intervals, 100 ms remain at phase 7 and 50 ms at phase 8.
    assert planner.pool.sent == [1, 1 + wait + 8]
    assert planner.lead_ticks == pytest.approx(1.2)
    assert planner.switches == 1
    planner.close()
