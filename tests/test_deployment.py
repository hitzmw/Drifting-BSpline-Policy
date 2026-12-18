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
    rollout.run_episode(policy, robot, 9)
    assert not robot.commands
    assert policy.windows == [[1, 2], [9, 10]]
    assert not policy.history
    rollout.run_episode(policy, robot, 9, execute=True, limits=limits)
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
        rollout.run_episode(policy, robot, 1, execute=True, limits=limits)
    assert robot.stopped and not robot.commands
    robot.age = 0.0
    robot.stopped = False
    policy.predict_prepared = lambda obs: np.full((8, 8), 0.2)
    with pytest.raises(ValueError):
        rollout.run_episode(policy, robot, 1, execute=True, limits=limits)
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
