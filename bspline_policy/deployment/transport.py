"""Optional loopback ZeroMQ inference with a fixed, pickle-free wire format."""

import numpy as np
import zmq

from bspline_policy.deployment.franka import ACTION_DIMS, FramePolicy, validate_chunk


def _shapes(task):
    fields = {
        "sideview_image": (2, 3, 128, 128),
        "wrist_image": (2, 3, 128, 128),
        "ee_pose": (2, 6),
    }
    if task == "franka_bowl":
        fields["gripper_pos"] = (2, 1)
    else:
        fields["joint_positions"] = (2, 7)
    return fields


def _reply(policy, parts):
    task = policy.task
    fields = _shapes(task)
    if len(parts) != len(fields) + 1 or parts[0] != task.encode():
        raise ValueError("Wrong task or observation count")
    batch = {}
    for (key, shape), buf in zip(fields.items(), parts[1:]):
        x = np.frombuffer(buf, dtype="<f4").reshape(shape).copy()
        if not np.isfinite(x).all():
            raise ValueError("Invalid observations")
        batch[key] = x
    actions = validate_chunk(policy.predict_prepared(batch), task)
    return [b"ok", actions.astype("<f4", copy=False).tobytes()]


def serve(policy, port):
    with zmq.Context.instance().socket(zmq.REP) as socket:
        socket.linger = 0
        socket.maxmsgsize = 2 * 3 * 128 * 128 * 4
        socket.bind(f"tcp://127.0.0.1:{port}")
        print(f"Serving {policy.task} on loopback port {port}", flush=True)
        while True:
            parts = socket.recv_multipart()
            try:
                response = _reply(policy, parts)
            except Exception as error:
                print(f"Inference failed: {error}", flush=True)
                response = [b"error", b"Franka inference failed"]
            socket.send_multipart(response)


class PolicyClient(FramePolicy):
    """Keep history client-side and send one window for each new action chunk."""

    def __init__(self, task, port, color_order="rgb", timeout_ms=1000):
        super().__init__(task, color_order)
        self.socket = zmq.Context.instance().socket(zmq.REQ)
        self.socket.linger = 0
        self.socket.sndtimeo = self.socket.rcvtimeo = timeout_ms
        self.socket.connect(f"tcp://127.0.0.1:{port}")

    def predict_prepared(self, batch):
        parts = [self.task.encode()] + [
            batch[k].astype("<f4", copy=False).tobytes() for k in _shapes(self.task)
        ]
        self.socket.send_multipart(parts)
        status, data = self.socket.recv_multipart()
        if status != b"ok":
            raise RuntimeError(data.decode())
        return np.frombuffer(data, dtype="<f4").reshape(8, ACTION_DIMS[self.task]).copy()

    def close(self):
        self.socket.close()
