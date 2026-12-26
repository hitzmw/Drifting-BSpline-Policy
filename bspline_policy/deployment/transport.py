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
    spline = parts and parts[0] == b"spline/" + task.encode()
    if len(parts) != len(fields) + 1 or not (spline or parts[0] == task.encode()):
        raise ValueError("Wrong task or observation count")
    batch = {}
    for (key, shape), buf in zip(fields.items(), parts[1:]):
        x = np.frombuffer(buf, dtype="<f4").reshape(shape).copy()
        if not np.isfinite(x).all():
            raise ValueError("Invalid observations")
        batch[key] = x
    if spline:
        params = np.asarray(policy.predict_spline(batch), dtype="<f4")
        if params.shape != (16, ACTION_DIMS[task] + 1) or not np.isfinite(params).all():
            raise ValueError("Invalid spline from inference server")
        return [b"spline", params.tobytes()]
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
        self.port = port
        self.timeout_ms = timeout_ms

    def _request(self, batch, *, spline):
        header = self.task.encode()
        if spline:
            header = b"spline/" + header
        parts = [header] + [
            batch[k].astype("<f4", copy=False).tobytes() for k in _shapes(self.task)
        ]
        # A ZeroMQ socket must be opened, used and closed on the same thread.
        with zmq.Context.instance().socket(zmq.REQ) as socket:
            socket.linger = 0
            socket.sndtimeo = socket.rcvtimeo = self.timeout_ms
            socket.connect(f"tcp://127.0.0.1:{self.port}")
            socket.send_multipart(parts)
            status, data = socket.recv_multipart()
        if status != (b"spline" if spline else b"ok"):
            raise RuntimeError("Unexpected inference response")
        dim = ACTION_DIMS[self.task]
        shape = (16, dim + 1) if spline else (8, dim)
        return np.frombuffer(data, dtype="<f4").reshape(shape).copy()

    def predict_spline(self, batch):
        return self._request(batch, spline=True)

    def predict_prepared(self, batch):
        return self._request(batch, spline=False)
