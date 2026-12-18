"""Latest-frame BGR capture for the two Linux UVC devices on the inference PC."""

import fcntl
import struct
import threading
from pathlib import Path
from time import monotonic_ns as now

import cv2


def color_node(serial):
    # Each RealSense exposes multiple video nodes. Only the color stream is YUYV.
    for node in Path("/sys/class/video4linux").glob("video*"):
        if not any((p / "serial").is_file() and (p / "serial").read_text().strip() == serial
                   for p in node.resolve().parents):
            continue
        with open("/dev/" + node.name, "rb", buffering=0) as dev:
            fmt = bytearray(64)
            struct.pack_into("II", fmt, 0, 0, 1)  # index 0, VIDEO_CAPTURE
            try:
                fcntl.ioctl(dev, 0xc0405602, fmt)  # VIDIOC_ENUM_FMT
            except OSError:
                continue
            if fmt[44:48] == b"YUYV":
                return int(node.name[5:])
    raise RuntimeError(f"Missing YUYV color device for serial {serial}")


class Camera:
    def __init__(self, serial):
        self.index = color_node(serial)
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self.capture, daemon=True)

    def capture(self):
        cap = cv2.VideoCapture(self.index, cv2.CAP_V4L2)
        try:
            for key, value in [(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV")),
                               (cv2.CAP_PROP_FRAME_WIDTH, 640), (cv2.CAP_PROP_FRAME_HEIGHT, 480),
                               (cv2.CAP_PROP_FPS, 60), (cv2.CAP_PROP_BUFFERSIZE, 1)]:
                if not cap.set(key, value):
                    raise RuntimeError(f"Cannot configure video{self.index}, property {key}")
            if cap.get(cv2.CAP_PROP_FPS) != 60:
                raise RuntimeError("Unexpected camera rate")
            while not self.stop.is_set():
                ok, frame = cap.read()
                arrived = now()
                if not ok or frame.shape != (480, 640, 3):
                    raise RuntimeError(f"Bad frame on video{self.index}")
                v4l = round(cap.get(cv2.CAP_PROP_POS_MSEC) * 1e6)
                if not 0 <= arrived - v4l < 1_000_000_000:
                    raise RuntimeError("V4L2 timestamp not compatible with monotonic clock")
                self.last = (v4l, arrived, frame)
                self.ready.set()
        except Exception as exc:
            self.error = exc
            self.ready.set()
        finally:
            cap.release()

    def latest(self):
        if self.error:
            raise self.error
        return self.last

    def __enter__(self):
        self.thread.start()
        if not self.ready.wait(5):
            self.__exit__()
            raise TimeoutError("No color frames")
        try:
            self.latest()
        except Exception:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(timeout=2)
