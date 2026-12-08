"""Frame sources for the oil-spill inspection demo.

Every source returns (ok, bgr_frame, depth_mm) from read():
  * bgr_frame : HxWx3 uint8 image
  * depth_mm  : HxW uint16 depth map in millimetres aligned to bgr_frame, or None
"""
from __future__ import annotations

import cv2
import numpy as np


class OpenCVSource:
    """Webcam or video file (no depth). Useful for testing without the OAK-D Lite."""

    def __init__(self, path, width: int = 640, height: int = 360, loop: bool = True):
        self.is_camera = isinstance(path, int) or str(path).isdigit()
        self.cap = cv2.VideoCapture(int(path) if self.is_camera else str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video source: {path}")
        self.size = (width, height)
        self.loop = loop

    def read(self):
        ok, frame = self.cap.read()
        if not ok and not self.is_camera and self.loop:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        if not ok:
            return False, None, None
        return True, cv2.resize(frame, self.size), None

    def close(self):
        self.cap.release()


class OakSource:
    """Luxonis OAK-D Lite: RGB preview plus stereo depth aligned to the RGB camera.

    Written for the depthai v2 API (pip install "depthai>=2.24,<3").
    """

    def __init__(self, width: int = 640, height: int = 360, fps: int = 15, use_depth: bool = True):
        import depthai as dai

        if not hasattr(dai.node, "XLinkOut"):
            raise RuntimeError("depthai v3 detected. Install the v2 API: pip install 'depthai>=2.24,<3'")

        self.size = (width, height)
        self.use_depth = use_depth
        self.last_depth = None

        pipeline = dai.Pipeline()

        cam = pipeline.create(dai.node.ColorCamera)
        cam.setBoardSocket(dai.CameraBoardSocket.CAM_A)
        cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
        cam.setIspScale(1, 3)  # 1920x1080 -> 640x360
        cam.setInterleaved(False)
        cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
        cam.setFps(fps)

        xout_rgb = pipeline.create(dai.node.XLinkOut)
        xout_rgb.setStreamName("rgb")
        cam.isp.link(xout_rgb.input)

        if use_depth:
            left = pipeline.create(dai.node.MonoCamera)
            right = pipeline.create(dai.node.MonoCamera)
            left.setBoardSocket(dai.CameraBoardSocket.CAM_B)
            right.setBoardSocket(dai.CameraBoardSocket.CAM_C)
            for mono in (left, right):
                mono.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
                mono.setFps(fps)

            stereo = pipeline.create(dai.node.StereoDepth)
            stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.HIGH_DENSITY)
            stereo.setLeftRightCheck(True)
            stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
            stereo.setOutputSize(640, 360)
            left.out.link(stereo.left)
            right.out.link(stereo.right)

            xout_depth = pipeline.create(dai.node.XLinkOut)
            xout_depth.setStreamName("depth")
            stereo.depth.link(xout_depth.input)

        self.device = dai.Device(pipeline)
        self.q_rgb = self.device.getOutputQueue("rgb", maxSize=4, blocking=False)
        self.q_depth = self.device.getOutputQueue("depth", maxSize=4, blocking=False) if use_depth else None

    def read(self):
        msg = self.q_rgb.get()  # blocks until a frame arrives
        frame = msg.getCvFrame()
        if frame.shape[1] != self.size[0] or frame.shape[0] != self.size[1]:
            frame = cv2.resize(frame, self.size)

        if self.q_depth is not None:
            dmsg = self.q_depth.tryGet()
            if dmsg is not None:
                depth = dmsg.getFrame()
                if depth.shape[1] != self.size[0] or depth.shape[0] != self.size[1]:
                    depth = cv2.resize(depth, self.size, interpolation=cv2.INTER_NEAREST)
                self.last_depth = depth
        return True, frame, self.last_depth

    def close(self):
        self.device.close()


def make_source(cfg: dict):
    kind = cfg.get("type", "oak")
    w, h = cfg.get("width", 640), cfg.get("height", 360)
    if kind == "oak":
        return OakSource(w, h, cfg.get("fps", 15), cfg.get("use_depth", True))
    if kind in ("webcam", "video"):
        return OpenCVSource(cfg.get("path", 0), w, h)
    raise ValueError(f"Unknown source type: {kind}")


def median_depth_m(depth_mm: np.ndarray | None, box) -> float | None:
    """Robust distance (metres) to the centre half of a bounding box; None if unavailable."""
    if depth_mm is None:
        return None
    x1, y1, x2, y2 = [int(v) for v in box]
    w, h = x2 - x1, y2 - y1
    cx1, cy1 = max(0, x1 + w // 4), max(0, y1 + h // 4)
    cx2, cy2 = min(depth_mm.shape[1], x2 - w // 4), min(depth_mm.shape[0], y2 - h // 4)
    patch = depth_mm[cy1:cy2, cx1:cx2]
    valid = patch[patch > 0]
    if valid.size < 20:
        return None
    return float(np.median(valid)) / 1000.0
