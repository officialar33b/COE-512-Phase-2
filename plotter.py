"""Live rolling plot of per-motor thrust, drawn with OpenCV (fast, no matplotlib needed)."""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

# Distinct BGR colours for up to 8 motors
MOTOR_COLOURS = [
    (60, 76, 231),    # red
    (113, 204, 46),   # green
    (219, 152, 52),   # blue
    (15, 196, 241),   # yellow
    (182, 89, 155),   # purple
    (34, 126, 230),   # orange
    (166, 165, 149),  # grey
    (200, 200, 0),    # teal
]
STATE_BAND_COLOURS = {
    "SEARCH": (90, 90, 90),
    "CONFIRMING": (0, 200, 255),
    "DESCENDING": (0, 0, 255),
    "INSPECTING": (255, 0, 255),
    "RECOVERING": (0, 255, 0),
}


class ThrustPlot:
    def __init__(self, width: int = 640, height: int = 360, motor_count: int = 6,
                 window_s: float = 20.0, hover: float | None = None):
        self.w, self.h = width, height
        self.n = motor_count
        self.window_s = window_s
        self.hover = hover
        self.samples = deque()  # (t, [m1..mn], state, target)
        # plot area margins
        self.l, self.r, self.t, self.b = 48, 12, 30, 46

    def add(self, t: float, motors, state: str, target: float):
        self.samples.append((t, list(motors), state, target))
        while self.samples and t - self.samples[0][0] > self.window_s:
            self.samples.popleft()

    def _xy(self, t, v, t_end, y_max):
        pw, ph = self.w - self.l - self.r, self.h - self.t - self.b
        x = self.l + pw * (1.0 - (t_end - t) / self.window_s)
        y = self.t + ph * (1.0 - v / y_max)
        return int(round(x)), int(round(y))

    def render(self) -> np.ndarray:
        img = np.full((self.h, self.w, 3), 25, np.uint8)
        pw, ph = self.w - self.l - self.r, self.h - self.t - self.b
        cv2.putText(img, "Motor thrust (normalised)", (self.l, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)

        if not self.samples:
            cv2.putText(img, "waiting for data...", (self.l + 10, self.h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1, cv2.LINE_AA)
            return img

        t_end = self.samples[-1][0]
        peak = max(max(s[1]) for s in self.samples)
        y_max = max(0.5, min(1.0, np.ceil((peak + 0.05) * 10) / 10))

        # grid + y labels
        for k in range(6):
            v = y_max * k / 5
            _, y = self._xy(t_end, v, t_end, y_max)
            cv2.line(img, (self.l, y), (self.l + pw, y), (55, 55, 55), 1)
            cv2.putText(img, f"{v:.2f}", (4, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (170, 170, 170), 1, cv2.LINE_AA)
        # x labels (seconds ago)
        for sec in range(0, int(self.window_s) + 1, 5):
            x, _ = self._xy(t_end - sec, 0, t_end, y_max)
            cv2.line(img, (x, self.t), (x, self.t + ph), (45, 45, 45), 1)
            cv2.putText(img, f"-{sec}s" if sec else "now", (x - 14, self.t + ph + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (170, 170, 170), 1, cv2.LINE_AA)

        # state band under the plot
        band_y = self.t + ph + 20
        pts = list(self.samples)
        for (t0, _, st, _), (t1, *_rest) in zip(pts, pts[1:]):
            x0, _ = self._xy(t0, 0, t_end, y_max)
            x1, _ = self._xy(t1, 0, t_end, y_max)
            cv2.rectangle(img, (max(self.l, x0), band_y), (max(self.l, x1), band_y + 6),
                          STATE_BAND_COLOURS.get(st, (90, 90, 90)), -1)

        # hover setpoint (dashed)
        if self.hover is not None:
            _, yh = self._xy(t_end, self.hover, t_end, y_max)
            for x in range(self.l, self.l + pw, 12):
                cv2.line(img, (x, yh), (min(x + 6, self.l + pw), yh), (200, 200, 200), 1)
            cv2.putText(img, "hover", (self.l + pw - 42, yh - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (200, 200, 200), 1, cv2.LINE_AA)

        # motor lines
        for i in range(self.n):
            line = np.array([self._xy(t, m[i], t_end, y_max) for t, m, _, _ in pts], np.int32)
            line[:, 0] = np.clip(line[:, 0], self.l, self.l + pw)
            if len(line) > 1:
                cv2.polylines(img, [line], False, MOTOR_COLOURS[i % 8], 2, cv2.LINE_AA)

        # legend with current values
        last = pts[-1][1]
        for i in range(self.n):
            x = self.l + (i % 6) * ((pw) // 6)
            y = self.h - 8
            cv2.rectangle(img, (x, y - 9), (x + 10, y + 1), MOTOR_COLOURS[i % 8], -1)
            cv2.putText(img, f"M{i+1} {last[i]:.2f}", (x + 14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (230, 230, 230), 1, cv2.LINE_AA)

        cv2.rectangle(img, (self.l, self.t), (self.l + pw, self.t + ph), (110, 110, 110), 1)
        return img
