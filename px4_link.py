"""MAVLink link to PX4 for bench motor control (vehicle stays DISARMED).

Uses MAV_CMD_ACTUATOR_TEST (the same command as QGC's Actuators sliders).
Each command carries a timeout, so if this program stops or the USB cable is
pulled, PX4 stops the motors by itself after `command_timeout_s`.
"""
from __future__ import annotations

import math
import time

from pymavlink import mavutil

MAV_CMD_ACTUATOR_TEST = 310
ACTUATOR_OUTPUT_FUNCTION_MOTOR1 = 1  # MOTOR1..MOTOR16 = 1..16


class PX4MotorLink:
    def __init__(self, url: str, baud: int = 57600, motor_count: int = 6,
                 command_timeout_s: float = 1.0, send_rate_hz: float = 10.0):
        self.motor_count = motor_count
        self.timeout_s = command_timeout_s
        self.min_interval = 1.0 / send_rate_hz
        self.last_send = 0.0
        self.armed = False
        self.last_nack = None
        self.status_texts = []

        self.m = mavutil.mavlink_connection(url, baud=baud, source_system=255, source_component=190)
        hb = self.m.wait_heartbeat(timeout=10)
        if hb is None:
            raise RuntimeError(f"No heartbeat from {url}. Is QGroundControl holding the port?")
        self.sys = self.m.target_system
        self.comp = self.m.target_component or 1
        self.armed = bool(hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
        if hb.autopilot != mavutil.mavlink.MAV_AUTOPILOT_PX4:
            print("WARNING: autopilot is not PX4; MAV_CMD_ACTUATOR_TEST may be rejected.")
        print(f"Connected to system {self.sys}, component {self.comp} (armed={self.armed})")

    def poll(self):
        """Drain incoming messages: arming state, command ACKs, status text."""
        while True:
            msg = self.m.recv_match(blocking=False)
            if msg is None:
                break
            t = msg.get_type()
            if t == "HEARTBEAT" and msg.get_srcSystem() == self.sys and msg.get_srcComponent() == 1:
                self.armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
            elif t == "COMMAND_ACK" and msg.command == MAV_CMD_ACTUATOR_TEST:
                if msg.result != mavutil.mavlink.MAV_RESULT_ACCEPTED:
                    self.last_nack = msg.result
            elif t == "STATUSTEXT":
                self.status_texts.append(msg.text)
                self.status_texts = self.status_texts[-5:]

    def _send(self, motor_index: int, value: float, timeout: float):
        self.m.mav.command_long_send(
            self.sys, self.comp, MAV_CMD_ACTUATOR_TEST, 0,
            float(value), float(timeout), 0, 0,
            ACTUATOR_OUTPUT_FUNCTION_MOTOR1 + motor_index, 0, 0)

    def set_motors(self, values):
        """values: list of 0..1 per motor. Rate-limited to send_rate_hz."""
        now = time.monotonic()
        if now - self.last_send < self.min_interval:
            return
        self.last_send = now
        if self.armed:
            raise RuntimeError("Vehicle is ARMED. Actuator test only runs disarmed; disarm first.")
        for i, v in enumerate(values[: self.motor_count]):
            self._send(i, max(0.0, min(1.0, v)), self.timeout_s)

    def stop(self):
        for _ in range(3):  # repeat in case a packet is lost
            for i in range(self.motor_count):
                self._send(i, math.nan, 0.0)  # NaN = motor off
            time.sleep(0.05)

    def beep(self, tune: str = "MFT240L8O5CEG"):
        try:
            self.m.mav.play_tune_send(self.sys, self.comp, tune.encode()[:30])
        except Exception as exc:  # buzzer is optional
            print(f"(beep failed: {exc})")

    def close(self):
        self.m.close()


class DryRunLink:
    """Stand-in for PX4MotorLink: prints commands instead of sending them."""

    def __init__(self, motor_count: int = 6, **_):
        self.motor_count = motor_count
        self.armed = False
        self.last_nack = None
        self.status_texts = []
        self._last_print = 0.0

    def poll(self):
        pass

    def set_motors(self, values):
        now = time.monotonic()
        if now - self._last_print > 1.0:
            self._last_print = now
            print("[dry-run] motors:", " ".join(f"{v:.2f}" for v in values))

    def stop(self):
        print("[dry-run] motors stopped")

    def beep(self, tune: str = ""):
        print("[dry-run] beep")

    def close(self):
        pass
