"""Inspection state machine: turns detections into per-motor thrust commands.

States
  SEARCH      hold hover thrust, wait for a detection
  CONFIRMING  detection seen; it must persist for confirm_time_s (short gaps tolerated)
  DESCENDING  thrust dips below hover in proportion to the remaining distance
              (stereo depth if available, otherwise bounding-box size); the frame
              also leans towards the spill using differential thrust
  INSPECTING  target height reached: thrust back to hover (hold), timed inspection
  RECOVERING  spill lost or inspection done: ramp back to hover, then SEARCH
              (with a cooldown so the same spill does not retrigger immediately)

No hardware or library dependencies, so it can be unit-tested on any machine.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum


class State(str, Enum):
    SEARCH = "SEARCH"
    CONFIRMING = "CONFIRMING"
    DESCENDING = "DESCENDING"
    INSPECTING = "INSPECTING"
    RECOVERING = "RECOVERING"


@dataclass
class ControllerConfig:
    hover_thrust: float = 0.30
    min_thrust: float = 0.15
    confirm_time_s: float = 6.0
    dropout_grace_s: float = 0.8
    lost_timeout_s: float = 2.0
    slew_rate_per_s: float = 0.10
    inspect_distance_m: float = 0.40
    depth_gain_per_m: float = 0.20
    max_depth_error_m: float = 1.0
    target_area_frac: float = 0.35
    area_gain: float = 0.40
    inspect_hold_s: float = 5.0
    cooldown_s: float = 10.0
    enable_lean: bool = True
    lean_gain: float = 0.05
    image_top_is_front: bool = True
    mirror_x: bool = False


@dataclass
class Observation:
    t: float                  # timestamp, seconds
    detected: bool
    score: float = 0.0
    cx: float = 0.0           # box centre, normalised -1 (left) .. +1 (right)
    cy: float = 0.0           # box centre, normalised -1 (top)  .. +1 (bottom)
    area_frac: float = 0.0    # box area / image area
    depth_m: float | None = None


@dataclass
class Output:
    motors: list
    base_thrust: float
    target_thrust: float
    state: State
    confirm_progress: float   # 0..1 while confirming
    mode: str                 # "depth" | "area" | "-"
    events: list = field(default_factory=list)


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


class InspectionController:
    def __init__(self, cfg: ControllerConfig, motor_xy):
        self.cfg = cfg
        r = max(math.hypot(x, y) for x, y in motor_xy) or 1.0
        self.motor_xy = [(x / r, y / r) for x, y in motor_xy]
        self.state = State.SEARCH
        self.thrust = 0.0              # starts at zero and ramps up to hover (soft start)
        self.last_t = None
        self.first_seen = None
        self.last_seen = None
        self.last_obs = None
        self.inspect_start = None
        self.cooldown_until = -math.inf

    # ----------------------------------------------------------------- helpers
    def _descent_target(self, o: Observation):
        c = self.cfg
        if o.depth_m is not None and math.isfinite(o.depth_m):
            err = _clamp(o.depth_m - c.inspect_distance_m, 0.0, c.max_depth_error_m)
            reduction = c.depth_gain_per_m * err
            reached = o.depth_m <= c.inspect_distance_m
            mode = "depth"
        else:
            err = _clamp(c.target_area_frac - o.area_frac, 0.0, 1.0)
            reduction = c.area_gain * err
            reached = o.area_frac >= c.target_area_frac
            mode = "area"
        return max(c.min_thrust, c.hover_thrust - reduction), reached, mode

    def _lean_offsets(self, o: Observation | None):
        c = self.cfg
        if not (c.enable_lean and o is not None and self.state == State.DESCENDING):
            return [0.0] * len(self.motor_xy)
        cx = -o.cx if c.mirror_x else o.cx
        fwd = -o.cy if c.image_top_is_front else o.cy   # spill above centre -> ahead
        right = cx
        # To move towards (fwd, right) the frame tilts that way: motors on the
        # opposite side push harder, motors on the near side push less.
        return [-c.lean_gain * (fwd * x + right * y) for x, y in self.motor_xy]

    # -------------------------------------------------------------- main step
    def update(self, o: Observation) -> Output:
        c = self.cfg
        events = []
        dt = 0.0 if self.last_t is None else max(0.0, o.t - self.last_t)
        self.last_t = o.t

        if o.detected:
            self.last_seen = o.t
            self.last_obs = o
        since_seen = math.inf if self.last_seen is None else o.t - self.last_seen

        target = c.hover_thrust
        progress = 0.0
        mode = "-"

        if self.state == State.SEARCH:
            if o.detected and o.t >= self.cooldown_until:
                self.state = State.CONFIRMING
                self.first_seen = o.t
                events.append("candidate")

        elif self.state == State.CONFIRMING:
            if since_seen > c.dropout_grace_s:
                self.state = State.SEARCH
                self.first_seen = None
                events.append("candidate_lost")
            else:
                progress = _clamp((o.t - self.first_seen) / c.confirm_time_s, 0.0, 1.0)
                if progress >= 1.0:
                    self.state = State.DESCENDING
                    events.append("confirmed")

        elif self.state == State.DESCENDING:
            if since_seen > c.lost_timeout_s:
                self.state = State.RECOVERING
                events.append("lost_during_descent")
            else:
                target, reached, mode = self._descent_target(self.last_obs)
                if reached:
                    self.state = State.INSPECTING
                    self.inspect_start = o.t
                    target = c.hover_thrust
                    events.append("inspection_started")

        elif self.state == State.INSPECTING:
            if since_seen > c.lost_timeout_s:
                self.state = State.RECOVERING
                events.append("lost_during_inspection")
            elif o.t - self.inspect_start >= c.inspect_hold_s:
                self.state = State.RECOVERING
                self.cooldown_until = o.t + c.cooldown_s
                events.append("inspection_complete")

        elif self.state == State.RECOVERING:
            if abs(self.thrust - c.hover_thrust) < 0.01:
                self.state = State.SEARCH
                self.first_seen = None
                events.append("resumed_search")

        # Slew-rate limit for smooth, realistic thrust changes
        step = c.slew_rate_per_s * dt
        self.thrust += _clamp(target - self.thrust, -step, step)

        floor = c.min_thrust if self.thrust >= c.min_thrust else 0.0  # allow soft start from zero
        motors = [_clamp(self.thrust + d, floor, 1.0) for d in self._lean_offsets(self.last_obs)]
        return Output(motors, self.thrust, target, self.state, progress, mode, events)
