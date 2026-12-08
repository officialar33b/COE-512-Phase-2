"""Offline test of the inspection state machine (no camera, model or Pixhawk needed).

Run:  python test_controller.py
Simulates: 2 s of nothing, a brief false positive, a spill held steady
(6 s confirmation), the spill "approaching" (box grows / depth shrinks),
inspection hold, then the spill removed. Prints state changes and thrust.
"""
from controller import ControllerConfig, InspectionController, Observation, State

MOTOR_XY = [(0, 1.64), (0, -1.64), (1.41, -0.82), (-1.41, 0.82), (1.41, 0.82), (-1.41, -0.82)]


def run(use_depth: bool):
    c = InspectionController(ControllerConfig(), MOTOR_XY)
    dt, t = 0.1, 0.0
    seen_states = []
    min_thrust = 1.0
    while t < 45.0:
        if 3.0 <= t < 3.3:                       # false positive (too short to confirm)
            o = Observation(t, True, 0.7, 0.0, 0.0, 0.05, 1.5 if use_depth else None)
        elif 5.0 <= t < 30.0:                    # real spill, slightly ahead-right
            approach = max(0.0, min(1.0, (t - 11.0) / 10.0))
            area = 0.05 + 0.35 * approach
            depth = 1.5 - 1.2 * approach
            o = Observation(t, True, 0.85, 0.3, -0.4, area, depth if use_depth else None)
        else:
            o = Observation(t, False)
        out = c.update(o)
        if not seen_states or seen_states[-1] != out.state:
            seen_states.append(out.state)
            print(f"t={t:5.1f}s  {out.state.value:11s} base={out.base_thrust:.3f} "
                  f"motors={[round(m, 3) for m in out.motors]}")
        if out.state == State.DESCENDING:
            min_thrust = min(min_thrust, out.base_thrust)
        t = round(t + dt, 3)

    assert State.DESCENDING in seen_states, "never descended"
    assert State.INSPECTING in seen_states, "never inspected"
    assert seen_states[-1] == State.SEARCH, "did not return to search"
    assert min_thrust < ControllerConfig().hover_thrust - 0.02, "thrust never dipped"
    print(f"OK ({'depth' if use_depth else 'area'} mode), lowest descent thrust {min_thrust:.3f}\n")


if __name__ == "__main__":
    run(use_depth=True)
    run(use_depth=False)
