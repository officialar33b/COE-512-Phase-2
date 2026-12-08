"""Oil-spill inspection demo: OAK-D Lite + YOLO / Faster R-CNN + PX4 (Pixhawk 6C).

A detection that persists for confirm_time_s (default 6 s) makes the hexacopter's
motor thrust dip below the hover setpoint to simulate descending towards the
spill, lean towards it, hold for an inspection, then climb back and resume search.

The live dashboard shows the camera feed with detections (left) and a rolling
graph of thrust per motor (right). It can also be recorded to MP4.

Usage (--model is required)
  python main.py --model models/yolo_best.pt                 # full system
  python main.py --model models/yolo_best.pt --dry-run       # no Pixhawk: graph still updates
  python main.py --model models/frcnn_best.pt --source video --path demo.mp4 --dry-run
  python main.py --model models/frcnn_best.pt --conf 0.75    # override the confidence threshold

While thrust is reduced (descending, and while it ramps back up to hover) the Pixhawk's
buzzer holds a continuous tone (px4.descent_beep in config.yaml).

All classes the model knows are detected and drawn (oil spill in red/orange, other
classes such as non-oil spill in green), but only the target classes
(detector.*.target_labels) start the confirmation and the descent.

Only detections with confidence >= the threshold (default 0.70, detector.*.score_threshold
in config.yaml) are drawn and passed to the controller.

Keys (dashboard window): q = quit, SPACE = emergency stop (motors off, program exits),
                         + / - = raise / lower the confidence threshold by 0.05 while running
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import cv2
import numpy as np
import yaml

from camera import make_source, median_depth_m
from controller import ControllerConfig, InspectionController, Observation, State
from detector import make_detector
from plotter import ThrustPlot
from px4_link import DryRunLink, PX4MotorLink

STATE_COLOURS = {
    State.SEARCH: (200, 200, 200),
    State.CONFIRMING: (0, 200, 255),
    State.DESCENDING: (0, 0, 255),
    State.INSPECTING: (255, 0, 255),
    State.RECOVERING: (0, 255, 0),
}
EVENT_TUNES = {
    "confirmed": "MFT240L8O5CEGC",
    "inspection_started": "MFT200L4O5GG",
    "inspection_complete": "MFT240L8O5GEC",
}


class DescentBuzzer:
    """Holds a continuous buzzer tone for as long as the thrust is reduced.

    PX4 plays MAVLink tunes note by note and a new tune replaces the one playing,
    so a long legato note is re-sent before it ends (no gap), and a short rest is
    sent to silence it the moment thrust is back at hover.
    """
    STOP_TUNE = "MFT255L64P64"   # a single 1/64 rest: cuts the tone immediately

    def __init__(self, link, enabled: bool, tone: str, refresh_s: float):
        self.link, self.enabled, self.tone, self.refresh_s = link, enabled, tone, refresh_s
        self.on, self._last = False, -1e9

    def update(self, active: bool, now: float) -> None:
        if not self.enabled:
            return
        if active:
            if not self.on or now - self._last >= self.refresh_s:
                self.link.beep(self.tone)
                self._last = now
                if not self.on:
                    print("Buzzer ON (thrust reduced)")
                self.on = True
        elif self.on:
            self.silence()
            print("Buzzer OFF (thrust back at hover)")

    def silence(self) -> None:
        if self.enabled and self.on:
            self.link.beep(self.STOP_TUNE)
        self.on = False


def thrust_reduced(out, hover: float) -> bool:
    """True while descending, and while thrust is still below hover on the way back up."""
    if out.state == State.DESCENDING:
        return True
    return out.state in (State.INSPECTING, State.RECOVERING) and out.base_thrust < hover - 0.005


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, metavar="PATH",
                   help="path to the trained model file (YOLO or Faster R-CNN .pt)")
    p.add_argument("--backend", choices=["auto", "yolo", "frcnn"], help="override detector.backend")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", choices=["oak", "webcam", "video"], help="override source.type")
    p.add_argument("--path", help="override source.path (webcam index or video file)")
    p.add_argument("--url", help="override px4.url")
    p.add_argument("--conf", type=float, metavar="0-1",
                   help="confidence threshold for both backends (default: config.yaml, 0.70)")
    p.add_argument("--dry-run", action="store_true", help="do not talk to the Pixhawk")
    p.add_argument("--headless", action="store_true", help="no dashboard window")
    p.add_argument("--no-record", action="store_true", help="do not save the dashboard video")
    return p.parse_args()


def load_config(args) -> dict:
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    model_path = os.path.abspath(os.path.expanduser(args.model))
    if not os.path.isfile(model_path):
        raise SystemExit(f"Model file not found: {model_path}")
    cfg["detector"]["weights"] = model_path
    if args.backend:
        cfg["detector"]["backend"] = args.backend
    if args.source:
        cfg["source"]["type"] = args.source
    if args.path is not None:
        cfg["source"]["path"] = args.path
    if args.url:
        cfg["px4"]["url"] = args.url
    if args.conf is not None:
        if not 0.0 < args.conf < 1.0:
            raise SystemExit("--conf must be between 0 and 1, e.g. --conf 0.7")
        for backend in ("yolo", "frcnn"):
            cfg["detector"].setdefault(backend, {})["score_threshold"] = args.conf
    if args.headless:
        cfg["output"]["show_window"] = False
    if args.no_record:
        cfg["output"]["record_video"] = ""
    return cfg


def draw_overlay(frame, dets, out, obs, fps, link_label, conf, buzzer_on=False):
    others = [d for d in dets if not d.is_target]
    for d in others:                                   # non-target classes: shown, never trigger
        x1, y1, x2, y2 = map(int, d.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(frame, f"{d.name or 'other'} {d.score:.2f}", (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 2)
    for i, d in enumerate([d for d in dets if d.is_target]):
        x1, y1, x2, y2 = map(int, d.box)
        colour = (0, 0, 255) if i == 0 else (0, 165, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
        label = f"{d.name or 'oil'} {d.score:.2f}"
        if i == 0 and obs.depth_m is not None:
            label += f"  {obs.depth_m:.2f} m"
        cv2.putText(frame, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)

    colour = STATE_COLOURS[out.state]
    cv2.putText(frame, f"{out.state.value}  mode:{out.mode}", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
    cv2.putText(frame, f"thrust {out.base_thrust:.2f} -> {out.target_thrust:.2f}", (10, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
    cv2.putText(frame, f"conf >= {conf:.2f}  (+/-)", (frame.shape[1] - 150, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    if buzzer_on:
        cv2.putText(frame, "BUZZER", (frame.shape[1] - 150, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(frame, f"{fps:.1f} FPS  |  {link_label}", (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    if out.state == State.CONFIRMING:
        w = frame.shape[1] - 20
        cv2.rectangle(frame, (10, 54), (10 + w, 64), (80, 80, 80), 1)
        cv2.rectangle(frame, (10, 54), (10 + int(w * out.confirm_progress), 64), colour, -1)
        cv2.putText(frame, "confirming spill...", (10, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
    return frame


def main():
    args = parse_args()
    cfg = load_config(args)
    dcfg, vcfg, pcfg, ocfg = cfg["detector"], cfg["vehicle"], cfg["px4"], cfg["output"]

    print(f"Loading detector from {dcfg['weights']} ...")
    detector = make_detector(dcfg["weights"], dcfg.get("backend", "auto"),
                             frcnn_cfg=dcfg.get("frcnn"), yolo_cfg=dcfg.get("yolo"))
    print(f"Detector ready on {detector.device}")

    print("Opening camera...")
    source = make_source(cfg["source"])

    ctrl_cfg = ControllerConfig(**cfg["controller"])
    controller = InspectionController(ctrl_cfg, vcfg["motor_xy"])

    if args.dry_run:
        link = DryRunLink(motor_count=vcfg["motor_count"])
        link_label = "DRY RUN (no Pixhawk)"
    else:
        print(f"Connecting to PX4 on {pcfg['url']} (close QGroundControl first if it uses the same port)...")
        try:
            link = PX4MotorLink(pcfg["url"], pcfg["baud"], vcfg["motor_count"],
                                pcfg["command_timeout_s"], pcfg["send_rate_hz"])
        except Exception:
            source.close()
            raise
        link_label = f"PX4 {pcfg['url']}"

    buzzer = DescentBuzzer(link, enabled=pcfg.get("descent_beep", True),
                           tone=pcfg.get("descent_tone", "MLT60L4O6C"),
                           refresh_s=float(pcfg.get("descent_beep_refresh_s", 0.5)))

    plot = ThrustPlot(width=cfg["source"].get("width", 640), height=cfg["source"].get("height", 360),
                      motor_count=vcfg["motor_count"], window_s=ocfg.get("plot_window_s", 20),
                      hover=ctrl_cfg.hover_thrust)

    log_writer, log_file = None, None
    if ocfg.get("log_csv"):
        os.makedirs(os.path.dirname(ocfg["log_csv"]) or ".", exist_ok=True)
        log_file = open(ocfg["log_csv"], "w", newline="")
        log_writer = csv.writer(log_file)
        log_writer.writerow(["t", "state", "detected", "score", "cx", "cy", "area_frac", "depth_m",
                             "base_thrust", "target_thrust"] + [f"m{i+1}" for i in range(vcfg["motor_count"])]
                            + ["events", "buzzer", "non_target_dets"])

    video_writer = None
    t0 = time.monotonic()
    fps, last_frame_t = 0.0, t0
    print("Running. Press q to quit, SPACE for emergency stop, + / - to change the confidence threshold.")
    try:
        while True:
            ok, frame, depth = source.read()
            if not ok:
                print("Camera stream ended.")
                break

            now = time.monotonic()
            dt = now - last_frame_t
            last_frame_t = now
            fps = 0.9 * fps + 0.1 * (1.0 / dt if dt > 0 else 0.0)

            dets = detector.detect(frame)                    # every class, score >= threshold
            targets = [d for d in dets if d.is_target]       # only oil spill drives the controller
            n_other = len(dets) - len(targets)
            h, w = frame.shape[:2]
            if targets:
                x1, y1, x2, y2 = targets[0].box
                obs = Observation(
                    t=now - t0, detected=True, score=targets[0].score,
                    cx=((x1 + x2) / 2 - w / 2) / (w / 2),
                    cy=((y1 + y2) / 2 - h / 2) / (h / 2),
                    area_frac=max(0.0, (x2 - x1) * (y2 - y1)) / (w * h),
                    depth_m=median_depth_m(depth, targets[0].box))
            else:
                obs = Observation(t=now - t0, detected=False)

            out = controller.update(obs)
            link.poll()
            link.set_motors(out.motors)
            if link.last_nack is not None:
                print(f"PX4 rejected actuator command (result {link.last_nack}). "
                      f"Recent PX4 messages: {link.status_texts}")
                link.last_nack = None

            # Continuous tone while thrust is reduced (sent before event tunes so a
            # "stop" never cuts off the inspection tune that follows it).
            buzzer.update(thrust_reduced(out, ctrl_cfg.hover_thrust), now)

            for ev in out.events:
                print(f"[{obs.t:7.2f}s] {ev}  -> state {out.state.value}")
                if ev == "confirmed" and buzzer.enabled:
                    continue        # the continuous descent tone replaces this tune
                if pcfg.get("beep_on_events") and ev in EVENT_TUNES:
                    link.beep(EVENT_TUNES[ev])

            plot.add(obs.t, out.motors, out.state.value, out.target_thrust)

            if log_writer:
                log_writer.writerow([f"{obs.t:.3f}", out.state.value, int(obs.detected), f"{obs.score:.3f}",
                                     f"{obs.cx:.3f}", f"{obs.cy:.3f}", f"{obs.area_frac:.4f}",
                                     "" if obs.depth_m is None else f"{obs.depth_m:.3f}",
                                     f"{out.base_thrust:.3f}", f"{out.target_thrust:.3f}"]
                                    + [f"{v:.3f}" for v in out.motors] + [";".join(out.events), int(buzzer.on), n_other])

            if ocfg.get("show_window", True) or ocfg.get("record_video"):
                video = draw_overlay(frame.copy(), dets, out, obs, fps, link_label,
                                     detector.score_threshold, buzzer.on)
                graph = plot.render()
                if graph.shape[0] != video.shape[0]:
                    graph = cv2.resize(graph, (graph.shape[1], video.shape[0]))
                dashboard = np.hstack([video, graph])

                if ocfg.get("record_video"):
                    if video_writer is None:
                        os.makedirs(os.path.dirname(ocfg["record_video"]) or ".", exist_ok=True)
                        video_writer = cv2.VideoWriter(ocfg["record_video"], cv2.VideoWriter_fourcc(*"mp4v"),
                                                       float(cfg["source"].get("fps", 15)),
                                                       (dashboard.shape[1], dashboard.shape[0]))
                    video_writer.write(dashboard)

                if ocfg.get("show_window", True):
                    cv2.imshow("Oil-spill inspection - live feed and motor thrust", dashboard)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord(" "):
                        print("EMERGENCY STOP")
                        break
                    if key in (ord("+"), ord("=")):
                        print(f"Confidence threshold -> {detector.set_threshold(detector.score_threshold + 0.05):.2f}")
                    elif key in (ord("-"), ord("_")):
                        print(f"Confidence threshold -> {detector.set_threshold(detector.score_threshold - 0.05):.2f}")
    except KeyboardInterrupt:
        print("Interrupted.")
    finally:
        try:
            buzzer.silence()
        except Exception:
            pass
        link.stop()
        link.close()
        source.close()
        if log_file:
            log_file.close()
        if video_writer is not None:
            video_writer.release()
            print(f"Dashboard video saved to {ocfg['record_video']}")
        cv2.destroyAllWindows()
        print("Motors stopped. Bye.")


if __name__ == "__main__":
    main()