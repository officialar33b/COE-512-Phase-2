# Oil-Spill Inspection Demo — OAK-D Lite + YOLO / Faster R-CNN + PX4 (Pixhawk 6C)

COE 512 Phase 2 project. A downward-facing OAK-D Lite camera on a hexacopter frame
runs our trained oil-spill detector (Ultralytics YOLO or torchvision Faster R-CNN,
selected automatically from the model file). When a spill stays in view for
**6 seconds**, the motors' thrust dips below a hover setpoint to simulate the drone
**descending towards the spill**, the frame **leans towards it** with differential
thrust, holds for a timed **inspection**, then climbs back and resumes searching.
The vehicle is **not flown**: motors are driven while the Pixhawk is disarmed,
using PX4's actuator-test interface.

> ⚠️ **Safety:** remove all propellers. Secure the frame to the bench. Keep the
> battery plug within reach. SPACE in the video window or Ctrl+C stops the motors,
> and PX4 stops them by itself 1 s after the last command if the program dies.

---

## 1. How it works

```
OAK-D Lite ──RGB + depth──► YOLO / Faster R-CNN ──detections──► Inspection state machine
                                                             │
                                                 per-motor thrust (0..1)
                                                             ▼
                                   pymavlink ──MAV_CMD_ACTUATOR_TEST──► PX4 ──PWM──► ESCs ──► motors
```

| State | Behaviour |
|---|---|
| SEARCH | Motors at hover thrust (soft-start ramp from zero) |
| CONFIRMING | Spill detected; must persist **6 s** (gaps < 0.8 s tolerated). Progress bar shown |
| DESCENDING | Thrust dips below hover in proportion to the remaining distance: **stereo depth** to the spill (OAK-D Lite) or, without depth, **bounding-box size**. Frame leans towards the spill |
| INSPECTING | Target reached (≤ 0.40 m, or box ≥ 35 % of image): thrust back to hover (height hold) for 5 s |
| RECOVERING | Spill lost or inspection complete: back to hover, then SEARCH (10 s cooldown) |

Thrust changes are slew-rate limited (0.10 per second) so they look like real
altitude changes. All thresholds are in `config.yaml`.

## 2. Files

| File | Purpose |
|---|---|
| `main.py` | Entry point: camera → detector → controller → PX4, live dashboard, video + CSV log |
| `camera.py` | OAK-D Lite (RGB + aligned depth), webcam or video-file sources |
| `detector.py` | YOLO and Faster R-CNN backends, auto-detected from the model file |
| `plotter.py` | Live rolling graph of thrust per motor (OpenCV) |
| `controller.py` | Inspection state machine (pure Python, no hardware needed) |
| `px4_link.py` | MAVLink actuator-test commands, arming check, buzzer tunes; dry-run stand-in |
| `test_controller.py` | Offline test of the state machine |
| `config.yaml` | All settings |
| `requirements.txt` | Python dependencies |

## 3. Hardware

| Item | Notes |
|---|---|
| Pixhawk 6C running **PX4** (stable) | Connected to the laptop by USB |
| Hexacopter frame, 6 × ESC + motor | Props **removed** |
| ESCs | PWM. Hobbywing Skywalker or BLHeli |
| Luxonis OAK-D Lite | USB 3 to the laptop, mounted facing down, image top towards the nose |
| LiPo battery + power module | Within the ESCs' rated cell count |
| Laptop | Ubuntu 22.04/24.04. A GPU is optional (CPU gives a few FPS, which is enough) |

**ESC wiring:** use the breakout board on **I/O PWM OUT**, ESCs 1–6 on outputs 1–6.
Plug orientation: **black/brown on the − (GND) row**, signal on **S**. Pull the red
BEC wire out of all but one ESC plug (or all of them).

## 4. PX4 setup (QGroundControl, once)

1. **Firmware:** flash PX4 stable (Vehicle Setup → Firmware).
2. **Airframe:** Multicopter → Generic Hexarotor X.
3. **Sensors:** calibrate accelerometer, gyro and compass.
4. **Actuators → PWM MAIN:** MAIN 1–6 = Motor 1–6. Disarmed 1000, Min 1000, Max 2000.
   - Hobbywing Skywalker ESCs: set the group rate to **50 Hz**.
   - BLHeli ESCs: 400 Hz is fine.
5. **Power → Calibrate ESCs** (props off, follow the prompts).
6. Check with the QGC sliders (Actuators → Enable sliders) that every motor spins.
7. Leave the vehicle **disarmed**. Actuator test is refused while armed.
   `COM_MOT_TEST_EN` must be 1 (the default).

## 5. Software installation (Ubuntu)

```bash
sudo apt update && sudo apt install -y python3-venv python3-pip git
git clone <repo-url> oilspill_px4 && cd oilspill_px4     # or unzip the submission
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
# NVIDIA GPU (optional): install the CUDA build of torch from https://pytorch.org first

# OAK-D Lite USB permissions
echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' | sudo tee /etc/udev/rules.d/80-movidius.rules
sudo udevadm control --reload-rules && sudo udevadm trigger

# Serial port permissions for the Pixhawk (log out and back in afterwards)
sudo usermod -aG dialout $USER
```

Keep the trained model anywhere you like; you pass its path with `--model` every
time you run the program (it is not read from the config). The backend is detected
automatically (`--backend yolo|frcnn` forces it).

- **YOLO:** `detector.yolo` in `config.yaml`. Class ids are 0-based. `target_labels: []` accepts every class.
- **Faster R-CNN:** `detector.frcnn` must match training: `arch`, `num_classes`, `target_labels`, and `grayscale_input`.

## 6. Running

**Step 1: logic test (no hardware)**
```bash
python test_controller.py
```

**Step 2: detector test without the Pixhawk**
```bash
python main.py --model ~/models/yolo_best.pt --dry-run                                  # OAK-D Lite
python main.py --model ~/models/yolo_best.pt --dry-run --source webcam --path 0         # laptop webcam
python main.py --model ~/models/yolo_best.pt --dry-run --source video --path demo.mp4   # recorded video
```
Show a printed or on-screen SAR oil-spill image to the camera. Check that the box
appears, the confirmation bar fills over 6 s, and the state reaches DESCENDING.

**Step 3: full system**
1. Close QGroundControl (it holds the Pixhawk's USB port), or route MAVLink with
   `mavlink-routerd` and set `px4.url` to the UDP endpoint.
2. Connect the battery (props off) and wait for the ESC ready tones.
3. Run:
```bash
python main.py --model ~/models/yolo_best.pt     # uses px4.url (default /dev/ttyACM0)
```
The motors ramp up to hover thrust. Show the spill image. After 6 s, thrust dips
(buzzer tune), the frame leans towards the spill, and thrust returns to hover as
the image is brought closer (simulating arrival). It holds for 5 s, then resumes search.

**Live dashboard:** the camera feed with detection boxes, state, confirmation bar and FPS
is on the left. A rolling 20 s graph of **thrust per motor** is on the right, with the hover
setpoint (dashed) and a colour band showing the state over time (grey search, yellow
confirming, red descending, magenta inspecting, green recovering).

Keys: **q** quit · **SPACE** emergency stop. Every run saves `logs/run.mp4` (the
dashboard video, which you can use in the presentation) and `logs/run.csv` (state, detection,
depth, per-motor thrust) for plotting in the report. `--no-record` turns off the video.

## 7. Tuning (config.yaml)

| Want | Change |
|---|---|
| Faster or slower trigger | `controller.confirm_time_s` |
| Motors too fast or too slow at hover | `controller.hover_thrust` |
| Deeper or shallower descent | `depth_gain_per_m` / `area_gain`, `min_thrust` |
| Smoother ramps | lower `slew_rate_per_s` |
| Lean goes the wrong way | `image_top_is_front`, `mirror_x` |
| False detections | raise `detector.score_threshold` |
| Low FPS | lower `detector.min_size` / `max_size`, or use a GPU |

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `Model file not found` | Check the path given to `--model` (use an absolute path if unsure) |
| `No module named 'serial'` | `pip install pyserial` |
| `This is a YOLO model. Install Ultralytics` | `pip install ultralytics` |
| `No heartbeat` | Close QGC; check `ls /dev/ttyACM*`; check the user is in the `dialout` group |
| `Vehicle is ARMED` | Disarm in QGC |
| PX4 rejected actuator command | Vehicle armed, `COM_MOT_TEST_EN`=0, or Actuators not assigned |
| Motors silent but commands accepted | ESC plug orientation, 50 Hz for Hobbywing, Calibrate ESCs |
| ESC repeats a beep every ~2 s | ESC receives no signal: check wiring, header (I/O → MAIN) and signal row |
| `Weights do not match arch` | Set `arch` / `num_classes` to match training |
| `depthai v3 detected` | `pip install "depthai>=2.24,<3"` |
| Depth always empty | Spill closer than ~0.2 m or a textureless surface. Area mode is used automatically |

## 9. Reproducing the results

1. Install (§5) and configure PX4 (§4).
2. `python test_controller.py`. Expected: both modes print `OK`.
3. Run the full system (§6, step 3) with the test images. Present each image for
   at least 10 s, then remove it.
4. Use `logs/run.csv` for the thrust-vs-time and detection-timeline figures.
