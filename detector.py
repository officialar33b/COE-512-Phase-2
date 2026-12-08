"""Oil-spill detectors: Ultralytics YOLO or torchvision Faster R-CNN.

make_detector() picks the backend automatically from the model file:
  * Ultralytics checkpoints (yolo_best.pt, best.pt from `yolo train`) -> YoloDetector
  * torchvision Faster R-CNN (whole model or state_dict)            -> FasterRCNNDetector
Force a backend with --backend yolo|frcnn if auto-detection guesses wrong.

Classes
  * Every class the model knows (e.g. oil spill AND non-oil spill) is detected and
    returned, each flagged with is_target. Only target classes (target_labels in
    config.yaml) drive the descent; the others are just drawn and logged.

Confidence filtering (both backends)
  * Only detections with score >= score_threshold are returned (strict ">=").
    Anything below it is never drawn and never reaches the controller, so it can
    neither start nor hold the confirmation timer.
  * The threshold is also handed to the model itself (YOLO `conf=`, Faster R-CNN
    `roi_heads.score_thresh`) so weak boxes are dropped early, before NMS.
  * set_threshold() changes it while running (used by the + / - keys in main.py).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import cv2
import numpy as np
import torch

THRESHOLD_MIN, THRESHOLD_MAX = 0.05, 0.95
_EPS = 1e-4  # model-internal filters use ">", so sit just below the threshold and filter ">=" ourselves


@dataclass
class Detection:
    box: tuple  # (x1, y1, x2, y2) in pixels
    score: float
    label: int
    name: str = ""
    is_target: bool = True   # True = triggers the descent (oil spill); False = shown only


def _prep(bgr: np.ndarray, grayscale: bool) -> np.ndarray:
    """Return a BGR image; optionally grey replicated to 3 channels (SAR-trained models)."""
    if not grayscale:
        return bgr
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _clamp_threshold(value: float) -> float:
    return round(min(THRESHOLD_MAX, max(THRESHOLD_MIN, float(value))), 2)


# --------------------------------------------------------------------- YOLO
class YoloDetector:
    def __init__(self, weights: str, score_threshold: float = 0.70, target_labels=(),
                 grayscale_input: bool = False, imgsz: int = 640, device: str = "auto", **_):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise SystemExit("This is a YOLO model. Install Ultralytics: pip install ultralytics") from exc
        self.device = _resolve_device(device)
        self.model = YOLO(weights)
        self.names = self.model.names
        self.target_labels = set(target_labels or [])
        self.grayscale_input = grayscale_input
        self.imgsz = imgsz
        self.score_threshold = THRESHOLD_MIN
        self.set_threshold(score_threshold)
        print(f"YOLO classes: {self.names}")
        print(f"Descent (target) classes: "
              f"{sorted(self.target_labels) if self.target_labels else 'all'}")

    def set_threshold(self, value: float) -> float:
        self.score_threshold = _clamp_threshold(value)
        return self.score_threshold

    def detect(self, bgr: np.ndarray) -> list[Detection]:
        thr = self.score_threshold
        res = self.model.predict(_prep(bgr, self.grayscale_input), conf=max(0.0, thr - _EPS),
                                 imgsz=self.imgsz, device=self.device, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []
        boxes = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        classes = res.boxes.cls.cpu().numpy().astype(int)

        keep = scores >= thr                                   # strict ">= threshold"
        dets = [Detection(tuple(float(v) for v in b), float(s), int(c),
                          str(self.names.get(int(c), c)) if isinstance(self.names, dict) else str(c),
                          is_target=(not self.target_labels) or int(c) in self.target_labels)
                for b, s, c in zip(boxes[keep], scores[keep], classes[keep])]
        dets.sort(key=lambda d: d.score, reverse=True)
        return dets


# -------------------------------------------------------------- Faster R-CNN
class FasterRCNNDetector:
    def __init__(self, weights: str, arch: str = "resnet50_fpn", num_classes: int | str = "auto",
                 score_threshold: float = 0.70, target_labels=(1,), grayscale_input: bool = True,
                 min_size: int = 480, max_size: int = 640, device: str = "auto",
                 class_names=None, **_):
        self.device = torch.device(_resolve_device(device))
        self.target_labels = set(target_labels or [])
        self.grayscale_input = grayscale_input

        self.model, n_classes, ckpt_names = self._load(weights, arch, num_classes)
        # label 0 is background; labels 1..n-1 are the trained classes
        names = list(class_names or ckpt_names or [])
        self.names = {i + 1: (names[i] if i < len(names) else f"class_{i + 1}")
                      for i in range(max(1, n_classes - 1))}
        print(f"Faster R-CNN classes: {self.names}")
        print(f"Descent (target) classes: {sorted(self.target_labels) if self.target_labels else 'all'}")
        if hasattr(self.model, "transform"):
            self.model.transform.min_size = (int(min_size),)
            self.model.transform.max_size = int(max_size)
        self.model.eval().to(self.device)

        self.score_threshold = THRESHOLD_MIN
        self.set_threshold(score_threshold)

    def set_threshold(self, value: float) -> float:
        self.score_threshold = _clamp_threshold(value)
        # Drop weak boxes inside the model's box head (before NMS), which also saves time.
        if hasattr(self.model, "roi_heads"):
            self.model.roi_heads.score_thresh = max(0.0, self.score_threshold - _EPS)
        return self.score_threshold

    @staticmethod
    def _load(weights: str, arch: str, num_classes):
        """Return (model, num_classes incl. background, class names from the checkpoint or None)."""
        from torchvision.models import detection as tvd
        archs = {
            "resnet50_fpn": tvd.fasterrcnn_resnet50_fpn,
            "resnet50_fpn_v2": tvd.fasterrcnn_resnet50_fpn_v2,
            "mobilenet_v3_large_fpn": tvd.fasterrcnn_mobilenet_v3_large_fpn,
        }
        obj = torch.load(weights, map_location="cpu", weights_only=False)
        ckpt_names = None
        if isinstance(obj, dict):
            for key in ("classes", "class_names", "names"):
                v = obj.get(key)
                if isinstance(v, (list, tuple)):
                    ckpt_names = [str(n) for n in v if str(n).lower() not in ("background", "__background__")]
                    break
            for key in ("model", "model_state_dict", "state_dict"):
                if key in obj:
                    obj = obj[key]
                    break
        if isinstance(obj, torch.nn.Module):
            if not isinstance(obj, tvd.FasterRCNN):
                raise SystemExit(f"{weights} is a {type(obj).__name__}, not a Faster R-CNN. "
                                 f"Try --backend yolo.")
            n = int(obj.roi_heads.box_predictor.cls_score.out_features)
            return obj, n, ckpt_names
        if not isinstance(obj, dict):
            raise TypeError(f"Unsupported weights file content: {type(obj)}")

        state = {k.replace("module.", "", 1): v for k, v in obj.items()}
        key = "roi_heads.box_predictor.cls_score.weight"
        if str(num_classes) == "auto":
            if key not in state:
                raise SystemExit("Could not read the number of classes from the weights; "
                                 "set detector.frcnn.num_classes in config.yaml.")
            num_classes = int(state[key].shape[0])
        elif key in state and int(state[key].shape[0]) != int(num_classes):
            raise SystemExit(f"The model was trained with {int(state[key].shape[0])} classes "
                             f"(incl. background) but num_classes={num_classes}. Use num_classes: auto.")
        num_classes = int(num_classes)

        if arch not in archs:
            raise ValueError(f"Unknown arch '{arch}'. Choose from {list(archs)}")
        model = archs[arch](weights=None, weights_backbone=None, num_classes=num_classes)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if len(missing) > 0.5 * len(model.state_dict()):
            raise SystemExit(f"Weights do not match arch '{arch}' / num_classes={num_classes} "
                             f"({len(missing)} missing keys). Check detector settings in config.yaml.")
        if missing or unexpected:
            warnings.warn(f"Loaded with {len(missing)} missing and {len(unexpected)} unexpected keys.")
        return model, num_classes, ckpt_names

    def detect(self, bgr: np.ndarray) -> list[Detection]:
        rgb = cv2.cvtColor(_prep(bgr, self.grayscale_input), cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0).to(self.device)
        with torch.inference_mode():
            out = self.model([tensor])[0]

            keep = out["scores"] >= self.score_threshold          # strict ">= threshold"
            boxes = out["boxes"][keep].cpu().numpy()
            scores = out["scores"][keep].cpu().numpy()
            labels = out["labels"][keep].cpu().numpy()

        dets = [Detection(tuple(float(v) for v in b), float(s), int(l),
                          self.names.get(int(l), f"class_{int(l)}"),
                          is_target=(not self.target_labels) or int(l) in self.target_labels)
                for b, s, l in zip(boxes, scores, labels)]
        dets.sort(key=lambda d: d.score, reverse=True)
        return dets


# ------------------------------------------------------------------ factory
def detect_backend(weights: str) -> str:
    """Guess 'yolo' or 'frcnn' from the checkpoint contents (falls back to the file name)."""
    try:
        obj = torch.load(weights, map_location="cpu", weights_only=False)
    except ModuleNotFoundError as exc:  # pickled Ultralytics classes need ultralytics installed
        if "ultralytics" in str(exc):
            return "yolo"
        raise
    except Exception:
        return "yolo" if "yolo" in weights.lower() else "frcnn"
    if isinstance(obj, dict):
        if "train_args" in obj or "ema" in obj:
            return "yolo"
        model = obj.get("model")
        if model is not None and type(model).__module__.startswith("ultralytics"):
            return "yolo"
    elif type(obj).__module__.startswith("ultralytics"):
        return "yolo"
    return "frcnn"


def make_detector(weights: str, backend: str = "auto", frcnn_cfg: dict | None = None,
                  yolo_cfg: dict | None = None):
    if backend == "auto":
        backend = detect_backend(weights)
    print(f"Detector backend: {backend}")
    if backend == "yolo":
        det = YoloDetector(weights, **(yolo_cfg or {}))
    elif backend == "frcnn":
        det = FasterRCNNDetector(weights, **(frcnn_cfg or {}))
    else:
        raise ValueError(f"Unknown backend '{backend}'")
    print(f"Confidence threshold: {det.score_threshold:.2f} (only boxes >= this are used)")
    return det