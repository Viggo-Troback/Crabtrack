"""Trained YOLO-pose detector (4 carapace keypoints: front, rear, left, right)."""

from __future__ import annotations

import numpy as np

from crabtrack.detection.base import Detection


class YoloPoseDetector:
    def __init__(self, weights: str, conf: float = 0.35, imgsz: int = 1280, device: str | None = None,
                 model=None):
        from ultralytics import YOLO  # heavy import, only when used

        self.model = model if model is not None else YOLO(weights)
        self.conf, self.imgsz = conf, imgsz
        self.device = device or _best_device()
        self.name = f"YOLO-pose ({weights})"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        kps = r.keypoints.xy.cpu().numpy()
        kpc = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(kps.shape[:2])
        return [Detection(boxes[i], kps[i, :4], kpc[i, :4], float(confs[i])) for i in range(len(boxes))]


def _best_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"
