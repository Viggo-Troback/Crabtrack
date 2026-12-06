"""Detector interface shared by all backends (trained YOLO-pose, colour baseline)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

KEYPOINTS = ("front", "rear", "left", "right")
FRONT, REAR, LEFT, RIGHT = range(4)


@dataclass
class Detection:
    box: np.ndarray        # (4,) x1, y1, x2, y2 in pixels, whole crab incl. legs
    keypoints: np.ndarray  # (4, 2) front, rear, left, right (carapace) in pixels
    kp_conf: np.ndarray    # (4,) confidence per keypoint, 0..1
    conf: float            # detection confidence, 0..1
    outline: np.ndarray | None = None        # (N, 2) whole-crab outline in pixels (segmentation models)
    plate_outline: np.ndarray | None = None  # (M, 2) back-plate outline in pixels (segmentation models)

    @property
    def center(self) -> np.ndarray:
        """Carapace centre: mean of the keypoints (steadier than the box centre)."""
        return self.keypoints.mean(axis=0)


class Detector(Protocol):
    name: str

    def detect(self, frame: np.ndarray) -> list[Detection]: ...
