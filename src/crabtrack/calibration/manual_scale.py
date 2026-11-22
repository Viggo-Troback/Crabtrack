"""Manual calibration: scale from a known-length object lying on the ground.

Assumes a top-down camera with negligible distortion; gives scale only.
The world origin is the image centre.
"""

from __future__ import annotations

import numpy as np

from crabtrack.calibration.model import Calibration


def calibrate_manual(image_size, p1, p2, length_mm: float) -> Calibration:
    w, h = image_size
    px = float(np.linalg.norm(np.subtract(p2, p1)))
    if px <= 0 or length_mm <= 0:
        raise ValueError("Need two distinct points and a positive length.")
    s = length_mm / px  # mm per pixel
    H = np.array([[s, 0, -s * w / 2], [0, -s, s * h / 2], [0, 0, 1]])
    return Calibration(
        image_size=(w, h),
        homography=H.tolist(),
        method="manual",
        meta={"reference_px": px, "reference_mm": length_mm, "mm_per_px": s},
    )
