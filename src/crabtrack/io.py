"""Image / video frame loading."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".mts"}


def load_frame(path: str | Path, frame_index: int = 0) -> np.ndarray:
    """Load an image, or a single frame from a video, as BGR."""
    path = Path(path)
    if path.suffix.lower() in VIDEO_EXTS:
        cap = cv2.VideoCapture(str(path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise ValueError(f"Could not read frame {frame_index} from {path}")
        return frame
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image {path}")
    return img
