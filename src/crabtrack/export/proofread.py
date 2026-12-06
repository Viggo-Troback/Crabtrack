"""One image per crab showing exactly what was measured, for outlier checking."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from crabtrack.export.overlay import unpack_outline
from crabtrack.io import FrameReader

KP_COLORS = {"front": (0, 255, 255), "rear": (255, 0, 255), "left": (255, 255, 0), "right": (0, 165, 255)}


def render_proofread(frame: np.ndarray, obs_row, crab_row, out_size: int = 420) -> np.ndarray:
    x1, y1, x2, y2 = obs_row.box_x1, obs_row.box_y1, obs_row.box_x2, obs_row.box_y2
    pad = 0.25 * max(x2 - x1, y2 - y1)
    h, w = frame.shape[:2]
    X1, Y1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
    X2, Y2 = int(min(w, x2 + pad)), int(min(h, y2 + pad))
    crop = frame[Y1:Y2, X1:X2]
    s = out_size / max(crop.shape[:2])
    img = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)

    # segmentation models: crab outline (orange) and the back plate the keypoints come from (white)
    for key, col, t in (("outline", (0, 165, 255), 1), ("plate_outline", (255, 255, 255), 2)):
        for p in unpack_outline(getattr(obs_row, key, None)) or []:
            q = np.round((p.reshape(-1, 2) - [X1, Y1]) * s).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [q], True, col, t, cv2.LINE_AA)

    def P(name):
        return (int((getattr(obs_row, f"kp_{name}_x") - X1) * s), int((getattr(obs_row, f"kp_{name}_y") - Y1) * s))

    cv2.line(img, P("left"), P("right"), (255, 255, 0), 2, cv2.LINE_AA)
    cv2.line(img, P("rear"), P("front"), (0, 255, 255), 2, cv2.LINE_AA)
    for k, col in KP_COLORS.items():
        cv2.circle(img, P(k), 5, col, -1, cv2.LINE_AA)
        cv2.circle(img, P(k), 5, (0, 0, 0), 1, cv2.LINE_AA)

    lines = [
        f"Crab #{int(crab_row.crab_id)}   frame {int(crab_row.measure_frame)}",
        f"Carapace width  {crab_row.carapace_width_mm:6.1f} mm  (median {crab_row.median_carapace_width_mm:.1f})",
        f"Carapace length {crab_row.carapace_length_mm:6.1f} mm",
        f"{int(crab_row.measure_px_from_centre)} px from optical centre",
    ]
    if crab_row.flags:
        lines.append(f"FLAGS: {crab_row.flags}")
    panel = np.full((22 * len(lines) + 14, img.shape[1], 3), 30, np.uint8)
    for i, t in enumerate(lines):
        col = (80, 80, 255) if t.startswith("FLAGS") else (235, 235, 235)
        cv2.putText(panel, t, (10, 26 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    return np.vstack([img, panel])


def write_proofread_images(video: str, obs: pd.DataFrame, crabs: pd.DataFrame, out_dir: Path,
                           progress=None, cancel=None) -> dict[int, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = crabs.sort_values("measure_frame")
    # Many images: one sequential pass through the video (no seeking; time bounded by decoding
    # the video once). A few images (e.g. after joining tracks in review): jump to each frame.
    reader = FrameReader(video, max_forward=None if len(todo) > 30 else 120)
    obs_idx = obs.set_index(["crab_id", "frame"])
    paths: dict[int, str] = {}
    for i, c in enumerate(todo.itertuples()):
        if cancel is not None and cancel.is_set():
            break
        frame = reader.read(int(c.measure_frame))
        if frame is not None:
            row = obs_idx.loc[(c.crab_id, c.measure_frame)]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            img = render_proofread(frame, _Rec(row), c)
            name = f"crab_{int(c.crab_id):04d}.jpg"
            cv2.imwrite(str(out_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            paths[int(c.crab_id)] = f"proofread/{name}"
        if progress:
            progress(i + 1, len(todo))
    reader.release()
    return paths


class _Rec:
    """Attribute access for a pandas Series row."""

    def __init__(self, s: pd.Series):
        self.__dict__.update(s.to_dict())
