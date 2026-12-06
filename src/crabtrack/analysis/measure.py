"""Once-per-crab shell measurement in the least distorted usable frame."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _overlaps(boxes: np.ndarray, min_frac: float = 0.05) -> np.ndarray:
    """True where a box overlaps another box in the same frame by > min_frac of its area."""
    n = len(boxes)
    if n < 2:
        return np.zeros(n, bool)
    x1 = np.maximum(boxes[:, None, 0], boxes[None, :, 0])
    y1 = np.maximum(boxes[:, None, 1], boxes[None, :, 1])
    x2 = np.minimum(boxes[:, None, 2], boxes[None, :, 2])
    y2 = np.minimum(boxes[:, None, 3], boxes[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    np.fill_diagonal(inter, 0)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return (inter.max(1) / np.maximum(area, 1)) > min_frac


def mark_candidates(obs: pd.DataFrame, image_size, kp_conf_min: float, edge_px: float = 5) -> pd.Series:
    """A frame is a measurement candidate if the shell keypoints are confident, the crab
    is fully inside the image and it does not overlap another crab."""
    w, h = image_size
    ok_kp = obs[["kp_left_c", "kp_right_c"]].min(axis=1) >= kp_conf_min
    ok_edge = (obs["box_x1"] > edge_px) & (obs["box_y1"] > edge_px) & \
              (obs["box_x2"] < w - edge_px) & (obs["box_y2"] < h - edge_px)
    overlap = np.zeros(len(obs), bool)
    boxes = obs[["box_x1", "box_y1", "box_x2", "box_y2"]].to_numpy(float)
    pos = np.arange(len(obs))
    for _, idx in obs.groupby("frame").indices.items():
        overlap[pos[idx]] = _overlaps(boxes[idx])
    return ok_kp & ok_edge & ~overlap


def measure_crabs(obs: pd.DataFrame, principal_point, k_best: int, flag_pct: float) -> pd.DataFrame:
    """Pick, per crab, the candidate frame closest to the optical centre and report sizes.

    obs must have: crab_id, frame, cx, cy, width_mm, length_mm, candidate.
    """
    cx0, cy0 = principal_point
    rows = []
    for cid, g in obs.groupby("crab_id"):
        c = g[g["candidate"]]
        flags = []
        if c.empty:
            flags.append("no_clean_frame")
            c = g
        d = np.hypot(c["cx"] - cx0, c["cy"] - cy0)
        order = np.argsort(d.to_numpy())
        best = c.iloc[order[0]]
        top = c.iloc[order[:k_best]]
        med_w = float(np.median(top["width_mm"]))
        if len(top) < min(3, k_best):
            flags.append("few_frames")
        if med_w > 0 and abs(best["width_mm"] - med_w) / med_w * 100 > flag_pct:
            flags.append("size_unstable")
        rows.append({
            "crab_id": cid,
            "measure_frame": int(best["frame"]),
            "measure_px_from_centre": float(d.iloc[order[0]]),
            "carapace_width_mm": float(best["width_mm"]),
            "carapace_length_mm": float(best["length_mm"]),
            "median_carapace_width_mm": med_w,
            "n_candidate_frames": int(g["candidate"].sum()),
            "flags": ";".join(flags),
        })
    return pd.DataFrame(rows)
