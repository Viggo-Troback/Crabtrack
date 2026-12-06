"""Per-crab trajectories: smoothing, sampling, heading and travel direction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from crabtrack.geometry import bearing_deg, wrap_deg


def circular_mean_deg(a) -> float:
    a = np.radians(np.asarray(a, float))
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return np.nan
    return float(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) % 360)


def fix_heading_flips(heading: np.ndarray, front_conf: np.ndarray, conf_min: float = 0.5) -> np.ndarray:
    """Front/rear can flip on uncertain frames: flip those back towards the running heading."""
    h = heading.astype(float).copy()
    ref = None
    for i in range(len(h)):
        if np.isnan(h[i]):
            continue
        if ref is not None and abs(wrap_deg(h[i] - ref)) > 120 and front_conf[i] < conf_min:
            h[i] = (h[i] + 180) % 360
        ref = h[i] if ref is None else (ref + 0.3 * wrap_deg(h[i] - ref)) % 360
    return h


def sample_track(g: pd.DataFrame, interval_s: float, smooth_s: float, fps_eff: float) -> pd.DataFrame:
    """Resample one crab's observations at a fixed interval.

    g: one crab's observations sorted by time with t, x_mm, y_mm, body_heading_deg, conf.
    """
    t = g["t"].to_numpy(float)
    x = g["x_mm"].to_numpy(float)
    y = g["y_mm"].to_numpy(float)
    win = int(round(smooth_s * fps_eff)) | 1
    if win >= 5 and len(t) > win:
        x = savgol_filter(x, win, 2)
        y = savgol_filter(y, win, 2)

    ts = np.arange(t[0], t[-1] + 1e-9, interval_s)
    if len(ts) == 0:
        ts = t[:1]
    xs, ys = np.interp(ts, t, x), np.interp(ts, t, y)
    heads = []
    nearest = []
    for s in ts:
        m = np.abs(t - s) <= interval_s / 2
        heads.append(circular_mean_deg(g["body_heading_deg"].to_numpy()[m]))
        nearest.append(int(g["frame"].to_numpy()[np.argmin(np.abs(t - s))]))
    heads = np.array(heads)

    dx, dy = np.diff(xs, prepend=np.nan), np.diff(ys, prepend=np.nan)
    step = np.hypot(dx, dy)
    travel = np.where(step > 1e-9, bearing_deg(dx, dy), np.nan)
    out = pd.DataFrame({
        "frame": nearest,
        "time_s": ts,
        "x_m": xs / 1000,
        "y_m": ys / 1000,
        "rel_x_m": (xs - xs[0]) / 1000,
        "rel_y_m": (ys - ys[0]) / 1000,
        "body_heading_deg": heads,
        "travel_dir_deg": travel,
        "heading_change_deg": wrap_deg(np.diff(heads, prepend=np.nan)),
        "speed_m_s": step / 1000 / interval_s,
    })
    return out


def build_tracks_table(obs: pd.DataFrame, interval_s: float, smooth_s: float, fps_eff: float) -> pd.DataFrame:
    parts = []
    for cid, g in obs.sort_values("t").groupby("crab_id"):
        s = sample_track(g, interval_s, smooth_s, fps_eff)
        s.insert(0, "crab_id", cid)
        s["conf"] = np.interp(s["time_s"], g["t"], g["conf"])
        parts.append(s)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)
