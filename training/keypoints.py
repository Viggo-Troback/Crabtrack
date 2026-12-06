"""Shell (back plate) keypoints from SAM 3 whole-crab masks.

Per mask:
  1. clean: keep the largest blob, fill holes
  2. shell: legs are thin, the shell is the thickest part -> morphological opening with a
     disc of `open_frac` x (max inscribed radius) removes legs, keeps the shell
  3. ellipse fit to the shell: long axis = left/right, short axis = front/rear
  4. front side = side of the short axis with more "thick" appendage mass (claws)
Across frames:
  5. link crabs by nearest neighbour into tracks
  6. front/rear made consistent along each track (crabs can't flip 180 deg between samples),
     then decided by a confidence-weighted vote over the whole track
  7. size lock: the shell is rigid, so each track gets its median shell axes

Keypoint order (YOLO-pose): front, rear, left, right. Visibility 2 = visible, 0 = not labelled.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd

from sam3_local import decode_mask

KP_NAMES = ["front", "rear", "left", "right"]
KP_COLORS = [(0, 255, 0), (0, 0, 255), (255, 120, 0), (255, 255, 0)]  # BGR: green, red, blue, cyan


@dataclass
class KPParams:
    open_frac: float = 0.70        # opening radius / max inscribed radius (higher = more legs removed)
    open_frac_max: float = 0.90    # adaptive: open harder up to this while the shell is too elongated
    min_shell_px: int = 150        # shells smaller than this are dropped
    max_aspect: float = 1.7        # long/short axis limit for a plausible shell
    edge_margin: int = 2           # mask within this many px of the frame edge -> flagged "edge"
    touch_px: int = 3              # masks closer than this -> flagged "touching"
    link_dist: float = 1.0         # max link distance, in shell widths per processed frame
    max_gap: int = 2               # don't link across more than this many processed frames
    min_front_conf: float = 0.2    # track-level front/rear confidence below this -> front/rear v=0
    lock_size: bool = True         # use per-track median shell axes


@dataclass
class Crab:
    frame: int
    det: int                       # index in the SAM 3 frame result
    center: np.ndarray             # shell centre (x, y)
    major: float                   # half-axes in px (left-right, front-rear)
    minor: float
    u_long: np.ndarray             # unit vectors
    fwd: np.ndarray                # unit vector towards the front (after resolving)
    front_score: float             # signed claw-mass evidence along fwd, -1..1
    shell_area: float
    box: np.ndarray
    flags: list[str] = field(default_factory=list)
    track: int = -1
    raw_major: float = 0.0         # per-frame fit, before size lock
    raw_minor: float = 0.0
    keypoints: np.ndarray | None = None   # (4, 2)
    vis: np.ndarray | None = None         # (4,)


# ----------------------------------------------------------------------------- per mask
def _largest_filled(m: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(m, bool)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    blob = (lab == k).astype(np.uint8)
    cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(blob)
    cv2.drawContours(filled, cnts, -1, 1, thickness=cv2.FILLED)
    return filled.astype(bool)


def analyse_mask(full_mask: np.ndarray, p: KPParams) -> dict | None:
    """Shell ellipse + front evidence for one whole-crab mask (full frame bool array)."""
    ys, xs = np.nonzero(full_mask)
    if len(xs) < 20:
        return None
    pad = 4
    x0, y0 = max(xs.min() - pad, 0), max(ys.min() - pad, 0)
    x1, y1 = min(xs.max() + pad + 1, full_mask.shape[1]), min(ys.max() + pad + 1, full_mask.shape[0])
    m = _largest_filled(full_mask[y0:y1, x0:x1])
    mu8 = m.astype(np.uint8)

    dist = cv2.distanceTransform(mu8, cv2.DIST_L2, 5)
    dmax = float(dist.max())
    if dmax < 2:
        return None
    py, px = np.unravel_index(int(np.argmax(dist)), dist.shape)

    # Remove legs by opening; if the result is still too elongated (sideways leg bases
    # survived), open harder until the shell has a plausible aspect ratio.
    fit = None
    for frac in np.arange(p.open_frac, p.open_frac_max + 1e-6, 0.05):
        r = max(1, int(round(frac * dmax)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        opened = cv2.morphologyEx(mu8, cv2.MORPH_OPEN, k)
        n, lab = cv2.connectedComponents(opened)
        if lab[py, px] == 0:
            continue
        shell = (lab == lab[py, px]).astype(np.uint8)
        cnts, _ = cv2.findContours(shell, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        if len(c) < 5 or shell.sum() < p.min_shell_px:
            break
        (cx, cy), (d1, d2), ang = cv2.fitEllipse(c)
        if min(d1, d2) > 0:
            fit = (shell, (cx, cy), (d1, d2), ang, float(frac))
            if max(d1, d2) / min(d1, d2) <= p.max_aspect:
                break
    if fit is None:
        return None
    shell, (cx, cy), (d1, d2), ang, used_frac = fit
    if max(d1, d2) / min(d1, d2) > p.max_aspect:
        return None
    area = float(shell.sum())
    a = np.radians(ang)
    u1 = np.array([np.cos(a), np.sin(a)])
    u2 = np.array([-np.sin(a), np.cos(a)])
    u_long, u_short = (u1, u2) if d1 >= d2 else (u2, u1)
    major, minor = max(d1, d2) / 2, min(d1, d2) / 2

    # front evidence: appendage pixels outside the shell, weighted by thickness (claws are thick)
    app = m & ~cv2.dilate(shell, np.ones((3, 3), np.uint8)).astype(bool)
    ay, ax = np.nonzero(app)
    rel = np.stack([ax - cx, ay - cy], 1).astype(float)
    proj = rel @ u_short
    w = dist[ay, ax]
    pos = w[proj > 0.5 * minor].sum()
    neg = w[proj < -0.5 * minor].sum()
    score = float((pos - neg) / max(pos + neg, 1e-6))  # >0 -> front along +u_short

    off = np.array([x0, y0], float)
    return dict(center=np.array([cx, cy]) + off, major=major, minor=minor,
                u_long=u_long, u_short=u_short, score=score, shell_area=area, open_frac=used_frac,
                shell=shell.astype(bool), offset=off.astype(int))


# ----------------------------------------------------------------------------- per video
def compute_keypoints(result: dict, p: KPParams | None = None, progress: bool = True) -> list[Crab]:
    from tqdm.auto import tqdm

    p = p or KPParams()
    H, W = result["height"], result["width"]
    crabs: list[Crab] = []
    for f in tqdm(sorted(result["frames"]), desc="keypoints", unit="fr", disable=not progress):
        fr = result["frames"][f]
        masks = [decode_mask(e, H, W) for e in fr["masks"]]
        # touching / overlapping check against the other masks of this frame
        kt = np.ones((2 * p.touch_px + 1,) * 2, np.uint8)
        union_count = np.zeros((H, W), np.uint8)
        for m in masks:
            union_count += m
        for i, m in enumerate(masks):
            a = analyse_mask(m, p)
            if a is None:
                continue
            flags = []
            ys, xs = np.nonzero(m)
            e = p.edge_margin
            if xs.min() <= e or ys.min() <= e or xs.max() >= W - 1 - e or ys.max() >= H - 1 - e:
                flags.append("edge")
            grown = cv2.dilate(m.astype(np.uint8), kt).astype(bool)
            if ((union_count - m.astype(np.uint8))[grown] > 0).any():
                flags.append("touching")
            sign = 1.0 if a["score"] >= 0 else -1.0
            crabs.append(Crab(frame=f, det=i, center=a["center"], major=a["major"], minor=a["minor"],
                              u_long=a["u_long"], fwd=sign * a["u_short"],
                              front_score=abs(a["score"]), shell_area=a["shell_area"],
                              box=fr["boxes"][i], flags=flags,
                              raw_major=a["major"], raw_minor=a["minor"]))
    _link(crabs, result["stride"], p)
    _resolve_front(crabs, p)
    _place_keypoints(crabs, p)
    return crabs


def _link(crabs: list[Crab], stride: int, p: KPParams) -> None:
    """Greedy nearest-neighbour linking between successive frames with detections."""
    from scipy.optimize import linear_sum_assignment

    by_frame: dict[int, list[Crab]] = {}
    for c in crabs:
        by_frame.setdefault(c.frame, []).append(c)
    next_id, prev, prev_f = 0, [], None
    for f in sorted(by_frame):
        cur = by_frame[f]
        gap = max(1, (f - prev_f) // max(stride, 1)) if prev_f is not None else 0
        if prev and gap <= p.max_gap:
            D = np.array([[np.linalg.norm(a.center - b.center) for b in cur] for a in prev])
            limit = np.array([[p.link_dist * gap * 2 * max(a.major, b.major) for b in cur] for a in prev])
            ri, ci = linear_sum_assignment(np.where(D <= limit, D, 1e9))
            for r_, c_ in zip(ri, ci):
                if D[r_, c_] <= limit[r_, c_]:
                    cur[c_].track = prev[r_].track
        for c in cur:
            if c.track < 0:
                c.track, next_id = next_id, next_id + 1
        prev, prev_f = cur, f


def _resolve_front(crabs: list[Crab], p: KPParams) -> None:
    """Chain orientation along each track, then flip the whole track by weighted vote."""
    tracks: dict[int, list[Crab]] = {}
    for c in crabs:
        tracks.setdefault(c.track, []).append(c)
    for tr in tracks.values():
        tr.sort(key=lambda c: c.frame)
        # chain: keep fwd within 90 deg of the previous one; record per-frame votes
        votes, weights = [], []
        ref = tr[0].fwd
        for c in tr:
            raw = c.fwd  # direction the per-frame evidence prefers
            if np.dot(raw, ref) < 0:
                c.fwd = -raw
                votes.append(-1.0)
            else:
                votes.append(1.0)
            weights.append(c.front_score)
            ref = c.fwd
        w = np.asarray(weights)
        v = float(np.dot(votes, w) / max(w.sum(), 1e-6))  # +1: chain agrees with evidence
        if v < 0:
            for c in tr:
                c.fwd = -c.fwd
        conf = abs(v)
        for c in tr:
            c.front_score = conf
        if p.lock_size:
            maj, mnr = np.median([c.major for c in tr]), np.median([c.minor for c in tr])
            for c in tr:
                c.major, c.minor = float(maj), float(mnr)


def _place_keypoints(crabs: list[Crab], p: KPParams) -> None:
    for c in crabs:
        fwd = c.fwd
        left_dir = np.array([fwd[1], -fwd[0]])  # crab's left, image y down
        c.keypoints = np.array([c.center + c.minor * fwd, c.center - c.minor * fwd,
                                c.center + c.major * left_dir, c.center - c.major * left_dir])
        v = np.full(4, 2)
        if c.front_score < p.min_front_conf:
            v[:2] = 0
        if "edge" in c.flags:
            v[:] = 0
        c.vis = v


# ----------------------------------------------------------------------------- reporting / drawing
def track_table(crabs: list[Crab]) -> pd.DataFrame:
    """Per-track shell size consistency from the raw per-frame fits (cv = std/mean; lower = steadier)."""
    rows = [dict(track=c.track, frame=c.frame, width_px=2 * c.raw_major, length_px=2 * c.raw_minor,
                 shell_area=c.shell_area, front_conf=c.front_score, flags=",".join(c.flags))
            for c in crabs]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    g = df.groupby("track")
    out = pd.DataFrame({
        "frames": g.size(),
        "width_px": g.width_px.median().round(1),
        "length_px": g.length_px.median().round(1),
        "width_cv_%": (100 * g.width_px.std() / g.width_px.mean()).round(1),
        "length_cv_%": (100 * g.length_px.std() / g.length_px.mean()).round(1),
        "front_conf": g.front_conf.first().round(2),
        "flagged_frames": g.flags.apply(lambda s: int((s != "").sum())),
    })
    return out.sort_values("frames", ascending=False)


def by_frame(crabs: list[Crab]) -> dict[int, list[Crab]]:
    d: dict[int, list[Crab]] = {}
    for c in crabs:
        d.setdefault(c.frame, []).append(c)
    return d


def draw_keypoints(img: np.ndarray, crabs: list[Crab], show_ellipse: bool = True,
                   show_track: bool = True, radius: int = 5) -> None:
    for c in crabs:
        if show_ellipse:
            ang = np.degrees(np.arctan2(c.fwd[1], c.fwd[0]))
            cv2.ellipse(img, (int(c.center[0]), int(c.center[1])),
                        (int(c.minor), int(c.major)), ang, 0, 360, (255, 255, 255), 1, cv2.LINE_AA)
        for (x, y), v, col in zip(c.keypoints, c.vis, KP_COLORS):
            if v > 0:
                cv2.circle(img, (int(x), int(y)), radius, col, -1, cv2.LINE_AA)
                cv2.circle(img, (int(x), int(y)), radius, (0, 0, 0), 1, cv2.LINE_AA)
            else:
                cv2.circle(img, (int(x), int(y)), radius, col, 1, cv2.LINE_AA)
        if c.vis[0] > 0:
            cv2.arrowedLine(img, tuple(c.center.astype(int)), tuple(c.keypoints[0].astype(int)),
                            (0, 255, 0), 1, cv2.LINE_AA, tipLength=0.3)
        if show_track:
            label = f"T{c.track}" + ("*" if c.flags else "")
            cv2.putText(img, label, (int(c.center[0]) + 6, int(c.center[1]) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
