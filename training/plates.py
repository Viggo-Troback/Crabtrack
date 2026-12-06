"""Back-plate post-processing for SAM 3 image-mode results (whole crab + back plate masks).

Per detection
  1. pair each whole-crab mask with the back-plate mask that lies inside it
  2. plate geometry: long axis = left-right; the widest chord across the plate gives the
     left/right keypoints and the "widest line"; front/rear = plate extremes along the
     perpendicular axis through the plate centre
  3. claw evidence: limb mass (crab mask minus plate) in a narrow cone in front of vs behind
     the plate (legs stick out sideways, claws point forward)
  4. SIFT features of the plate (the shell pattern is individual -> a fingerprint)
Across frames
  5. link detections into crabs (tracks): nearby AND confirmed by SIFT (same shell pattern)
  6. SIFT rotation between linked frames carries the front/rear choice along the track, so all
     frames of a crab share one direction, decided by the claw evidence of all its frames

Keypoint order (YOLO-pose): front, rear, left, right. Visibility 2 = visible, 0 = not labelled.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd

from sam3_local import decode_mask, read_frames

KP_NAMES = ["front", "rear", "left", "right"]
KP_COLORS = [(0, 255, 0), (0, 0, 255), (255, 120, 0), (255, 255, 0)]  # BGR: green, red, blue, cyan


@dataclass
class PlateParams:
    pair_min_inside: float = 0.8   # plate must lie this much inside the crab mask to pair
    claw_cone_deg: float = 30.0    # count limb pixels within this angle of the front/rear axis
    min_dir_conf: float = 0.2      # crab-level direction confidence below this -> front/rear v=0
    edge_margin: int = 2           # mask within this many px of the frame edge -> "edge"
    touch_px: int = 3              # crab masks closer than this -> "touching"
    link_dist: float = 1.5         # max move per processed frame, in plate widths
    max_gap: int = 3               # link across at most this many processed frames
    sift_min_inliers: int = 12     # SIFT inliers needed to accept "same crab"
    sift_upsample: float = 2.0     # plates are small; upsampling gives SIFT more features


@dataclass
class Det:
    frame: int
    det: int                         # crab index in the frame result
    plate: int                       # plate index (-1 = none)
    box: np.ndarray
    flags: list[str] = field(default_factory=list)
    center: np.ndarray | None = None     # plate centroid
    u_lr: np.ndarray | None = None       # plate long axis (unit)
    u_fr: np.ndarray | None = None       # plate short axis (unit); sign resolved later
    widest_mid: np.ndarray | None = None
    lr_pts: np.ndarray | None = None     # (2, 2) ends of the widest chord
    fr_pts: np.ndarray | None = None     # (2, 2) plate extremes along +u_fr / -u_fr
    width: float = 0.0                   # widest chord length (px)
    length: float = 0.0                  # front-rear extent (px)
    claw_ev: float = 0.0                 # +: claws on the +u_fr side
    outline: np.ndarray | None = None
    kp_pts: list | None = None           # SIFT keypoints (full-frame coords)
    kp_desc: np.ndarray | None = None
    track: int = -1
    sign: float = 1.0                    # relative sign of u_fr within the track (via SIFT)
    link_inliers: int = 0                # SIFT inliers to the previous detection of the track
    link_scale: float = np.nan           # SIFT scale to the previous detection
    dir_conf: float = 0.0
    fwd: np.ndarray | None = None
    keypoints: np.ndarray | None = None
    vis: np.ndarray | None = None


# ----------------------------------------------------------------------------- per detection
def _plate_geometry(d: Det, pm: np.ndarray) -> None:
    ys, xs = np.nonzero(pm)
    P = np.stack([xs, ys], 1).astype(float)
    c = P.mean(0)
    evals, evecs = np.linalg.eigh(np.cov((P - c).T))
    u_lr = evecs[:, 1]                       # long axis
    u_fr = np.array([-u_lr[1], u_lr[0]])     # short axis
    a = (P - c) @ u_lr
    b = (P - c) @ u_fr
    rows = np.round(b).astype(int)
    widths = {}
    for r in np.unique(rows):
        sel = rows == r
        widths[r] = (a[sel].min(), a[sel].max())
    wmax = max(hi - lo for lo, hi in widths.values())
    near = [r for r, (lo, hi) in widths.items() if hi - lo >= 0.98 * wmax]
    r_star = int(round(np.median(near)))
    lo, hi = widths[r_star]
    left_end, right_end = c + lo * u_lr + r_star * u_fr, c + hi * u_lr + r_star * u_fr
    band = np.abs(a) <= 1.5
    if band.sum() < 2:
        band = np.abs(a) <= 3
    d.center, d.u_lr, d.u_fr = c, u_lr, u_fr
    d.widest_mid = (left_end + right_end) / 2
    d.lr_pts = np.array([left_end, right_end])
    d.fr_pts = np.array([c + b[band].max() * u_fr, c + b[band].min() * u_fr])
    d.width = float(hi - lo)
    d.length = float(b[band].max() - b[band].min())
    cnts, _ = cv2.findContours(pm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    d.outline = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float)


def _claw_evidence(d: Det, cm: np.ndarray, pm: np.ndarray, cone_deg: float) -> float:
    """Limb mass (crab mask minus plate) in a narrow cone along +u_fr vs along -u_fr.
    Walking legs stick out sideways, the claws point forward, so a narrow cone around the
    front/rear axis mostly sees claws. +1 = all of it on the +u_fr side."""
    plate = cv2.dilate(pm.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    ys, xs = np.nonzero(cm & ~plate)
    if len(xs) == 0:
        return 0.0
    rel = np.stack([xs, ys], 1) - d.center
    along, lat = rel @ d.u_fr, rel @ d.u_lr
    in_cone = np.degrees(np.arctan2(np.abs(lat), np.abs(along))) < cone_deg
    front = (in_cone & (along > 0)).sum()
    rear = (in_cone & (along < 0)).sum()
    return float((front - rear) / max(front + rear, 1))


_SIFT = None


def _sift():
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create(contrastThreshold=0.02)
    return _SIFT


def _plate_sift(d: Det, gray: np.ndarray, pm: np.ndarray, up: float) -> None:
    m = cv2.dilate(pm.astype(np.uint8), np.ones((7, 7), np.uint8))
    x, y, w, h = cv2.boundingRect(m)
    g = cv2.resize(gray[y:y + h, x:x + w], None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    mm = cv2.resize(m[y:y + h, x:x + w], None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST)
    k, desc = _sift().detectAndCompute(g, mm)
    d.kp_pts = np.array([[p.pt[0] / up + x, p.pt[1] / up + y] for p in k]) if k else np.zeros((0, 2))
    d.kp_desc = desc


def _sift_match(a: Det, b: Det):
    """Same-crab test. Returns (inliers, rotation rad a->b, scale) or (0, None, None)."""
    if a.kp_desc is None or b.kp_desc is None or len(a.kp_desc) < 3 or len(b.kp_desc) < 3:
        return 0, None, None
    bf = cv2.BFMatcher()
    good = [m for m, n in (p for p in bf.knnMatch(a.kp_desc, b.kp_desc, k=2) if len(p) == 2)
            if m.distance < 0.8 * n.distance]
    if len(good) < 3:
        return 0, None, None
    src = np.float32([a.kp_pts[m.queryIdx] for m in good])
    dst = np.float32([b.kp_pts[m.trainIdx] for m in good])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)
    if M is None:
        return 0, None, None
    return int(inl.sum()), float(np.arctan2(M[1, 0], M[0, 0])), float(np.hypot(M[0, 0], M[1, 0]))


def analyse_frames(result: dict, p: PlateParams | None = None, progress: bool = True) -> list[Det]:
    """Pair crabs with plates, measure plates, claw evidence and SIFT for every frame."""
    from tqdm.auto import tqdm

    p = p or PlateParams()
    H, W = result["height"], result["width"]
    wanted = sorted(result["frames"])
    imgs = read_frames(result["video"], wanted)
    dets: list[Det] = []
    kt = np.ones((2 * p.touch_px + 1,) * 2, np.uint8)
    for f in tqdm(wanted, desc="plates", unit="fr", disable=not progress):
        fr = result["frames"][f]
        gray = cv2.cvtColor(imgs[f], cv2.COLOR_BGR2GRAY)
        crabs = [decode_mask(e, H, W) for e in fr["masks"]]
        plates = [decode_mask(e, H, W) for e in fr.get("plates", {}).get("masks", [])]
        count = np.zeros((H, W), np.uint8)
        for m in crabs:
            count += m
        # pairing: each plate to the crab containing most of it (one plate per crab)
        pair = {}
        for j, pm in enumerate(plates):
            area = pm.sum()
            if area == 0:
                continue
            ins = [(cm & pm).sum() / area for cm in crabs]
            if ins and max(ins) >= p.pair_min_inside:
                i = int(np.argmax(ins))
                if i not in pair or area > plates[pair[i]].sum():
                    pair[i] = j
        for i, cm in enumerate(crabs):
            d = Det(frame=f, det=i, plate=pair.get(i, -1), box=fr["boxes"][i])
            ys, xs = np.nonzero(cm)
            e = p.edge_margin
            if len(xs) and (xs.min() <= e or ys.min() <= e or xs.max() >= W - 1 - e or ys.max() >= H - 1 - e):
                d.flags.append("edge")
            grown = cv2.dilate(cm.astype(np.uint8), kt).astype(bool)
            if ((count - cm.astype(np.uint8))[grown] > 0).any():
                d.flags.append("touching")
            if d.plate < 0:
                d.flags.append("no_plate")
                dets.append(d)
                continue
            pm = plates[d.plate]
            _plate_geometry(d, pm)
            d.claw_ev = _claw_evidence(d, cm, pm, p.claw_cone_deg)
            _plate_sift(d, gray, pm, p.sift_upsample)
            dets.append(d)
    return dets


# ----------------------------------------------------------------------------- across frames
def link_and_orient(dets: list[Det], stride: int, p: PlateParams | None = None) -> list[Det]:
    """Link plates into crabs (distance + SIFT identity), then decide one direction per crab."""
    from scipy.optimize import linear_sum_assignment

    p = p or PlateParams()
    by_frame: dict[int, list[Det]] = {}
    for d in dets:
        if d.plate >= 0:
            by_frame.setdefault(d.frame, []).append(d)
    tracks: dict[int, list[Det]] = {}
    next_id = 0
    for f in sorted(by_frame):
        cur = by_frame[f]
        # active tracks: last detection within max_gap processed frames
        active = [(tid, tr[-1]) for tid, tr in tracks.items()
                  if 0 < (f - tr[-1].frame) / max(stride, 1) <= p.max_gap]
        if active:
            cost = np.full((len(active), len(cur)), 1e9)
            info = {}
            for i, (tid, last) in enumerate(active):
                gap = (f - last.frame) / max(stride, 1)
                for j, d in enumerate(cur):
                    if np.linalg.norm(d.center - last.center) > p.link_dist * gap * max(d.width, last.width):
                        continue
                    n, rot, sc = _sift_match(last, d)
                    if n >= p.sift_min_inliers:
                        cost[i, j] = -n
                        info[(i, j)] = (n, rot, sc)
            ri, ci = linear_sum_assignment(cost)
            for i, j in zip(ri, ci):
                if (i, j) not in info:
                    continue
                tid, last = active[i]
                d = cur[j]
                n, rot, sc = info[(i, j)]
                # carry the front/rear sign: rotate last's (signed) axis by the SIFT rotation
                c_, s_ = np.cos(rot), np.sin(rot)
                carried = np.array([[c_, -s_], [s_, c_]]) @ (last.sign * last.u_fr)
                d.sign = 1.0 if np.dot(carried, d.u_fr) >= 0 else -1.0
                d.track, d.link_inliers, d.link_scale = tid, n, sc
                tracks[tid].append(d)
        for d in cur:
            if d.track < 0:
                d.track, d.sign = next_id, 1.0
                tracks[next_id] = [d]
                next_id += 1

    # one direction per crab: mean claw evidence over its frames (aligned by the carried sign)
    for tr in tracks.values():
        ev = float(np.mean([d.sign * d.claw_ev for d in tr]))
        s = 1.0 if ev >= 0 else -1.0
        for d in tr:
            d.dir_conf = abs(ev)
            d.fwd = s * d.sign * d.u_fr
    _place_keypoints(dets, p)
    return dets


def _place_keypoints(dets: list[Det], p: PlateParams) -> None:
    for d in dets:
        if d.plate < 0:
            d.keypoints, d.vis = None, np.zeros(4, int)
            continue
        same = np.dot(d.fwd, d.u_fr) > 0
        front, rear = (d.fr_pts[0], d.fr_pts[1]) if same else (d.fr_pts[1], d.fr_pts[0])
        left_dir = np.array([d.fwd[1], -d.fwd[0]])   # crab's left seen from above (image y down)
        a, b = d.lr_pts
        left, right = (a, b) if np.dot(a - d.widest_mid, left_dir) > 0 else (b, a)
        d.keypoints = np.array([front, rear, left, right])
        v = np.full(4, 2)
        if d.dir_conf < p.min_dir_conf:
            v[:2] = 0
            if "dir?" not in d.flags:
                d.flags.append("dir?")
        if "edge" in d.flags:
            v[:] = 0
        d.vis = v


def process(result: dict, p: PlateParams | None = None, progress: bool = True) -> list[Det]:
    p = p or PlateParams()
    dets = analyse_frames(result, p, progress)
    return link_and_orient(dets, result["stride"], p)


# ----------------------------------------------------------------------------- reporting / drawing
def crab_table(dets: list[Det]) -> pd.DataFrame:
    """Per crab (track): plate size and its consistency across frames, direction, SIFT links."""
    rows = [dict(track=d.track, frame=d.frame, width_px=d.width, length_px=d.length,
                 dir_conf=d.dir_conf, inliers=d.link_inliers, sift_scale=d.link_scale,
                 flags=",".join(d.flags)) for d in dets if d.plate >= 0]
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
        "dir_conf": g.dir_conf.first().round(2),
        "sift_inliers_med": g.inliers.apply(lambda s: s[s > 0].median()).round(0),
        "sift_scale_med": g.sift_scale.median().round(3),
        "flags": g.flags.apply(lambda s: ",".join(sorted({f for x in s for f in x.split(",") if f}))),
    })
    return out.sort_values("frames", ascending=False)


def summary(dets: list[Det]) -> str:
    n = len(dets)
    with_plate = [d for d in dets if d.plate >= 0]
    labelled = [d for d in with_plate if d.vis is not None and d.vis[0] > 0]
    tracks = {d.track for d in with_plate}
    return (f"{n} crab detections, {len(with_plate)} with a back plate, "
            f"{len(labelled)} with front/rear labelled; {len(tracks)} crabs (tracks)")


def by_frame(dets: list[Det]) -> dict[int, list[Det]]:
    out: dict[int, list[Det]] = {}
    for d in dets:
        out.setdefault(d.frame, []).append(d)
    return out


def draw(img: np.ndarray, dets: list[Det], radius: int = 5, show_track: bool = True) -> None:
    for d in dets:
        if d.plate < 0:
            continue
        cv2.polylines(img, [d.outline.astype(np.int32).reshape(-1, 1, 2)], True,
                      (255, 255, 255), 1, cv2.LINE_AA)
        a, b = d.lr_pts.astype(int)
        cv2.line(img, tuple(a), tuple(b), (200, 200, 200), 1, cv2.LINE_AA)   # widest line
        for (x, y), v, col in zip(d.keypoints, d.vis, KP_COLORS):
            pt = (int(round(x)), int(round(y)))
            cv2.circle(img, pt, radius, col, -1 if v > 0 else 1, cv2.LINE_AA)
            if v > 0:
                cv2.circle(img, pt, radius, (0, 0, 0), 1, cv2.LINE_AA)
        if d.vis[0] > 0:
            cv2.arrowedLine(img, tuple(d.center.astype(int)), tuple(d.keypoints[0].astype(int)),
                            (0, 255, 0), 2, cv2.LINE_AA, tipLength=0.3)
        if show_track:
            label = f"T{d.track}" + ("?" if "dir?" in d.flags else "") + ("*" if "edge" in d.flags else "")
            cv2.putText(img, label, (int(d.center[0]) + 8, int(d.center[1]) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
