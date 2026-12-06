"""Fit one reference shell (back plate) to every crab.

Template sources:
  * make_template_from_files: a hand-cut shell (RGBA png, alpha = shell) plus a png with three
    white orientation dots (two close together at the front, one at the tail). Preferred.
  * make_template: automatic cut-out from a chosen SAM 3 mask (leg removal by opening).

Fitting (fit_all): for every crab, find position, rotation and scale that best align the
template with the image: weighted normalised cross-correlation on Lab L + a (lighting
invariant; the orientation dots get extra weight) while keeping the template inside the crab's
SAM 3 mask. Both front/rear orientations are tried. Coarse fit at half resolution, then a short
full-resolution refinement. Then each crab (track) gets its median scale (rigid shell) and is
refitted with only position and rotation free.

Size = fitted scale x the template's whole-shell width/length.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

from sam3_local import decode_mask
import keypoints as kp


# ----------------------------------------------------------------------------- helpers
def read_frames(video: str, wanted) -> dict[int, np.ndarray]:
    """Frame-accurate sequential read of the wanted frame indices."""
    wanted = sorted(set(int(w) for w in wanted))
    out, cap, pos = {}, cv2.VideoCapture(video), 0
    for idx in wanted:
        while pos < idx:
            cap.grab()
            pos += 1
        ok, f = cap.read()
        pos += 1
        if not ok:
            break
        out[idx] = f
    cap.release()
    return out


def features(bgr: np.ndarray) -> np.ndarray:
    """Lab L and a channels as float32 (a separates the red rim/legs from the dark shell)."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    return np.ascontiguousarray(lab[..., :2])


def _rot(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def _angle_from_up(fwd: np.ndarray) -> float:
    """Rotation that maps template 'up' (0, -1) onto fwd (image coords)."""
    return float(np.arctan2(fwd[1], fwd[0]) - np.arctan2(-1.0, 0.0))


# ----------------------------------------------------------------------------- template
@dataclass
class ShellTemplate:
    feat: np.ndarray        # (S, S, 2) features, front up, centre at (c, c)
    shell: np.ndarray       # (S, S) bool whole-shell mask
    window: np.ndarray      # (S, S) bool: shell grown a bit = area compared by NCC
    weight: np.ndarray      # (S, S) float NCC weight (dots weighted up)
    contour: np.ndarray     # (N, 2) shell outline, relative to centre
    keypoints: np.ndarray   # (4, 2) front, rear, left, right relative to centre
    marks: np.ndarray | None  # (3, 2) orientation dots (front L/R pair, tail) rel. to centre
    c: float                # canvas centre
    image: np.ndarray       # (S, S, 3) BGR, for display
    width_px: float         # whole-shell width / length in source pixels
    length_px: float


def _build(img: np.ndarray, shell: np.ndarray, fwd: np.ndarray, marks: np.ndarray | None = None,
           grow: float = 0.08, mark_radius: float = 0.07, mark_weight: float = 4.0) -> ShellTemplate:
    """Rotate (front up) and package a shell cut-out. img/shell/marks in the same pixel frame."""
    ys, xs = np.nonzero(shell)
    centre = np.array([xs.mean(), ys.mean()])
    extent = np.sqrt(((np.stack([xs, ys], 1) - centre) ** 2).sum(1)).max()
    S = int(2 * np.ceil(1.25 * extent)) + 1
    c = (S - 1) / 2
    R = _rot(-_angle_from_up(fwd))                    # image -> template (front up)
    M = np.hstack([R, (np.array([c, c]) - R @ centre)[:, None]])
    t_img = cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    t_shell = cv2.warpAffine(shell.astype(np.uint8), M, (S, S), flags=cv2.INTER_NEAREST).astype(bool)

    def ray(d):  # last shell pixel along direction d from the centre
        last = np.zeros(2)
        for t in np.arange(0, S, 0.5):
            q = np.array([c, c]) + t * d
            xi, yi = int(round(q[0])), int(round(q[1]))
            if not (0 <= xi < S and 0 <= yi < S) or not t_shell[yi, xi]:
                break
            last = t * d
        return last
    # crab's left with front up is image left (seen from above)
    kps = np.array([ray(np.array([0, -1.0])), ray(np.array([0, 1.0])),
                    ray(np.array([-1.0, 0])), ray(np.array([1.0, 0]))])

    g = max(1, int(round(grow * S)))
    window = cv2.dilate(t_shell.astype(np.uint8),
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1,) * 2)).astype(bool)
    weight = window.astype(np.float32)
    t_marks = None
    if marks is not None:
        t_marks = marks @ R.T + (np.array([c, c]) - R @ centre) - c
        rr = max(2, int(round(mark_radius * 2 * extent)))
        for m in t_marks + c:
            cv2.circle(weight, (int(round(m[0])), int(round(m[1]))), rr, float(mark_weight), -1)
        weight *= window
    cnts, _ = cv2.findContours(t_shell.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float) - c
    return ShellTemplate(feat=features(t_img), shell=t_shell, window=window, weight=weight,
                         contour=contour, keypoints=kps, marks=t_marks, c=c, image=t_img,
                         width_px=float(np.linalg.norm(kps[2] - kps[3])),
                         length_px=float(np.linalg.norm(kps[0] - kps[1])))


def _white_dots(rgba: np.ndarray) -> np.ndarray:
    white = (rgba[..., :3] >= 250).all(-1)
    if rgba.shape[2] == 4:
        white &= rgba[..., 3] >= 250
    n, _, stats, cents = cv2.connectedComponentsWithStats(white.astype(np.uint8))
    dots = [cents[i] for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 4]
    if len(dots) != 3:
        raise ValueError(f"expected 3 white dots, found {len(dots)}")
    return np.array(dots)


def make_template_from_files(folder: str | Path, image: str, shell: str, dots: str | None = None,
                             **build_kw) -> ShellTemplate:
    """Template from a hand-made cut-out.

    image: the original crop (BGR png); shell: RGBA png whose alpha marks the whole shell;
    dots: png with three white dots (the two closest together = front, the other = tail).
    """
    folder = Path(folder)
    img = cv2.imread(str(folder / image), cv2.IMREAD_COLOR)
    sh = cv2.imread(str(folder / shell), cv2.IMREAD_UNCHANGED)
    shell_mask = sh[..., 3] > 127 if sh.ndim == 3 and sh.shape[2] == 4 else sh.reshape(sh.shape[:2]) > 127
    if img.shape[:2] != shell_mask.shape:
        raise ValueError(f"size mismatch: image {img.shape[:2]} vs shell {shell_mask.shape}")
    # fill holes (the hand cut may have small gaps)
    cnts, _ = cv2.findContours(shell_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros(shell_mask.shape, np.uint8)
    cv2.drawContours(filled, [max(cnts, key=cv2.contourArea)], -1, 1, cv2.FILLED)
    shell_mask = filled.astype(bool)

    marks = None
    if dots:
        d = _white_dots(cv2.imread(str(folder / dots), cv2.IMREAD_UNCHANGED))
        pairs = [(0, 1), (0, 2), (1, 2)]
        i, j = min(pairs, key=lambda p: np.linalg.norm(d[p[0]] - d[p[1]]))
        tail = d[3 - i - j]
        front_mid = (d[i] + d[j]) / 2
        fwd = front_mid - tail
        fwd /= np.linalg.norm(fwd)
        left_dir = np.array([fwd[1], -fwd[0]])
        a, b = d[i], d[j]
        fl, fr = (a, b) if np.dot(a - front_mid, left_dir) > 0 else (b, a)
        marks = np.array([fl, fr, tail])
    else:
        ys, xs = np.nonzero(shell_mask)
        cov = np.cov(np.stack([xs, ys]))
        fwd = np.linalg.eigh(cov)[1][:, 0]  # short axis; sign unknown without dots
    return _build(img, shell_mask, fwd, marks, **build_kw)


def make_template(result: dict, frame: int, obj_id: int, params: kp.KPParams | None = None,
                  flip: bool = False, open_frac: float | None = None, **build_kw) -> ShellTemplate:
    """Automatic template from a SAM 3 mask (leg removal by opening)."""
    p = params or kp.KPParams()
    if open_frac is not None:
        p = kp.KPParams(**{**p.__dict__, "open_frac": open_frac})
    fr = result["frames"][frame]
    ids = [int(i) for i in fr["object_ids"]]
    if obj_id not in ids:
        raise ValueError(f"object id {obj_id} not in frame {frame}; ids there: {ids}")
    k = ids.index(obj_id)
    H, W = result["height"], result["width"]
    a = kp.analyse_mask(decode_mask(fr["masks"][k], H, W), p)
    if a is None:
        raise ValueError("could not find a shell in that mask; try another crab or open_frac")
    img = read_frames(result["video"], [frame])[frame]
    fwd = (1 if a["score"] >= 0 else -1) * a["u_short"] * (-1 if flip else 1)
    shell_full = np.zeros((H, W), bool)
    (ox, oy), sh = a["offset"], a["shell"]
    shell_full[oy:oy + sh.shape[0], ox:ox + sh.shape[1]] = sh
    return _build(img, shell_full, fwd, None, **build_kw)


def show_template(t: ShellTemplate, size: int = 300) -> np.ndarray:
    """BGR image of the template with its outline, keypoints and orientation dots."""
    img = t.image.copy()
    cv2.drawContours(img, [(t.contour + t.c).astype(np.int32).reshape(-1, 1, 2)], -1, (255, 255, 255), 1)
    for (x, y), col in zip(t.keypoints + t.c, kp.KP_COLORS):
        cv2.circle(img, (int(round(x)), int(round(y))), 3, col, -1)
    if t.marks is not None:
        for (x, y) in t.marks + t.c:
            cv2.circle(img, (int(round(x)), int(round(y))), 4, (255, 0, 255), 1)
    s = size / img.shape[0]
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)


# ----------------------------------------------------------------------------- fitting
@dataclass
class FitParams:
    w_inside: float = 1.0        # reward for the template shell lying inside the crab mask
    outside_tol: float = 0.02    # fraction of the shell allowed outside the SAM mask
    outside_penalty: float = 20.0  # steep cost per unit of shell outside beyond outside_tol
    max_rot_deg: float = 35.0    # rotation search range around the initial guess
    scale_range: float = 0.35    # allowed relative scale change (log) around the initial guess
    claw_zone: float = 0.0       # ignore mask pixels this close to the widest line (x half-length)
    claw_power: float = 0.0      # weight pixels by thickness^power (0 = plain mask pixel count)
    min_claw_conf: float = 0.15  # below this, front/rear are not labelled
    lock_size: bool = True


class _Level:
    """Template data at one resolution level, precomputed for fast weighted NCC."""

    def __init__(self, t: ShellTemplate, f: float):
        self.f = f
        S0 = t.shell.shape[0]
        self.S = S = max(8, int(round(S0 * f)))
        self.c = t.c * f
        rs = lambda a, interp: cv2.resize(a, (S, S), interpolation=interp)
        feat = rs(t.feat, cv2.INTER_AREA)
        self.shell = rs(t.shell.astype(np.uint8), cv2.INTER_NEAREST).astype(bool)
        win = rs(t.window.astype(np.uint8), cv2.INTER_NEAREST).astype(bool)
        w = rs(t.weight, cv2.INTER_LINEAR)[win]
        self.win, self.w = win, w / w.sum()
        self.a = []
        for ch in range(feat.shape[2]):
            v = feat[..., ch][win]
            v = v - (self.w * v).sum()
            self.a.append(v / np.sqrt((self.w * v * v).sum() + 1e-9))


def _matrix(lv: _Level, x, f_img: float) -> np.ndarray:
    """2x3 map: level template coords -> level image coords (image scaled by f_img)."""
    cx, cy, theta, s = x
    A = (s * lv.f ** -1 * f_img) * _rot(theta)      # template px at level -> image px at level
    b = np.array([cx, cy]) * f_img - A @ np.array([lv.c, lv.c])
    return np.hstack([A, b[:, None]])


def _score(lv: _Level, feat_img, mask_img, x, f_img) -> tuple[float, float]:
    M = _matrix(lv, x, f_img)
    S = lv.S
    warped = cv2.warpAffine(feat_img, M, (S, S), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_REFLECT)
    wm = cv2.warpAffine(mask_img, M, (S, S), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    inside = float(wm[lv.shell].mean())
    ncc = 0.0
    for ch, a in enumerate(lv.a):
        b = warped[..., ch][lv.win]
        b = b - (lv.w * b).sum()
        ncc += float((lv.w * a * b).sum() / np.sqrt((lv.w * b * b).sum() + 1e-9))
    return ncc / len(lv.a), inside


def _optimise(lv, feat_img, mask_img, f_img, x0, fp: FitParams, fixed_scale, maxfev, step):
    rot = np.radians(fp.max_rot_deg)
    base_s = x0[3] if fixed_scale is None else fixed_scale
    pos_norm = step * base_s * lv.c / lv.f           # position step ~ fraction of the shell size

    def unpack(z):
        x = np.array(x0, float)
        x[0] += z[0] * pos_norm
        x[1] += z[1] * pos_norm
        x[2] += np.clip(z[2], -1, 1) * rot
        x[3] = fixed_scale if fixed_scale is not None else x0[3] * np.exp(np.clip(z[3], -1, 1) * fp.scale_range)
        return x

    def cost(z):
        ncc, inside = _score(lv, feat_img, mask_img, unpack(z), f_img)
        outside = max(0.0, (1.0 - inside) - fp.outside_tol)
        return -(ncc + fp.w_inside * inside) + fp.outside_penalty * outside

    n = 3 if fixed_scale is not None else 4
    res = minimize(lambda z: cost(np.r_[z, np.zeros(4 - n)]), np.zeros(n), method="Powell",
                   options=dict(xtol=2e-3, ftol=1e-4, maxfev=maxfev))
    return unpack(np.r_[res.x, np.zeros(4 - n)])


def _fit_one(levels, imgs_lv, x0, fp: FitParams, fixed_scale=None):
    """Coarse (half res) then fine (full res). Returns (x, ncc, inside) at full res."""
    (lc, fc), (lf, ff) = levels
    x = _optimise(lc, *imgs_lv[0], fc, x0, fp, fixed_scale, maxfev=250, step=0.25)
    fine_fp = FitParams(**{**fp.__dict__, "max_rot_deg": 5.0, "scale_range": 0.05})
    x = _optimise(lf, *imgs_lv[1], ff, x, fine_fp, fixed_scale, maxfev=120, step=0.03)
    ncc, inside = _score(lf, *imgs_lv[1], x, ff)
    return x, ncc, inside


def _place(t: ShellTemplate, c: kp.Crab, x) -> None:
    cx, cy, theta, s = x
    A = s * _rot(theta)
    b = np.array([cx, cy])
    c.keypoints = t.keypoints @ A.T + b
    c.outline = t.contour @ A.T + b
    c.marks = None if t.marks is None else t.marks @ A.T + b
    c.center = b.copy()
    c.fwd = A @ np.array([0, -1.0])
    c.fwd = c.fwd / np.linalg.norm(c.fwd)
    c.scale = float(s)


def claw_score(t: ShellTemplate, mask: np.ndarray, x, zone: float = 0.0, power: float = 0.0,
               limbs_only: bool = False) -> float:
    """Front evidence for placement x from the mask shape.

    Splits the crab mask with the line through the shell's widest point (left-right keypoints)
    and compares the mask mass on the front side with the rear side (claws are in front).
    zone: ignore pixels within zone x half-length of the line; power: weight by thickness^power
    (0 = plain pixel count); limbs_only: ignore the shell itself.
    +1 = all mass in front, -1 = all behind."""
    cx, cy, theta, s = x
    A = s * _rot(theta)
    bx, by, bw, bh = cv2.boundingRect(mask)
    crop = mask[by:by + bh, bx:bx + bw]
    outline = t.contour @ A.T + np.array([cx - bx, cy - by])
    shell = np.zeros_like(crop)
    cv2.fillPoly(shell, [np.round(outline).astype(np.int32).reshape(-1, 1, 2)], 1)
    shell = cv2.dilate(shell, np.ones((5, 5), np.uint8))
    dist = cv2.distanceTransform(crop, cv2.DIST_L2, 5)
    ys, xs = np.nonzero(crop & (1 - shell) if limbs_only else crop)
    if len(xs) == 0:
        return 0.0
    fwd = A @ np.array([0, -1.0])
    fwd /= np.linalg.norm(fwd)
    lr_mid = (t.keypoints[2] + t.keypoints[3]) / 2 @ A.T + np.array([cx, cy])  # widest line
    along = (xs + bx - lr_mid[0]) * fwd[0] + (ys + by - lr_mid[1]) * fwd[1]
    half_len = s * t.length_px / 2
    w = dist[ys, xs] ** power if power else np.ones(len(xs))
    front = w[along > zone * half_len].sum()
    rear = w[along < -zone * half_len].sum()
    return float((front - rear) / max(front + rear, 1e-6))


def fit_all(result: dict, crabs: list[kp.Crab], t: ShellTemplate, fp: FitParams | None = None,
            progress: bool = True) -> list[kp.Crab]:
    """Fit the template to every crab (crabs from kp.compute_keypoints). Updates them in place."""
    from tqdm.auto import tqdm

    fp = fp or FitParams()
    H, W = result["height"], result["width"]
    for c in crabs:  # drop flags from a previous fit_all run
        c.flags = [f for f in c.flags if f in ("edge", "touching")]
    bf = kp.by_frame(crabs)
    imgs = read_frames(result["video"], bf.keys())
    t_area = float(t.shell.sum())
    levels = [(_Level(t, 0.5), 0.5), (_Level(t, 1.0), 1.0)]

    cache = {}
    bar = tqdm(total=len(crabs), desc="template fit", unit="crab", disable=not progress)
    for f in sorted(bf):
        feat = features(imgs[f])
        feat_half = cv2.resize(feat, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        fr = result["frames"][f]
        for c in bf[f]:
            mask = decode_mask(fr["masks"][c.det], H, W).astype(np.uint8)
            mask_half = cv2.resize(mask, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)
            imgs_lv = [(feat_half, mask_half), (feat, mask)]
            s0 = np.sqrt(c.shell_area / t_area)
            th0 = _angle_from_up(c.fwd)
            c.fit_fwd = _fit_one(levels, imgs_lv, np.array([*c.center, th0, s0]), fp)
            c.fit_back = _fit_one(levels, imgs_lv, np.array([*c.center, th0 + np.pi, s0]), fp)
            # claw evidence that the "fwd" placement points the right way (each fit judged
            # along its own axis; the back fit's evidence counts with opposite sign)
            c.claw_ev = 0.5 * (claw_score(t, mask, c.fit_fwd[0], fp.claw_zone, fp.claw_power)
                               - claw_score(t, mask, c.fit_back[0], fp.claw_zone, fp.claw_power))
            cache[(f, c.det)] = imgs_lv
            bar.update(1)
    bar.close()

    # Per track: front/rear from the claws (mask shape) only, then size lock from good fits.
    ok_inside = 1.0 - 2 * fp.outside_tol
    tracks: dict[int, list[kp.Crab]] = {}
    for c in crabs:
        tracks.setdefault(c.track, []).append(c)
    for tr in tracks.values():
        ev = float(np.mean([c.claw_ev for c in tr]))
        use_back = ev < 0
        conf = abs(ev)
        chosen = [(c.fit_back if use_back else c.fit_fwd) for c in tr]
        good = [x[0][3] for x in chosen if x[2] >= ok_inside]
        scale = float(np.median(good if good else [x[0][3] for x in chosen]))
        for c, (x, ncc, inside) in zip(tr, chosen):
            c.claw_conf = conf
            c.flipped = bool(use_back)
            c.raw_scale = float(x[3])
            if fp.lock_size:
                xl, nl, il = _fit_one(levels, cache[(c.frame, c.det)], x, fp, fixed_scale=scale)
                if il >= ok_inside or il >= inside:
                    x, ncc, inside = xl, nl, il
                else:
                    c.flags.append("unlocked")      # locked size doesn't fit this mask
            c.ncc, c.inside = float(ncc), float(inside)
            _place(t, c, x)
            v = np.full(4, 2)
            if conf < fp.min_claw_conf:
                v[:2] = 0
                c.flags.append("dir?")
            if inside < ok_inside:
                v[:] = 0
                c.flags.append("outside")
            if "edge" in c.flags:
                v[:] = 0
            c.vis = v
    return crabs


# ----------------------------------------------------------------------------- report / draw
def fit_table(crabs: list[kp.Crab], t: ShellTemplate):
    import pandas as pd
    df = pd.DataFrame([dict(track=c.track, frame=c.frame, raw_scale=c.raw_scale, scale=c.scale,
                            ncc=c.ncc, inside=c.inside, claw_conf=c.claw_conf,
                            flipped=c.flipped, flags=",".join(c.flags)) for c in crabs])
    if df.empty:
        return df
    g = df.groupby("track")
    out = pd.DataFrame({
        "frames": g.size(),
        "width_px": (g.scale.first() * t.width_px).round(1),
        "length_px": (g.scale.first() * t.length_px).round(1),
        "scale_cv_%": (100 * g.raw_scale.std() / g.raw_scale.mean()).round(1),
        "ncc": g.ncc.mean().round(2),
        "inside_min": g.inside.min().round(3),
        "claw_conf": g.claw_conf.first().round(2),
        "flipped": g.flipped.first(),
        "flags": g.flags.apply(lambda s: ",".join(sorted({f for x in s for f in x.split(",") if f}))),
    })
    return out.sort_values("frames", ascending=False)


def draw_fits(img: np.ndarray, crabs: list[kp.Crab], radius: int = 5, show_track: bool = True,
              show_marks: bool = True) -> None:
    for c in crabs:
        cv2.polylines(img, [c.outline.astype(np.int32).reshape(-1, 1, 2)], True,
                      (255, 255, 255), 1, cv2.LINE_AA)
        if show_marks and getattr(c, "marks", None) is not None:
            for m in c.marks:
                cv2.circle(img, (int(m[0]), int(m[1])), 4, (255, 0, 255), 1, cv2.LINE_AA)
    kp.draw_keypoints(img, crabs, show_ellipse=False, show_track=show_track, radius=radius)
