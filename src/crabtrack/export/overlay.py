"""Draw crabs (box, ID, heading, size, paths) on a frame. Shared by the viewer and video export."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


def crab_color(crab_id: int) -> tuple[int, int, int]:
    """Stable, distinct BGR colour per ID (golden-angle hue steps)."""
    hue = int((crab_id * 137.508) % 180)
    c = cv2.cvtColor(np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(c[0]), int(c[1]), int(c[2])


@dataclass
class OverlayOptions:
    boxes: bool = True
    labels: bool = True
    heading: bool = True
    crab_masks: bool = True          # fill the whole-crab outline (segmentation models)
    plate_masks: bool = True         # draw the back-plate outline (segmentation models)
    mask_alpha: float = 0.35
    trail_frames: int = 0            # short trail for every visible crab (0 = off)
    full_paths: set = field(default_factory=set)  # crab IDs whose whole path is drawn
    highlight: int | None = None
    excluded: set = field(default_factory=set)    # crab IDs removed in review: drawn grey
    not_crabs: set = field(default_factory=set)   # of those, false detections ("not a crab")


EXCLUDED_COLOR = (140, 140, 140)


OUTLINE_SEP = -1   # stored between polygons when one detection has several pieces (joined crabs)


def unpack_outline(v) -> list[np.ndarray] | None:
    """Stored flat [x0, y0, x1, y1, ...] (or None/NaN) -> list of (N, 1, 2) int32 polygons for
    OpenCV. Several pieces (a crab joined from two segments) are separated by a -1, -1 pair."""
    if v is None or isinstance(v, float) or len(v) < 6:
        return None
    a = np.asarray(v, np.int64).reshape(-1, 2)
    cuts = np.flatnonzero(a[:, 0] == OUTLINE_SEP)
    polys = [p for p in np.split(a, cuts) if len(p)]
    polys = [p[1:] if p[0, 0] == OUTLINE_SEP else p for p in polys]
    polys = [p.astype(np.int32).reshape(-1, 1, 2) for p in polys if len(p) >= 3]
    return polys or None


def join_outlines(values) -> list[int] | None:
    """Stored outlines of several pieces -> one stored value (see unpack_outline)."""
    out: list[int] = []
    for v in values:
        if v is None or isinstance(v, float) or len(v) < 6:
            continue
        if out:
            out += [OUTLINE_SEP, OUTLINE_SEP]
        out += [int(x) for x in v]
    return out or None


def draw_overlay(frame: np.ndarray, rows, paths: dict, sizes: dict, opt: OverlayOptions,
                 frame_idx: int) -> np.ndarray:
    """rows: iterable of records for this frame with crab_id, box_x1.., cx, cy, kp_*.
    paths: crab_id -> (frames array, Nx2 pixel points). sizes: crab_id -> width mm."""
    out = frame.copy()
    th = max(1, round(out.shape[1] / 960))
    rows = list(rows)

    # masks first, so everything else is drawn on top
    if opt.crab_masks:
        fills = [(unpack_outline(getattr(r, "outline", None)), int(r.crab_id)) for r in rows]
        fills = [(p, cid) for p, cid in fills if p is not None and cid not in opt.excluded]
        if fills:
            layer = out.copy()
            for p, cid in fills:
                cv2.fillPoly(layer, p, (0, 255, 255) if cid == opt.highlight else crab_color(cid))
            out = cv2.addWeighted(layer, opt.mask_alpha, out, 1 - opt.mask_alpha, 0)
            for p, cid in fills:
                cv2.polylines(out, p, True, crab_color(cid), th, cv2.LINE_AA)
    if opt.plate_masks:
        for r in rows:
            p = unpack_outline(getattr(r, "plate_outline", None))
            if p is not None:
                col = EXCLUDED_COLOR if int(r.crab_id) in opt.excluded else (255, 255, 255)
                cv2.polylines(out, p, True, col, th + 1, cv2.LINE_AA)

    # full paths (also for crabs not currently on screen)
    for cid in opt.full_paths:
        if cid in paths:
            _, pts = paths[cid]
            col = (0, 255, 255) if cid == opt.highlight else crab_color(cid)
            cv2.polylines(out, [pts.astype(np.int32).reshape(-1, 1, 2)], False, col, 2 * th, cv2.LINE_AA)
            cv2.circle(out, tuple(pts[0].astype(int)), 5 * th, col, -1, cv2.LINE_AA)

    for r in rows:
        cid = int(r.crab_id)
        col = (0, 255, 255) if cid == opt.highlight else crab_color(cid)
        if cid in opt.excluded:
            col = EXCLUDED_COLOR
        if opt.trail_frames and cid in paths and cid not in opt.full_paths:
            f, pts = paths[cid]
            m = (f <= frame_idx) & (f > frame_idx - opt.trail_frames)
            if m.sum() > 1:
                cv2.polylines(out, [pts[m].astype(np.int32).reshape(-1, 1, 2)], False, col, th, cv2.LINE_AA)
        x1, y1, x2, y2 = int(r.box_x1), int(r.box_y1), int(r.box_x2), int(r.box_y2)
        if opt.boxes:
            cv2.rectangle(out, (x1, y1), (x2, y2), col, (2 if cid == opt.highlight else 1) * th, cv2.LINE_AA)
        if opt.heading:
            rear = np.array([r.kp_rear_x, r.kp_rear_y])
            front = np.array([r.kp_front_x, r.kp_front_y])
            d = front - rear
            n = np.linalg.norm(d)
            if n > 0:
                c = np.array([r.cx, r.cy])
                tip = c + d / n * max(30.0, 1.2 * n)
                cv2.arrowedLine(out, tuple(c.astype(int)), tuple(tip.astype(int)), (255, 255, 255),
                                th + 1, cv2.LINE_AA, tipLength=0.3)
        if opt.labels:
            txt = f"#{cid}" + (" not a crab" if cid in opt.not_crabs else " excluded" if cid in opt.excluded else "")
            if cid in sizes and np.isfinite(sizes[cid]):
                txt += f" {sizes[cid]:.0f}mm"
            if hasattr(r, "body_heading_deg") and np.isfinite(r.body_heading_deg):
                txt += f" {r.body_heading_deg:.0f}°"
            fs = 0.45 * th
            (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
            cv2.rectangle(out, (x1, y1 - tht - 6), (x1 + tw + 4, y1), col, -1)
            cv2.putText(out, txt, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th, cv2.LINE_AA)
    return out
