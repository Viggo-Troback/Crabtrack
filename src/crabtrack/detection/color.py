"""Colour-based baseline detector for red crabs (no training needed).

A crab is a dark carapace blob surrounded by saturated red (legs, claws).
Carapace ellipse -> keypoints: long axis = left/right, short axis = front/rear.
The front is the side with more red mass (the claws).

Used as a stand-in until the YOLO-pose model exists, and as the geometric
core of the auto-labelling step.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from crabtrack.detection.base import Detection


@dataclass
class ColorDetectorParams:
    min_carapace_px: int = 900      # minimum dark-blob area (pixels)
    max_carapace_px: int = 20000
    dark_value: int = 80            # HSV V below this = carapace candidate
    leg_width_px: int = 19          # opening kernel; must exceed leg thickness
    fill_px: int = 7                # closing kernel; fills carapace markings
    red_ring_min: float = 0.12      # min fraction of red pixels around the carapace
    body_radius: float = 2.4        # crab extent in carapace half-widths


class ColorDetector:
    name = "colour baseline"

    def __init__(self, params: ColorDetectorParams | None = None):
        self.p = params or ColorDetectorParams()

    @staticmethod
    def red_mask(hsv: np.ndarray) -> np.ndarray:
        h, s, v = cv2.split(hsv)
        return (((h <= 12) | (h >= 160)) & (s >= 80) & (v >= 60)).astype(np.uint8)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        p = self.p
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        red = self.red_mask(hsv)
        dark_raw = (hsv[..., 2] < p.dark_value).astype(np.uint8)
        # Close first to fill the light carapace markings, then open with a
        # kernel wider than a leg so legs/claws detach and only carapaces remain.
        kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.fill_px, p.fill_px))
        ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.leg_width_px, p.leg_width_px))
        dark = cv2.morphologyEx(dark_raw, cv2.MORPH_CLOSE, kc)
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, ko)

        # Whole-crab regions: red legs + dark parts, connected.
        body = cv2.morphologyEx(red | dark_raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        n_lab, labels = cv2.connectedComponents(body)

        h, w = red.shape
        contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        out: list[Detection] = []
        sizes: list[float] = []
        for c in contours:
            area = cv2.contourArea(c)
            if not (p.min_carapace_px <= area <= p.max_carapace_px) or len(c) < 5:
                continue
            (cx, cy), (d1, d2), ang = cv2.fitEllipse(c)
            if min(d1, d2) <= 0 or max(d1, d2) / min(d1, d2) > 3.0:
                continue  # long thin dark things (tripod legs, sticks)
            major = max(d1, d2) / 2
            minor = min(d1, d2) / 2
            # ellipse axis directions (OpenCV: angle of the first axis d1)
            a = np.radians(ang)
            u1 = np.array([np.cos(a), np.sin(a)])
            u2 = np.array([-np.sin(a), np.cos(a)])
            u_long, u_short = (u1, u2) if d1 >= d2 else (u2, u1)

            # red pixels in a disc around the carapace
            R = int(np.ceil(p.body_radius * major))
            x0, x1 = max(0, int(cx) - R), min(w, int(cx) + R + 1)
            y0, y1 = max(0, int(cy) - R), min(h, int(cy) + R + 1)
            ys, xs = np.nonzero(red[y0:y1, x0:x1])
            xs = xs + x0
            ys = ys + y0
            rel = np.stack([xs - cx, ys - cy], axis=1).astype(float)
            r = np.linalg.norm(rel, axis=1)
            near = r <= R
            ring_area = np.pi * (R**2 - major * minor)
            red_frac = near.sum() / max(ring_area, 1)
            if red_frac < p.red_ring_min:
                continue

            # front = side of the short axis with more red mass (claws)
            proj = rel[near] @ u_short
            pos, neg = (proj > minor * 0.5).sum(), (proj < -minor * 0.5).sum()
            sign = 1.0 if pos >= neg else -1.0
            fr_conf = abs(pos - neg) / max(pos + neg, 1)

            c0 = np.array([cx, cy])
            front = c0 + sign * minor * u_short
            rear = c0 - sign * minor * u_short
            # left/right as seen from the crab facing front (image y points down)
            fwd = sign * u_short
            left_dir = np.array([fwd[1], -fwd[0]])
            left = c0 + major * left_dir
            right = c0 - major * left_dir

            # Box: pixels of this crab's own body region within reach of the carapace
            lab = labels[int(cy), int(cx)]
            sub = labels[y0:y1, x0:x1] == lab if lab > 0 else np.zeros((y1 - y0, x1 - x0), bool)
            by, bx = np.nonzero(sub)
            bx, by = bx + x0, by + y0
            keep = np.hypot(bx - cx, by - cy) <= R
            pts = np.vstack([np.stack([bx[keep], by[keep]], 1), c.reshape(-1, 2)])
            bx0, by0 = pts.min(0)
            bx1, by1 = pts.max(0)
            out.append(Detection(
                box=np.array([bx0, by0, bx1, by1], float),
                keypoints=np.array([front, rear, left, right]),
                kp_conf=np.array([fr_conf, fr_conf, 1.0, 1.0]),
                conf=float(min(1.0, red_frac / 0.4)),
            ))
            sizes.append(area)
        return self._suppress_nested(out, sizes)

    @staticmethod
    def _suppress_nested(dets: list[Detection], sizes: list[float]) -> list[Detection]:
        """Drop a detection whose carapace centre lies inside a larger crab's carapace reach."""
        order = np.argsort(sizes)[::-1]
        kept: list[int] = []
        for i in order:
            ci = dets[i].center
            if all(np.linalg.norm(ci - dets[j].center)
                   > 0.9 * np.linalg.norm(dets[j].keypoints[2] - dets[j].keypoints[3]) for j in kept):
                kept.append(i)
        return [dets[i] for i in sorted(kept)]
