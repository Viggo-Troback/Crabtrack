"""Trained YOLO-seg detector: whole-crab masks + back-plate (carapace) masks.

The 4 carapace keypoints the rest of the app uses come from the back-plate mask:
  - left/right: ends of the plate's widest chord along its long axis (PCA)
  - front/rear: plate extremes along the perpendicular axis, through the centre
  - which end is the front: limb mass (crab mask minus plate) in a narrow cone along
    that axis. Walking legs stick out sideways, the claws point forward.
Keypoint confidence: left/right = plate score, front/rear = how one-sided the claw
evidence is (0 = no idea, 1 = all of it on one side). The app's heading-flip fix and
size measurement use these confidences.

A crab without a back plate gets keypoints from its own mask with confidence 0, so it is
still tracked but never measured.
"""

from __future__ import annotations

import cv2
import numpy as np

from crabtrack.detection.base import Detection


class YoloSegDetector:
    def __init__(self, weights: str, conf: float = 0.35, imgsz: int | None = None,
                 device: str | None = None, model=None,
                 claw_cone_deg: float = 30.0, pair_min_inside: float = 0.8):
        from ultralytics import YOLO  # heavy import, only when used

        from crabtrack.detection.yolo import _best_device

        self.model = model if model is not None else YOLO(weights)
        self.conf = conf
        self.imgsz = imgsz or int(self.model.overrides.get("imgsz") or 960)  # training size
        self.device = device or _best_device()
        # classes by name, so a model with other classes fails loudly instead of finding nothing
        ids = {str(n).lower(): int(i) for i, n in self.model.names.items()}
        if "crab" not in ids:
            raise ValueError(
                f"{weights} has no 'crab' class (its classes: {', '.join(list(ids)[:6])}"
                f"{', …' if len(ids) > 6 else ''}). This looks like the untrained base model; "
                "choose the trained one, e.g. data/training/runs/<run>/weights/best.pt.")
        self.crab_cls = ids["crab"]
        self.plate_cls = ids.get("back_plate", -1)   # without plates: keypoints from the crab mask, conf 0
        self.cone_deg, self.pair_min_inside = claw_cone_deg, pair_min_inside
        self.name = f"YOLO-seg ({weights})"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        if r.masks is None or r.boxes is None or len(r.boxes) == 0:
            return []
        cls = r.boxes.cls.cpu().numpy().astype(int)
        confs = r.boxes.conf.cpu().numpy()
        boxes = r.boxes.xyxy.cpu().numpy()
        polys = r.masks.xy
        crabs = [i for i in range(len(cls)) if cls[i] == self.crab_cls and len(polys[i]) >= 3]
        plates = [i for i in range(len(cls)) if cls[i] == self.plate_cls and len(polys[i]) >= 3]
        H, W = frame.shape[:2]
        used: set[int] = set()
        out = []
        for i in crabs:
            # crop around the crab: all mask work happens in this small window
            x0, y0 = np.floor(boxes[i][:2]).astype(int) - 2
            x1, y1 = np.ceil(boxes[i][2:]).astype(int) + 3
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            off = np.array([x0, y0])
            cm = _raster(polys[i], off, (y1 - y0, x1 - x0))
            if not cm.any():
                continue
            # pair: the plate lying most inside this crab
            best, best_in, pm = -1, 0.0, None
            for j in plates:
                if j in used:
                    continue
                c = polys[j].mean(0)
                if not (x0 <= c[0] < x1 and y0 <= c[1] < y1):
                    continue
                m = _raster(polys[j], off, cm.shape)
                area = m.sum()
                inside = (m & cm).sum() / area if area else 0.0
                if inside > best_in:
                    best, best_in, pm = j, inside, m
            if best >= 0 and best_in >= self.pair_min_inside:
                used.add(best)
                kps, kpc = self._keypoints(cm, pm, float(confs[best]))
                plate_outline = polys[best]
            else:
                kps, kpc = self._keypoints(cm, None, 0.0)
                plate_outline = None
            out.append(Detection(boxes[i].astype(float), kps + off, kpc, float(confs[i]),
                                 outline=np.asarray(polys[i], float),
                                 plate_outline=None if plate_outline is None else np.asarray(plate_outline, float)))
        return out

    def _keypoints(self, cm: np.ndarray, pm: np.ndarray | None, plate_conf: float):
        """front, rear, left, right (crop coordinates) and their confidences."""
        g = _axes(pm if pm is not None else cm)
        if g is None:
            ys, xs = np.nonzero(cm)
            c = np.array([xs.mean(), ys.mean()])
            return np.repeat(c[None], 4, 0), np.zeros(4)
        c, u_lr, u_fr, lr_pts, fr_pts = g
        ev = _claw_evidence(c, u_lr, u_fr, cm, pm, self.cone_deg) if pm is not None else 0.0
        fwd = u_fr if ev >= 0 else -u_fr
        front, rear = (fr_pts[0], fr_pts[1]) if ev >= 0 else (fr_pts[1], fr_pts[0])
        left_dir = np.array([fwd[1], -fwd[0]])          # crab's left seen from above (image y down)
        a, b = lr_pts
        mid = (a + b) / 2
        left, right = (a, b) if np.dot(a - mid, left_dir) > 0 else (b, a)
        if pm is None:
            return np.array([front, rear, left, right]), np.zeros(4)
        return np.array([front, rear, left, right]), np.array([abs(ev), abs(ev), plate_conf, plate_conf])


def _raster(poly: np.ndarray, off: np.ndarray, shape) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(poly) - off).astype(np.int32)], 1)
    return m.astype(bool)


def _axes(mask: np.ndarray):
    """Centre, long (left/right) and short (front/rear) axes, widest-chord ends, front/rear ends."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:
        return None
    P = np.stack([xs, ys], 1).astype(float)
    c = P.mean(0)
    _, evecs = np.linalg.eigh(np.cov((P - c).T))
    u_lr = evecs[:, 1]
    u_fr = np.array([-u_lr[1], u_lr[0]])
    a, b = (P - c) @ u_lr, (P - c) @ u_fr
    rows = np.round(b).astype(int)
    order = np.argsort(rows)
    rows_s, a_s = rows[order], a[order]
    starts = np.r_[0, np.flatnonzero(np.diff(rows_s)) + 1]
    lo, hi = np.minimum.reduceat(a_s, starts), np.maximum.reduceat(a_s, starts)
    width = hi - lo
    near = np.flatnonzero(width >= 0.98 * width.max())
    k = near[len(near) // 2]                              # middle of the widest rows
    r = rows_s[starts[k]]
    lr_pts = np.array([c + lo[k] * u_lr + r * u_fr, c + hi[k] * u_lr + r * u_fr])
    band = np.abs(a) <= 1.5
    if band.sum() < 2:   # e.g. a C-shaped crab mask with nothing on the centre line
        band = np.abs(a) <= np.partition(np.abs(a), min(len(a) - 1, 20))[min(len(a) - 1, 20)]
    fr_pts = np.array([c + b[band].max() * u_fr, c + b[band].min() * u_fr])
    return c, u_lr, u_fr, lr_pts, fr_pts


def _claw_evidence(c, u_lr, u_fr, cm, pm, cone_deg: float) -> float:
    """+1: all limb mass in the cone is on the +u_fr side, -1: all on the -u_fr side."""
    plate = cv2.dilate(pm.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    ys, xs = np.nonzero(cm & ~plate)
    if len(xs) == 0:
        return 0.0
    rel = np.stack([xs, ys], 1) - c
    along, lat = rel @ u_fr, rel @ u_lr
    in_cone = np.degrees(np.arctan2(np.abs(lat), np.abs(along))) < cone_deg
    front = (in_cone & (along > 0)).sum()
    rear = (in_cone & (along < 0)).sum()
    return float((front - rear) / max(front + rear, 1))
