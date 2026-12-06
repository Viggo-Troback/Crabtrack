"""Run a trained YOLO-seg model on a video and show it next to the SAM 3 masks.

YOLO output is converted to the same per-frame dict as the SAM 3 results, so both sides
are drawn by sam3_local.draw_overlay in the same style (crab masks coloured, back plates
outlined in white).
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

import sam3_local as s3


def yolo_to_frame(r, H: int, W: int, crab_cls: int = 0, plate_cls: int = 1) -> dict:
    """Ultralytics Results -> {"object_ids","scores","boxes","masks","plates"} (masks encoded)."""
    crabs = {"scores": [], "boxes": [], "masks": []}
    plates = {"scores": [], "boxes": [], "masks": []}
    if r.masks is not None and len(r.boxes):
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        boxes = r.boxes.xyxy.cpu().numpy()
        for poly, c, sc, box in zip(r.masks.xy, cls, conf, boxes):
            if len(poly) < 3:
                continue
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
            target = crabs if c == crab_cls else plates if c == plate_cls else None
            if target is None:
                continue
            target["scores"].append(float(sc))
            target["boxes"].append(box)
            target["masks"].append(s3.encode_mask(m.astype(bool), box))
    return {"object_ids": np.arange(len(crabs["scores"])),
            "scores": np.array(crabs["scores"]), "boxes": np.array(crabs["boxes"]).reshape(-1, 4),
            "masks": crabs["masks"],
            "plates": {"scores": np.array(plates["scores"]),
                       "boxes": np.array(plates["boxes"]).reshape(-1, 4), "masks": plates["masks"]}}


def _union(fr: dict, H: int, W: int, plates: bool = False) -> np.ndarray:
    masks = fr["plates"]["masks"] if plates else fr["masks"]
    u = np.zeros((H, W), bool)
    for enc in masks:
        u |= s3.decode_mask(enc, H, W)
    return u


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 1.0


def _label(img: np.ndarray, text: str) -> None:
    cv2.rectangle(img, (0, img.shape[0] - 44), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
    cv2.putText(img, text, (10, img.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (255, 255, 255), 2, cv2.LINE_AA)


def compare_video(model, video: str | Path, *, sam_result: dict | None = None,
                  stride: int = 10, max_frames: int | None = None,
                  imgsz: int = 960, conf: float = 0.25, device: str = "mps",
                  width: int = 1920, alpha: float = 0.5):
    """Run `model` on every `stride`-th frame (or on the SAM result's frames if given).

    Returns (frames, stats):
      frames: [(frame_idx, bgr)], SAM | YOLO side by side (YOLO only without a SAM result),
              `width` px wide in total
      stats:  per-frame rows: crabs_sam, crabs_yolo, plates_sam, plates_yolo, iou_crab, iou_plate, ms
    """
    from tqdm.auto import tqdm

    video = Path(video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {str(video)!r}")
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if sam_result is not None:
        wanted = sorted(sam_result["frames"])
    else:
        wanted = list(range(0, n_total, stride))
    if max_frames:
        wanted = wanted[:max_frames]

    frames, stats, pos = [], [], 0
    for idx in tqdm(wanted, desc="yolo", unit="fr"):
        while pos < idx:                     # sequential read (cv2 seeking is not accurate)
            cap.grab()
            pos += 1
        ok, bgr = cap.read()
        pos += 1
        if not ok:
            break
        H, W = bgr.shape[:2]
        t = time.perf_counter()
        r = model.predict(bgr, imgsz=imgsz, conf=conf, device=device, verbose=False, retina_masks=True)[0]
        ms = 1000 * (time.perf_counter() - t)
        yfr = yolo_to_frame(r, H, W)
        right = s3.draw_overlay(bgr, yfr, alpha=alpha, show_ids=False)
        _label(right, f"YOLO   {len(yfr['scores'])} crabs   {ms:.0f} ms")
        row = {"frame": idx, "crabs_yolo": len(yfr["scores"]),
               "plates_yolo": len(yfr["plates"]["scores"]), "ms": ms}
        if sam_result is not None:
            sfr = sam_result["frames"][idx]
            left = s3.draw_overlay(bgr, sfr, alpha=alpha, show_ids=False)
            _label(left, f"SAM 3   {len(sfr['scores'])} crabs")
            row.update(crabs_sam=len(sfr["scores"]), plates_sam=len(sfr["plates"]["masks"]),
                       iou_crab=_iou(_union(sfr, H, W), _union(yfr, H, W)),
                       iou_plate=_iou(_union(sfr, H, W, True), _union(yfr, H, W, True)))
            img = np.hstack([left, right])
        else:
            img = right
        if width and img.shape[1] != width:
            img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])),
                             interpolation=cv2.INTER_AREA)
        frames.append((idx, img))
        stats.append(row)
    cap.release()
    return frames, stats
