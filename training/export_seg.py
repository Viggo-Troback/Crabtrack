"""Export SAM 3 results as a segmentation training set.

Writes the YOLO-seg (Ultralytics) layout:

    out_dir/
      images/{train,val}/<video>_f000010.jpg
      labels/{train,val}/<video>_f000010.txt    one line per instance: cls x1 y1 x2 y2 ... (0-1)
      masks/{train,val}/<video>_f000010.png     optional semantic mask: 0 bg, 1 crab, 2 back plate
      data.yaml

Every instance in a kept frame is exported. Dropping single crabs would teach the model
that those crabs are background, so filtering is done per frame instead.
Train/val are split in blocks of consecutive frames, because neighbouring frames are near
duplicates and would leak into val.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from sam3_local import decode_mask

CLASS_NAMES = {"crab": 0, "back_plate": 1}


def mask_to_polygon(mask: np.ndarray, eps_px: float = 1.0, min_part_frac: float = 0.05) -> np.ndarray | None:
    """One polygon per instance (YOLO-seg allows one). Parts of the mask smaller than
    min_part_frac of the largest part are dropped; the rest are joined into one outline."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    areas = np.array([cv2.contourArea(c) for c in cnts])
    keep = [c for c, a in sorted(zip(cnts, areas), key=lambda t: -t[1]) if a >= min_part_frac * areas.max()]
    polys = [cv2.approxPolyDP(c, eps_px, True).reshape(-1, 2) for c in keep]
    polys = [p for p in polys if len(p) >= 3]
    if not polys:
        return None
    if len(polys) == 1:
        return polys[0].astype(float)
    # join parts: go out to each extra part at its nearest point and come back the same way
    out = polys[0]
    for p in polys[1:]:
        d = np.linalg.norm(out[:, None, :] - p[None, :, :], axis=2)
        i, j = np.unravel_index(np.argmin(d), d.shape)
        p = np.roll(p, -j, axis=0)
        out = np.vstack([out[:i + 1], p, p[:1], out[i:]])
    return out.astype(float)


def split_frames(frames: list[int], val_frac: float, block: int, seed: int = 0) -> dict[int, str]:
    """Assign blocks of `block` consecutive processed frames to train or val."""
    frames = sorted(frames)
    blocks = [frames[i:i + block] for i in range(0, len(frames), block)]
    rng = np.random.default_rng(seed)
    n_val = int(round(val_frac * len(blocks)))
    if val_frac > 0 and len(blocks) > 1:
        n_val = max(1, n_val)
    val_blocks = set(rng.choice(len(blocks), size=min(n_val, len(blocks) - 1), replace=False).tolist()) \
        if n_val else set()
    return {f: ("val" if bi in val_blocks else "train") for bi, b in enumerate(blocks) for f in b}


def export_yolo_seg(result: dict, out_dir: str | Path, *, classes=("crab", "back_plate"),
                    min_score: float = 0.0, min_frame_score: float = 0.0,
                    val_frac: float = 0.2, block: int = 10, seed: int = 0,
                    eps_px: float = 1.0, write_png_masks: bool = True, jpg_quality: int = 95,
                    progress: bool = True) -> dict:
    """Write images + labels for every processed frame of `result`.

    min_score:       instances below this score are left out (they are probably not crabs)
    min_frame_score: skip the whole frame if any kept crab scores below this (unsure frame)
    Returns counts per split.
    """
    from tqdm.auto import tqdm

    out_dir = Path(out_dir)
    video = Path(result["video"])
    H, W = result["height"], result["width"]
    stem = video.stem
    frames = result["frames"]
    split = split_frames(list(frames), val_frac, block, seed)
    names = [n for n in CLASS_NAMES if n in classes]
    cls_id = {n: i for i, n in enumerate(names)}
    for s in ("train", "val"):
        (out_dir / "images" / s).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / s).mkdir(parents=True, exist_ok=True)
        if write_png_masks:
            (out_dir / "masks" / s).mkdir(parents=True, exist_ok=True)

    stats = {"train": {"images": 0, "crab": 0, "back_plate": 0},
             "val": {"images": 0, "crab": 0, "back_plate": 0}, "skipped_frames": 0}
    wanted = sorted(frames)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {str(video)!r}")
    pos = 0
    for idx in tqdm(wanted, desc="export", disable=not progress):
        while pos < idx:                 # sequential read: cv2 seeking is not frame-accurate
            cap.grab()
            pos += 1
        ok, img = cap.read()
        pos += 1
        if not ok:
            break
        fr = frames[idx]
        groups = [("crab", fr["scores"], fr["masks"])]
        if "back_plate" in cls_id and "plates" in fr:
            groups.append(("back_plate", fr["plates"]["scores"], fr["plates"]["masks"]))

        crab_scores = [s for s in fr["scores"] if s >= min_score]
        if crab_scores and min(crab_scores) < min_frame_score:
            stats["skipped_frames"] += 1
            continue

        lines, sem = [], np.zeros((H, W), np.uint8)
        counts = {"crab": 0, "back_plate": 0}
        for name, scores, masks in groups:
            if name not in cls_id:
                continue
            for sc, enc in zip(scores, masks):
                if sc < min_score:
                    continue
                m = decode_mask(enc, H, W)
                poly = mask_to_polygon(m, eps_px)
                if poly is None:
                    continue
                xy = (poly / [W, H]).clip(0, 1).ravel()
                lines.append(f"{cls_id[name]} " + " ".join(f"{v:.6f}" for v in xy))
                sem[m] = 1 if name == "crab" else 2          # plate drawn over the crab
                counts[name] += 1

        s = split[idx]
        name = f"{stem}_f{idx:06d}"
        cv2.imwrite(str(out_dir / "images" / s / f"{name}.jpg"), img,
                    [cv2.IMWRITE_JPEG_QUALITY, jpg_quality])
        (out_dir / "labels" / s / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        if write_png_masks:
            cv2.imwrite(str(out_dir / "masks" / s / f"{name}.png"), sem)
        stats[s]["images"] += 1
        for k, v in counts.items():
            stats[s][k] += v
    cap.release()

    (out_dir / "data.yaml").write_text(
        f"path: {out_dir.resolve()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    return stats


def draw_labels(image_path: str | Path, label_path: str | Path, alpha: float = 0.4) -> np.ndarray:
    """Re-draw an exported label file on its image (RGB), to check the export."""
    img = cv2.imread(str(image_path))
    H, W = img.shape[:2]
    over = img.copy()
    colors = [(0, 200, 255), (255, 255, 255)]   # BGR: crab orange, back plate white
    for line in Path(label_path).read_text().splitlines():
        v = line.split()
        c = int(v[0])
        pts = (np.array(v[1:], float).reshape(-1, 2) * [W, H]).astype(np.int32)
        cv2.fillPoly(over, [pts], colors[c % len(colors)])
        cv2.polylines(img, [pts], True, colors[c % len(colors)], 1, cv2.LINE_AA)
    img = cv2.addWeighted(over, alpha, img, 1 - alpha, 0)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
