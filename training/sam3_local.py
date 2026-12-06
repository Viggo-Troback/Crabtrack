"""SAM 3 ("crab" text prompt) on Apple Silicon (MPS) / CPU, for auto-labelling.

Used by training/prepair_data.ipynb, and also runnable from the command line.
Uses the Hugging Face `transformers` port of SAM 3 (the official
facebookresearch/sam3 repo is CUDA-only). Frames are streamed one at a time,
so memory stays flat regardless of video length.

Result file (<video>.pkl):
    {
      "video": str, "fps": float, "width": int, "height": int, "stride": int, "prompt": str,
      "frames": {frame_idx: {"object_ids": int[N], "scores": float[N],
                             "boxes": float[N,4] (xyxy px), "masks": [encoded, ...]}}
    }
Masks are cropped to their box and bit-packed; `decode_mask` expands them.

CLI:
    python training/sam3_local.py <videos> --out data/projects/<recording>/<clip>/sam3 --stride 10
"""
from __future__ import annotations

import argparse
import os
import pickle
import subprocess
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import torch

MODEL_ID = "facebook/sam3"


# ----------------------------------------------------------------------------- model
def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_sam3(device: str = "auto", dtype: str | torch.dtype = "bfloat16"):
    """Load model + processor. Returns (model, processor, device, dtype)."""
    from transformers import Sam3VideoModel, Sam3VideoProcessor

    device = pick_device(device)
    dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
    model = Sam3VideoModel.from_pretrained(MODEL_ID).to(device, dtype=dtype).eval()
    processor = Sam3VideoProcessor.from_pretrained(MODEL_ID)
    return model, processor, device, dtype


def load_sam3_image(device: str = "auto", dtype: str | torch.dtype = "bfloat16"):
    """Load the SAM 3 image model (per-frame detection, no tracker).
    Returns (model, processor, device, dtype)."""
    from transformers import Sam3Model, Sam3Processor

    device = pick_device(device)
    dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
    model = Sam3Model.from_pretrained(MODEL_ID).to(device, dtype=dtype).eval()
    processor = Sam3Processor.from_pretrained(MODEL_ID)
    return model, processor, device, dtype


# ----------------------------------------------------------------------------- masks
def encode_mask(mask: np.ndarray, box: np.ndarray) -> dict:
    h, w = mask.shape
    x0, y0, x1, y1 = box
    x0, y0 = max(int(np.floor(x0)), 0), max(int(np.floor(y0)), 0)
    x1, y1 = min(int(np.ceil(x1)) + 1, w), min(int(np.ceil(y1)) + 1, h)
    crop = mask[y0:y1, x0:x1]
    return {"x0": x0, "y0": y0, "shape": crop.shape, "bits": np.packbits(crop)}


def decode_mask(enc: dict, height: int, width: int) -> np.ndarray:
    """Expand a stored mask back to a full-frame bool array."""
    ch, cw = enc["shape"]
    crop = np.unpackbits(enc["bits"], count=ch * cw).reshape(ch, cw).astype(bool)
    full = np.zeros((height, width), bool)
    full[enc["y0"]:enc["y0"] + ch, enc["x0"]:enc["x0"] + cw] = crop
    return full


# ----------------------------------------------------------------------------- inference
def run_video(video: str | Path, model, processor, device, dtype, *,
              prompt: str = "crab", stride: int = 10, start_frame: int = 0,
              max_frames: int | None = None, min_score: float = 0.0,
              out_path: str | Path | None = None, checkpoint_every: int = 100,
              progress: bool = True) -> dict:
    """Run SAM 3 on every `stride`-th frame. Returns the result dict (and saves it if out_path)."""
    from PIL import Image
    from tqdm.auto import tqdm

    video = Path(video)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Skip to start_frame by grabbing (cv2 seeking is not frame-accurate on mp4).
    for _ in range(start_frame):
        if not cap.grab():
            break

    n_todo = len(range(start_frame, n_total, stride))
    if max_frames is not None:
        n_todo = min(n_todo, max_frames)

    session = processor.init_video_session(
        inference_device=device, processing_device="cpu",
        video_storage_device="cpu", dtype=dtype,
    )
    processor.add_text_prompt(session, prompt)

    result = {"video": str(video), "fps": fps, "width": W, "height": H,
              "stride": stride, "prompt": prompt, "frames": {}}
    out_path = Path(out_path) if out_path else None
    part_path = out_path.with_suffix(".partial.pkl") if out_path else None

    bar = tqdm(total=n_todo, desc=video.name, unit="fr", disable=not progress)
    frame_idx, n_done = start_frame, 0
    try:
        while n_done < n_todo:
            ok, bgr = cap.read()
            if not ok:
                break
            if (frame_idx - start_frame) % stride:
                frame_idx += 1
                continue

            img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            inputs = processor(images=img, device=device, return_tensors="pt")
            with torch.inference_mode():
                out = model(inference_session=session,
                            frame=inputs.pixel_values[0].to(dtype))
            pp = processor.postprocess_outputs(session, out,
                                               original_sizes=inputs.original_sizes)

            scores = pp["scores"].float().cpu().numpy()
            keep = scores >= min_score
            ids = pp["object_ids"].cpu().numpy().astype(int)[keep]
            boxes = pp["boxes"].float().cpu().numpy()[keep]
            masks = pp["masks"].cpu().numpy().astype(bool)[keep]
            result["frames"][frame_idx] = {
                "object_ids": ids, "scores": scores[keep], "boxes": boxes,
                "masks": [encode_mask(m, b) for m, b in zip(masks, boxes)],
            }

            n_done += 1
            frame_idx += 1
            bar.update(1)
            bar.set_postfix(frame=frame_idx - 1, crabs=len(ids))
            if part_path and n_done % checkpoint_every == 0:
                save_results(result, part_path)
            if device == "mps" and n_done % 25 == 0:
                torch.mps.empty_cache()
    finally:
        bar.close()
        cap.release()

    if out_path:
        save_results(result, out_path)
        part_path.unlink(missing_ok=True)
    return result


def _mask_nms(masks: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """Indices to keep: drop a mask overlapping a higher-scoring one by IoU > iou_thr."""
    order = np.argsort(-scores)
    flat = masks.reshape(len(masks), -1)
    areas = flat.sum(1)
    keep: list[int] = []
    for i in order:
        if areas[i] == 0:
            continue
        ok = True
        for j in keep:
            inter = np.logical_and(flat[i], flat[j]).sum()
            if inter / (areas[i] + areas[j] - inter) > iou_thr:
                ok = False
                break
        if ok:
            keep.append(int(i))
    return np.array(keep, int)


def detect_frame(img_rgb, model, processor, device, dtype, prompts: dict[str, str],
                 threshold: float = 0.4, mask_threshold: float = 0.5,
                 nms_iou: float = 0.7) -> dict[str, dict]:
    """Run several text prompts on one frame, encoding the image only once.
    Returns {name: {"scores", "boxes", "masks" (bool N,H,W)}}."""
    inputs = processor(images=img_rgb, return_tensors="pt").to(device)
    sizes = inputs["original_sizes"].tolist()
    out = {}
    with torch.inference_mode():
        vision = model.get_vision_features(pixel_values=inputs["pixel_values"].to(dtype))
        for name, text in prompts.items():
            t = processor(text=text, return_tensors="pt").to(device)
            o = model(vision_embeds=vision, input_ids=t["input_ids"], attention_mask=t["attention_mask"])
            r = processor.post_process_instance_segmentation(
                o, threshold=threshold, mask_threshold=mask_threshold, target_sizes=sizes)[0]
            masks = r["masks"].cpu().numpy().astype(bool)
            scores = r["scores"].float().cpu().numpy()
            boxes = r["boxes"].float().cpu().numpy()
            if len(masks):
                k = _mask_nms(masks, scores, nms_iou)
                masks, scores, boxes = masks[k], scores[k], boxes[k]
            out[name] = {"scores": scores, "boxes": boxes, "masks": masks}
    return out


def run_video_image(video: str | Path, model, processor, device, dtype, *,
                    crab_prompt: str = "crab", plate_prompt: str = "crab back",
                    stride: int = 10, start_frame: int = 0, max_frames: int | None = None,
                    threshold: float = 0.4, plate_threshold: float = 0.4,
                    out_path: str | Path | None = None, checkpoint_every: int = 50,
                    progress: bool = True) -> dict:
    """SAM 3 image mode on every `stride`-th frame: whole crabs + back plates.

    frames[idx] = {"object_ids", "scores", "boxes", "masks"           (whole crabs),
                   "plates": {"scores", "boxes", "masks"}}             (back plates)
    object_ids are per-frame indices (crabs are linked across frames in post-processing).
    """
    from PIL import Image
    from tqdm.auto import tqdm

    video = Path(video)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for _ in range(start_frame):  # frame-accurate skip (cv2 seeking is not)
        if not cap.grab():
            break
    n_todo = len(range(start_frame, n_total, stride))
    if max_frames is not None:
        n_todo = min(n_todo, max_frames)

    result = {"video": str(video), "fps": fps, "width": W, "height": H, "stride": stride,
              "mode": "image", "prompt": crab_prompt, "plate_prompt": plate_prompt, "frames": {}}
    out_path = Path(out_path) if out_path else None
    part_path = out_path.with_suffix(".partial.pkl") if out_path else None
    prompts = {"crab": crab_prompt, "plate": plate_prompt}

    bar = tqdm(total=n_todo, desc=video.name, unit="fr", disable=not progress)
    frame_idx, n_done = start_frame, 0
    try:
        while n_done < n_todo:
            if (frame_idx - start_frame) % stride:
                if not cap.grab():
                    break
                frame_idx += 1
                continue
            ok, bgr = cap.read()
            if not ok:
                break
            img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            det = detect_frame(img, model, processor, device, dtype, prompts, threshold=threshold)
            c, pl = det["crab"], det["plate"]
            keep = pl["scores"] >= plate_threshold
            result["frames"][frame_idx] = {
                "object_ids": np.arange(len(c["scores"])),
                "scores": c["scores"], "boxes": c["boxes"],
                "masks": [encode_mask(m, b) for m, b in zip(c["masks"], c["boxes"])],
                "plates": {"scores": pl["scores"][keep], "boxes": pl["boxes"][keep],
                           "masks": [encode_mask(m, b) for m, b in
                                     zip(pl["masks"][keep], pl["boxes"][keep])]},
            }
            n_done += 1
            frame_idx += 1
            bar.update(1)
            bar.set_postfix(frame=frame_idx - 1, crabs=len(c["scores"]), plates=int(keep.sum()))
            if part_path and n_done % checkpoint_every == 0:
                save_results(result, part_path)
            if device == "mps" and n_done % 25 == 0:
                torch.mps.empty_cache()
    finally:
        bar.close()
        cap.release()

    if out_path:
        save_results(result, out_path)
        part_path.unlink(missing_ok=True)
    return result


def read_frames(video: str | Path, wanted) -> dict[int, np.ndarray]:
    """Frame-accurate sequential read of the wanted frame indices (cv2 seeking is not)."""
    wanted = sorted(set(int(w) for w in wanted))
    out, cap, pos = {}, cv2.VideoCapture(str(video)), 0
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {str(video)!r} (moved, or relative path?)")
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


def save_results(result: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(result, f)


def load_results(path: str | Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


# ----------------------------------------------------------------------------- visualisation
def color_for(obj_id: int) -> np.ndarray:
    rng = np.random.default_rng(int(obj_id))  # same crab -> same colour
    return rng.integers(60, 255, 3).astype(np.uint8)


def draw_overlay(frame_bgr: np.ndarray, fr: dict | None, alpha: float = 0.5,
                 show_boxes: bool = False, show_ids: bool = True,
                 show_contours: bool = True, show_plates: bool = True) -> np.ndarray:
    """Draw masks (and optionally boxes / ids) of one frame result onto a BGR frame."""
    out = frame_bgr.copy()
    if not fr or len(fr["object_ids"]) == 0:
        return out
    H, W = out.shape[:2]
    for oid, score, box, enc in zip(fr["object_ids"], fr["scores"], fr["boxes"], fr["masks"]):
        m = decode_mask(enc, H, W)
        c = color_for(oid)
        out[m] = ((1 - alpha) * out[m] + alpha * c).astype(np.uint8)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if show_contours:
            cv2.drawContours(out, cnts, -1, tuple(int(v) for v in c), 2)
        x0, y0, x1, y1 = box.astype(int)
        if show_boxes:
            cv2.rectangle(out, (x0, y0), (x1, y1), tuple(int(v) for v in c), 1)
        if show_ids:
            cv2.putText(out, f"{oid}", (x0, max(y0 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2, cv2.LINE_AA)
    if show_plates and "plates" in fr:
        for enc in fr["plates"]["masks"]:
            pm = decode_mask(enc, H, W).astype(np.uint8)
            cnts, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnts, -1, (255, 255, 255), 2)
    cv2.putText(out, f"{len(fr['object_ids'])} crabs", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def render_frames(result: dict, width: int = 960, extra=None,
                  **overlay_kw) -> list[tuple[int, np.ndarray]]:
    """Read the processed frames from the video and return [(frame_idx, overlay_bgr), ...].

    extra: optional callable(img_bgr, frame_idx) that draws more on the full-res frame.
    """
    from tqdm.auto import tqdm

    # Read sequentially: cv2 seeking (CAP_PROP_POS_FRAMES) is not frame-accurate on
    # mp4/H.264, which would draw masks on the wrong frame.
    wanted = sorted(result["frames"])
    cap = cv2.VideoCapture(result["video"])
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {result['video']!r} (moved, or relative path?)")
    frames = []
    pos = 0
    for idx in tqdm(wanted, desc="render", unit="fr"):
        bgr = None
        while pos <= idx:
            ok, bgr = cap.read() if pos == idx else (cap.grab(), None)
            pos += 1
            if not ok:
                break
        if bgr is None:
            break
        img = draw_overlay(bgr, result["frames"][idx], **overlay_kw)
        if extra is not None:
            extra(img, idx)
        if width and img.shape[1] != width:
            img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])),
                             interpolation=cv2.INTER_AREA)
        cv2.putText(img, f"frame {idx}", (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1, cv2.LINE_AA)
        frames.append((idx, img))
    cap.release()
    return frames


def write_mp4(frames: list[tuple[int, np.ndarray]], path: str | Path, fps: float) -> Path:
    """Write H.264 mp4 (plays in QuickTime / browsers) using the bundled ffmpeg."""
    import imageio_ffmpeg

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0][1].shape[:2]
    w, h = w - w % 2, h - h % 2
    proc = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps}",
         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(path)],
        stdin=subprocess.PIPE)
    for _, img in frames:
        proc.stdin.write(np.ascontiguousarray(img[:h, :w]).tobytes())
    proc.stdin.close()
    proc.wait()
    return path


def player(frames: list[tuple[int, np.ndarray]], fps: float = 5.0):
    """Inline video player (ipywidgets): play/pause, speed, frame slider."""
    import ipywidgets as w
    from IPython.display import display

    jpgs = [cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
            for _, img in frames]
    image = w.Image(value=jpgs[0], format="jpeg")
    play = w.Play(min=0, max=len(jpgs) - 1, step=1, interval=int(1000 / fps))
    slider = w.IntSlider(min=0, max=len(jpgs) - 1, description="frame",
                         layout=w.Layout(width="60%"))
    speed = w.FloatSlider(value=fps, min=0.5, max=30, step=0.5, description="fps")
    label = w.Label()
    w.jslink((play, "value"), (slider, "value"))

    def on_frame(change):
        i = change["new"]
        image.value = jpgs[i]
        label.value = f"video frame {frames[i][0]}"

    def on_speed(change):
        play.interval = int(1000 / change["new"])

    slider.observe(on_frame, names="value")
    speed.observe(on_speed, names="value")
    on_frame({"new": 0})
    display(w.VBox([w.HBox([play, slider, label]), speed, image]))


# ----------------------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help="video files or folders of .mp4")
    ap.add_argument("--out", type=Path, default=Path("data/sam3"))
    ap.add_argument("--prompt", default="crab")
    ap.add_argument("--stride", type=int, default=10,
                    help="process every Nth frame (10 = 5 fps on 50 fps video)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    videos: list[Path] = []
    for p in args.inputs:
        videos += sorted(p.glob("*.mp4")) if p.is_dir() else [p]

    model, processor, device, dtype = load_sam3(args.device, args.dtype)
    print(f"device={device} dtype={dtype} videos={len(videos)}", flush=True)
    for v in videos:
        out_path = args.out / f"{v.stem}.pkl"
        if out_path.exists() and not args.overwrite:
            print(f"skip (exists): {out_path}")
            continue
        t0 = time.time()
        res = run_video(v, model, processor, device, dtype, prompt=args.prompt,
                        stride=args.stride, max_frames=args.max_frames,
                        min_score=args.min_score, out_path=out_path)
        print(f"done: {v.name} -> {out_path} ({len(res['frames'])} frames, "
              f"{(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
