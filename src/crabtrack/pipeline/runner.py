"""Headless end-to-end run: video + calibration + config -> results folder."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from crabtrack.analysis.measure import mark_candidates, measure_crabs
from crabtrack.analysis.trajectory import build_tracks_table, circular_mean_deg, fix_heading_flips
from crabtrack.calibration import Calibration
from crabtrack.detection import make_detector
from crabtrack.io import FrameReader, video_timing
from crabtrack.pipeline.review import EXCLUDED_CSV, REVIEW_FILE
from crabtrack.detection.base import KEYPOINTS
from crabtrack.export.overlay import OverlayOptions, crab_color, draw_overlay
from crabtrack.export.plots import write_plots
from crabtrack.export.proofread import write_proofread_images
from crabtrack.geometry import bearing_deg
from crabtrack.pipeline.config import RunConfig
from crabtrack.tracking.kalman import KalmanTracker
from crabtrack.tracking.stitch import renumber, stitch_tracks

# progress(stage, done, total, info)
ProgressFn = Callable[[str, int, int, dict], None]

STAGES = ["Detecting and tracking", "Linking tracks", "Analysing", "Proofread images",
          "Plots", "Overlay video", "Saving"]


class Cancelled(Exception):
    pass


def frame_range(cfg: RunConfig, fps: float, n_frames: int) -> range:
    start = max(0, int(round(cfg.start_s * fps)))
    end = n_frames if cfg.end_s <= 0 else min(n_frames, int(round(cfg.end_s * fps)))
    return range(start, end, max(1, cfg.frame_step))


def run_pipeline(cfg: RunConfig, cal: Calibration, progress: ProgressFn | None = None,
                 cancel: threading.Event | None = None) -> Path:
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    def emit(stage, done, total, **info):
        if progress:
            progress(stage, done, total, info)

    def check():
        if cancel is not None and cancel.is_set():
            raise Cancelled()

    fps, n_frames = video_timing(cfg.video)   # header fps can be wrong (e.g. 50 for 25 fps)
    frames = frame_range(cfg, fps, n_frames)
    step = max(1, cfg.frame_step)
    fps_eff = fps / step

    detector = make_detector(cfg.detector, cfg.weights, cfg.det_conf)
    tracker = KalmanTracker(cfg.tracker, dt=step / fps)
    emit(STAGES[0], 0, len(frames), log=f"Detector: {detector.name}. "
         f"{len(frames)} frames to process ({fps:.2f} fps, every {step}).")

    # ---------------------------------------------------------------- 1. detect + track
    rows: list[dict] = []
    offsets: dict[int, int] = {}
    reader = FrameReader(cfg.video, fps)        # frame-accurate (cv2 seeking is not)
    t_start = last_preview = time.time()
    for k, f in enumerate(frames):
        check()
        frame = reader.read(f)
        if frame is None:
            emit(STAGES[0], k, len(frames), log=f"Video ended early at frame {f}.")
            break
        dets = detector.detect(frame)
        if dets:
            kps_px = np.concatenate([d.keypoints for d in dets])
            kps_w = cal.pixel_to_world_mm(kps_px).reshape(len(dets), 4, 2)
            centers_w = kps_w.mean(axis=1)
        else:
            centers_w = np.zeros((0, 2))
        assigned = tracker.update(f, centers_w)
        offsets[f] = len(rows)
        for i, d in enumerate(dets):
            rows.append(_record(f, f / fps, d, kps_w[i]))

        now = time.time()
        if now - last_preview > 0.4 or k == len(frames) - 1:
            last_preview = now
            rate = (k + 1) / max(now - t_start, 1e-6)
            emit(STAGES[0], k + 1, len(frames), fps=rate, eta_s=(len(frames) - k - 1) / rate,
                 n_active=tracker.n_active, n_dets=len(dets), n_total=tracker._next_id - 1,
                 preview=_preview(frame, dets, assigned))
    reader.release()

    # ---------------------------------------------------------------- 2. link
    check()
    emit(STAGES[1], 0, 1)
    obs = pd.DataFrame(rows)
    ids = np.zeros(len(obs), int)
    for t in tracker.all_tracks():
        for f, i in t.obs:
            ids[offsets[f] + i] = t.id
    if obs.empty:
        raise ValueError("No crabs were detected. Check the detector settings and video range.")
    obs["crab_id"] = ids
    obs = obs[obs["crab_id"] > 0]
    n_raw = obs["crab_id"].nunique()
    obs = stitch_tracks(obs, int(cfg.stitch_gap_s * fps), cfg.stitch_dist_mm)
    dur = obs.groupby("crab_id")["t"].agg(lambda s: s.max() - s.min())
    obs = obs[obs["crab_id"].isin(dur[dur >= cfg.min_track_s].index)]
    if obs.empty:
        raise ValueError("No track lasted longer than the minimum track duration.")
    obs = renumber(obs).sort_values(["frame", "crab_id"]).reset_index(drop=True)
    emit(STAGES[1], 1, 1, log=f"{n_raw} raw tracks -> {obs['crab_id'].nunique()} crabs after linking "
         f"and dropping tracks < {cfg.min_track_s} s.")

    # ---------------------------------------------------------------- 3. analyse
    check()
    emit(STAGES[2], 0, 1)
    obs, tracks, crabs = analyse(obs, cfg, cal, fps_eff)
    emit(STAGES[2], 1, 1, log=f"{len(crabs)} crabs measured, "
         f"{(crabs['flags'] != '').sum()} flagged for review.")

    # ---------------------------------------------------------------- 4. proofread
    crabs["proofread_image"] = ""
    if cfg.proofread_images:
        check()
        imgs = write_proofread_images(
            cfg.video, obs, crabs, out / "proofread",
            progress=lambda d, t: emit(STAGES[3], d, t), cancel=cancel)
        check()
        crabs["proofread_image"] = crabs["crab_id"].map(imgs).fillna("")

    # ---------------------------------------------------------------- 5. plots
    plots: list[str] = []
    if cfg.plots:
        check()
        emit(STAGES[4], 0, len(cfg.plots))
        plots = write_plots(tracks, crabs, cfg.plots, out / "plots")
        emit(STAGES[4], len(cfg.plots), len(cfg.plots))

    # ---------------------------------------------------------------- 6. overlay video
    files = ["tracks.csv", "crabs.csv", "observations.parquet", "run_config.json", "calibration.json"]
    if cfg.overlay_video:
        files.append(_write_overlay_video(cfg, obs, crabs, frames, fps_eff, out / "overlay.mp4",
                                          lambda d, t: emit(STAGES[5], d, t), check))

    # ---------------------------------------------------------------- 7. save
    emit(STAGES[6], 0, 1)
    obs.to_parquet(out / "observations.parquet", index=False)
    tracks.to_csv(out / "tracks.csv", index=False, float_format="%.4f")
    crabs.to_csv(out / "crabs.csv", index=False, float_format="%.3f")
    # full tables: the review step trims the csvs but always rebuilds them from these
    tracks.to_parquet(out / "tracks_all.parquet", index=False)
    crabs.to_parquet(out / "crabs_all.parquet", index=False)
    for stale in (REVIEW_FILE, EXCLUDED_CSV):     # a previous run's review does not apply
        (out / stale).unlink(missing_ok=True)
    cfg.save(out / "run_config.json")
    cal.save(out / "calibration.json")
    info = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "video": str(cfg.video),
        "fps": fps,
        "frame_start": frames.start,
        "frame_stop": frames.stop,
        "frame_step": step,
        "image_size": list(cal.image_size),
        "detector": detector.name,
        "n_crabs": int(len(crabs)),
        "n_flagged": int((crabs["flags"] != "").sum()),
        "processing_s": round(time.time() - t_start, 1),
        "files": files + plots + (["proofread/"] if cfg.proofread_images else []),
        "plots": plots,
    }
    (out / "results.json").write_text(json.dumps(info, indent=2))
    emit(STAGES[6], 1, 1, log=f"Saved results to {out}")
    return out


# ======================================================================== helpers
def analyse(obs: pd.DataFrame, cfg: RunConfig, cal: Calibration, fps_eff: float):
    """Headings, measurement and per-crab tables from linked observations.
    Also used by the review step after tracks are joined. Returns (obs, tracks, crabs)."""
    obs = obs.copy()
    for cid, idx in obs.groupby("crab_id").indices.items():
        obs.loc[obs.index[idx], "body_heading_deg"] = fix_heading_flips(
            obs["body_heading_deg"].to_numpy()[idx], obs["kp_front_c"].to_numpy()[idx])
    obs["candidate"] = mark_candidates(obs, cal.image_size, cfg.kp_conf_min).to_numpy()
    if cal.camera_matrix is not None:
        pp = (cal.camera_matrix[0][2], cal.camera_matrix[1][2])
    else:
        pp = (cal.image_size[0] / 2, cal.image_size[1] / 2)
    meas = measure_crabs(obs, pp, cfg.measure_k, cfg.size_flag_pct)
    tracks = build_tracks_table(obs, cfg.sample_interval_s, cfg.smooth_window_s, fps_eff)
    crabs = _crab_summary(obs, tracks).merge(meas, on="crab_id", how="left")
    return obs, tracks, crabs


def _record(frame: int, t: float, d, kps_w: np.ndarray) -> dict:
    r = {"frame": frame, "t": t, "conf": d.conf,
         "box_x1": d.box[0], "box_y1": d.box[1], "box_x2": d.box[2], "box_y2": d.box[3]}
    for j, name in enumerate(KEYPOINTS):
        r[f"kp_{name}_x"], r[f"kp_{name}_y"] = d.keypoints[j]
        r[f"kp_{name}_c"] = d.kp_conf[j]
    c = d.center
    r["cx"], r["cy"] = c
    cw = kps_w.mean(axis=0)
    r["x_mm"], r["y_mm"] = cw
    fwd = kps_w[0] - kps_w[1]
    r["body_heading_deg"] = float(bearing_deg(fwd[0], fwd[1]))
    r["width_mm"] = float(np.linalg.norm(kps_w[2] - kps_w[3]))
    r["length_mm"] = float(np.linalg.norm(kps_w[0] - kps_w[1]))
    # segmentation models: crab and back-plate outlines, for the viewer / overlay / proofread
    r["outline"] = _pack_outline(d.outline)
    r["plate_outline"] = _pack_outline(d.plate_outline)
    return r


def _pack_outline(poly) -> list[int] | None:
    """Polygon -> flat [x0, y0, x1, y1, ...] ints, simplified to ~1 px (small to store)."""
    if poly is None or len(poly) < 3:
        return None
    p = cv2.approxPolyDP(np.round(np.asarray(poly)).astype(np.int32).reshape(-1, 1, 2), 1.0, True)
    return p.reshape(-1).tolist()


def _crab_summary(obs: pd.DataFrame, tracks: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cid, g in obs.groupby("crab_id"):
        tr = tracks[tracks["crab_id"] == cid]
        dx = tr["x_m"].iloc[-1] - tr["x_m"].iloc[0]
        dy = tr["y_m"].iloc[-1] - tr["y_m"].iloc[0]
        steps = np.hypot(np.diff(tr["x_m"]), np.diff(tr["y_m"]))
        rows.append({
            "crab_id": cid,
            "first_frame": int(g["frame"].min()),
            "last_frame": int(g["frame"].max()),
            "first_time_s": float(g["t"].min()),
            "duration_s": float(g["t"].max() - g["t"].min()),
            "n_observations": len(g),
            "n_samples": len(tr),
            "path_length_m": float(steps.sum()),
            "net_displacement_m": float(np.hypot(dx, dy)),
            "net_direction_deg": float(bearing_deg(dx, dy)) if np.hypot(dx, dy) > 0 else np.nan,
            "mean_body_heading_deg": circular_mean_deg(tr["body_heading_deg"]),
            "mean_speed_m_s": float(tr["speed_m_s"].mean()) if len(tr) > 1 else np.nan,
        })
    return pd.DataFrame(rows)


def _preview(frame, dets, assigned, width=720):
    img = frame.copy()
    for i, d in enumerate(dets):
        x1, y1, x2, y2 = d.box.astype(int)
        cid = assigned.get(i)
        col = crab_color(cid) if cid else (160, 160, 160)
        if d.outline is not None:     # segmentation model: draw the masks' outlines
            cv2.polylines(img, [d.outline.astype(np.int32)], True, col, 3, cv2.LINE_AA)
            if d.plate_outline is not None:
                cv2.polylines(img, [d.plate_outline.astype(np.int32)], True, (255, 255, 255), 2, cv2.LINE_AA)
            if d.kp_conf[0] > 0:
                cv2.arrowedLine(img, tuple(d.keypoints[1].astype(int)), tuple(d.keypoints[0].astype(int)),
                                (0, 255, 0), 3, cv2.LINE_AA, tipLength=0.3)
        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 3)
        if cid:
            cv2.putText(img, f"#{cid}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 3)
    s = width / img.shape[1]
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def build_paths(obs: pd.DataFrame) -> dict:
    """crab_id -> (frames, Nx2 pixel centres), sorted by frame."""
    out = {}
    for cid, g in obs.sort_values("frame").groupby("crab_id"):
        out[int(cid)] = (g["frame"].to_numpy(), g[["cx", "cy"]].to_numpy(float))
    return out


def _write_overlay_video(cfg, obs, crabs, frames, fps_eff, path: Path, prog, check) -> str:
    return write_overlay_video(cfg.video, obs, crabs, frames, fps_eff, max(1, cfg.frame_step), path, prog, check)


def write_overlay_video(video, obs, crabs, frames, fps_eff, frame_step, path: Path, prog, check) -> str:
    """Draw the tracks on every analysed frame. Written to a temporary file first, so an
    existing video is only replaced by a complete one."""
    path = Path(path)
    tmp = path.with_name(path.stem + ".partial" + path.suffix)
    reader = FrameReader(video, fps_eff * frame_step)
    frame = reader.read(frames.start)
    if frame is None:
        return ""
    h, w = frame.shape[:2]
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps_eff, (w, h))
    paths = build_paths(obs)
    sizes = dict(zip(crabs["crab_id"], crabs["carapace_width_mm"]))
    by_frame = obs.groupby("frame")
    groups = by_frame.groups
    opt = OverlayOptions(trail_frames=int(2 * fps_eff * frame_step))
    for k, f in enumerate(frames):
        try:
            check()
        except BaseException:
            vw.release()
            reader.release()
            tmp.unlink(missing_ok=True)
            raise
        if k > 0:
            frame = reader.read(f)
            if frame is None:
                break
        rows = obs.loc[groups[f]].itertuples() if f in groups else []
        vw.write(draw_overlay(frame, rows, paths, sizes, opt, f))
        if k % 10 == 0:
            prog(k + 1, len(frames))
    vw.release()
    reader.release()
    tmp.replace(path)
    return path.name
