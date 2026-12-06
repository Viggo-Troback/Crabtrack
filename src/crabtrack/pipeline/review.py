"""Review: proofread the run's crabs, reversibly.

Three kinds of decision, all stored in review.json and all undoable:
  - exclude: drop a crab from the final data (one by one, or all with a given flag)
  - not a crab: a false detection; an exclusion with reason NOT_CRAB (kept apart in the UI)
  - join:    two tracks are the same crab: the tracker lost it in between, or a partly
             obscured crab was segmented as two pieces. The later track is merged into the
             earlier one and the crab is re-analysed as a whole. In frames where both pieces
             were detected they become one detection (see merge_pieces); those frames are
             never used for measuring, as the crab is not fully visible there.
  - checked: the crab was proofread; its flags are cleared (and remembered) so the
             remaining flags show what is still to check

Nothing the run produced is ever changed: observations.parquet (every detection) and the
full tables tracks_all.parquet / crabs_all.parquet stay as they are. Saving a review
rebuilds the final outputs from them:

    crabs.csv, tracks.csv     kept crabs, joins applied, checked flags cleared
    excluded_crabs.csv        the excluded crabs, with the reason
    proofread/                images redone for crabs whose measurement frame changed
    plots/, results.json      redrawn / updated
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from crabtrack.export.plots import write_plots

REVIEW_FILE = "review.json"
EXCLUDED_CSV = "excluded_crabs.csv"
NOT_CRAB = "not a crab"
# with joins: the re-analysed tables, written on save so a reviewed run opens without re-analysis
REVIEWED = {"obs": "review_obs.parquet", "tracks": "review_tracks.parquet", "crabs": "review_crabs.parquet"}


def load_reviewed(folder: Path, joins) -> tuple | None:
    """The saved re-analysed (obs, tracks, crabs) if they were made for these joins."""
    folder = Path(folder)
    try:
        saved = json.loads((folder / REVIEW_FILE).read_text()).get("analysed_joins")
    except (OSError, ValueError):
        return None
    if not joins or saved != [list(j) for j in joins] or not all((folder / f).exists() for f in REVIEWED.values()):
        return None
    return tuple(pd.read_parquet(folder / REVIEWED[k]) for k in ("obs", "tracks", "crabs"))


@dataclass
class ReviewState:
    excluded: dict[int, str] = field(default_factory=dict)        # crab_id -> reason
    joins: list[tuple[int, int]] = field(default_factory=list)    # (kept id, merged id), in order
    checked: dict[int, str] = field(default_factory=dict)         # crab_id -> flags it had
    proof_frames: dict[int, int] = field(default_factory=dict)    # images redone: crab_id -> frame

    def copy(self) -> "ReviewState":
        return ReviewState(dict(self.excluded), list(self.joins), dict(self.checked), dict(self.proof_frames))

    def same_decisions(self, other: "ReviewState") -> bool:
        return (self.excluded, self.joins, self.checked) == (other.excluded, other.joins, other.checked)


# ----------------------------------------------------------------------------- loading
def load_state(folder: Path) -> ReviewState:
    p = Path(folder) / REVIEW_FILE
    if not p.exists():
        return ReviewState()
    d = json.loads(p.read_text())
    return ReviewState(
        excluded={int(k): str(v) for k, v in d.get("excluded", {}).items()},
        joins=[(int(a), int(b)) for a, b in d.get("joins", [])],
        checked={int(k): str(v) for k, v in d.get("checked", {}).items()},
        proof_frames={int(k): int(v) for k, v in d.get("proof_frames", {}).items()},
    )


def load_full_tables(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(tracks, crabs) as the run produced them: every crab, no review applied."""
    folder = Path(folder)
    if (folder / "crabs_all.parquet").exists():
        return pd.read_parquet(folder / "tracks_all.parquet"), pd.read_parquet(folder / "crabs_all.parquet")
    # runs made before review existed: the csvs are still complete
    tracks = pd.read_csv(folder / "tracks.csv")
    crabs = pd.read_csv(folder / "crabs.csv", dtype={"flags": str, "proofread_image": str})
    return tracks, crabs


# ----------------------------------------------------------------------------- joins
def join_map(joins: list[tuple[int, int]]) -> dict[int, int]:
    """merged id -> the id it ends up in (follows chains: c into b, b into a -> c into a)."""
    parent = {b: a for a, b in joins}

    def root(x):
        seen = set()
        while x in parent and x not in seen:
            seen.add(x)
            x = parent[x]
        return x

    return {b: root(b) for b in parent}


def apply_joins(obs: pd.DataFrame, joins) -> pd.DataFrame:
    if not joins:
        return obs
    out = obs.copy()
    m = join_map(joins)
    out["crab_id"] = out["crab_id"].map(lambda c: m.get(int(c), int(c)))
    return merge_pieces(out)


def merge_pieces(obs: pd.DataFrame) -> pd.DataFrame:
    """One detection per crab and frame. Where a joined crab has several (pieces of a partly
    obscured crab): box around all pieces, centre and position weighted by box area,
    keypoints and heading from the piece with the most confident back plate, both outlines
    kept for display, and no size (keypoint confidence 0: never a measurement frame)."""
    dup = obs.duplicated(["crab_id", "frame"], keep=False)
    if not dup.any():
        return obs
    from crabtrack.export.overlay import join_outlines

    merged = []
    for _, g in obs[dup].groupby(["crab_id", "frame"]):
        area = ((g["box_x2"] - g["box_x1"]) * (g["box_y2"] - g["box_y1"])).clip(lower=1).to_numpy()
        plate = g[["kp_left_c", "kp_right_c"]].min(axis=1).to_numpy()
        r = g.iloc[int(np.argmax(plate + 1e-6 * area))].copy()
        r["box_x1"], r["box_y1"] = g["box_x1"].min(), g["box_y1"].min()
        r["box_x2"], r["box_y2"] = g["box_x2"].max(), g["box_y2"].max()
        for c in ("cx", "cy", "x_mm", "y_mm"):
            if c in g:
                r[c] = float(np.average(g[c], weights=area))
        r["conf"] = g["conf"].max()
        for k in ("front", "rear", "left", "right"):
            r[f"kp_{k}_c"] = 0.0
        for c in ("width_mm", "length_mm"):
            if c in g:
                r[c] = np.nan
        for c in ("outline", "plate_outline"):
            if c in g:
                r[c] = join_outlines(g[c])
        merged.append(r)
    out = pd.concat([obs[~dup], pd.DataFrame(merged)])
    return out.sort_values(["frame", "crab_id"]).reset_index(drop=True)


def join_problem(obs: pd.DataFrame, a: int, b: int) -> str | None:
    """Why crabs a and b cannot be joined, or None. Crabs seen in the same frame can be
    joined: a partly obscured crab is often segmented as two pieces."""
    if a == b:
        return "That is the same crab."
    return None


# ----------------------------------------------------------------------------- tables
def base_tables(folder: Path, obs_raw: pd.DataFrame, joins, cfg, info: dict):
    """(obs, tracks, crabs) with the joins applied. Without joins: the run's own tables;
    with joins the crabs are re-analysed (about 2 s for a few hundred crabs)."""
    folder = Path(folder)
    if not joins:
        tracks, crabs = load_full_tables(folder)
        return obs_raw, tracks, crabs
    from crabtrack.calibration.model import Calibration
    from crabtrack.pipeline.runner import analyse   # runner imports this module

    cal = Calibration.load(folder / "calibration.json")
    return analyse(apply_joins(obs_raw, joins), cfg, cal, info["fps"] / max(1, info["frame_step"]))


def quick_tables(folder: Path, obs_raw: pd.DataFrame, joins):
    """Like base_tables, but joins only relabel the detections (fast, for the viewer while
    reviewing). The joined crab keeps the earlier track's numbers until the review is saved;
    crabs["pending"] marks those."""
    tracks, crabs = load_full_tables(folder)
    m = join_map(joins)
    crabs = crabs[~crabs["crab_id"].astype(int).isin(m)].copy()
    crabs["pending"] = crabs["crab_id"].astype(int).isin(set(m.values()))
    tracks = tracks[~tracks["crab_id"].astype(int).isin(m)]
    return apply_joins(obs_raw, joins), tracks, crabs


def decorate(folder: Path, crabs: pd.DataFrame, state: ReviewState) -> pd.DataFrame:
    """Add the review columns: flags (still to check), cleared_flags, checked, excluded,
    excluded_reason, proofread_image. Cheap: no re-analysis."""
    folder = Path(folder)
    crabs = crabs.copy()
    if "pending" not in crabs:
        crabs["pending"] = False
    ids = crabs["crab_id"].astype(int)
    crabs["flags"] = crabs["flags"].fillna("").astype(str)
    # proofread image per crab (file name does not depend on the frame)
    names = ids.map(lambda c: f"proofread/crab_{c:04d}.jpg")
    crabs["proofread_image"] = [n if (folder / n).exists() else "" for n in names]
    # checked: remember what was cleared, show only what is left to check
    crabs["checked"] = ids.isin(state.checked)
    crabs["cleared_flags"] = ids.map(lambda c: state.checked.get(c, "")).fillna("")
    crabs.loc[crabs["checked"], "flags"] = ""
    crabs["excluded"] = ids.isin(state.excluded)
    crabs["excluded_reason"] = ids.map(lambda c: state.excluded.get(c, "")).fillna("")
    return crabs


def build_tables(folder: Path, obs_raw: pd.DataFrame, state: ReviewState, cfg, info: dict):
    """(obs, tracks, crabs) with the whole review applied (excluded crabs included)."""
    obs, tracks, crabs = base_tables(folder, obs_raw, state.joins, cfg, info)
    return obs, tracks, decorate(folder, crabs, state)


# ----------------------------------------------------------------------------- overlay video
def rewrite_overlay(folder: Path, cfg, progress=None, check=lambda: None) -> str:
    """Replace overlay.mp4 with one showing the saved review: joins applied, excluded crabs
    and false detections left out. Decodes the whole video (minutes for long ones)."""
    from crabtrack.pipeline.runner import write_overlay_video   # runner imports this module

    folder = Path(folder)
    info = json.loads((folder / "results.json").read_text())
    state = load_state(folder)
    obs_raw = pd.read_parquet(folder / "observations.parquet")
    base = load_reviewed(folder, state.joins) or base_tables(folder, obs_raw, state.joins, cfg, info)
    obs, _, crabs = base
    keep = ~crabs["crab_id"].astype(int).isin(state.excluded)
    crabs = crabs[keep]
    obs = obs[obs["crab_id"].astype(int).isin(crabs["crab_id"].astype(int))].reset_index(drop=True)
    step = max(1, int(info["frame_step"]))
    frames = range(int(info["frame_start"]), int(info["frame_stop"]), step)
    name = write_overlay_video(info["video"], obs, crabs, frames, info["fps"] / step, step,
                               folder / "overlay.mp4", progress or (lambda d, t: None), check)
    info = json.loads((folder / "results.json").read_text())
    if name and name not in info.get("files", []):
        info.setdefault("files", []).append(name)
    info["overlay_reviewed"] = datetime.now().isoformat(timespec="seconds")
    (folder / "results.json").write_text(json.dumps(info, indent=2))
    return name


# ----------------------------------------------------------------------------- saving
def save_review(folder: Path, state: ReviewState, cfg, obs_raw: pd.DataFrame | None = None,
                progress=None) -> dict:
    """Write the reviewed outputs. Updates state.proof_frames. Returns the new results.json."""
    folder = Path(folder)
    info = json.loads((folder / "results.json").read_text())
    if obs_raw is None:
        obs_raw = pd.read_parquet(folder / "observations.parquet")
    full_tracks, full_crabs = load_full_tables(folder)
    if not (folder / "crabs_all.parquet").exists():      # keep the run's full data before trimming csvs
        full_tracks.to_parquet(folder / "tracks_all.parquet", index=False)
        full_crabs.to_parquet(folder / "crabs_all.parquet", index=False)

    obs, tracks, base_crabs = base_tables(folder, obs_raw, state.joins, cfg, info)
    crabs = decorate(folder, base_crabs, state)
    for k, df in (("obs", obs), ("tracks", tracks), ("crabs", base_crabs)):
        if state.joins:
            df.to_parquet(folder / REVIEWED[k], index=False)
        elif (folder / REVIEWED[k]).exists():
            (folder / REVIEWED[k]).unlink()

    # proofread images: redo those whose measurement frame differs from what the image shows
    if cfg.proofread_images:
        shown = dict(zip(full_crabs["crab_id"].astype(int), full_crabs["measure_frame"].astype(int)))
        shown.update(state.proof_frames)
        redo = crabs[[shown.get(int(c)) != int(f) for c, f in zip(crabs["crab_id"], crabs["measure_frame"])]]
        if len(redo):
            from crabtrack.export.proofread import write_proofread_images

            done = write_proofread_images(info["video"], obs, redo, folder / "proofread", progress=progress)
            for cid in done:
                state.proof_frames[int(cid)] = int(redo.loc[redo["crab_id"] == cid, "measure_frame"].iloc[0])
            crabs.loc[crabs["crab_id"].isin(list(done)), "proofread_image"] = \
                crabs["crab_id"].map(lambda c: done.get(int(c), ""))

    out = crabs["excluded"]
    crabs = crabs.drop(columns=["pending"])
    kept = crabs[~out].drop(columns=["excluded", "excluded_reason"])
    gone = crabs[out].drop(columns=["excluded"])
    kept_tracks = tracks[tracks["crab_id"].astype(int).isin(kept["crab_id"].astype(int))]
    kept.to_csv(folder / "crabs.csv", index=False, float_format="%.3f")
    kept_tracks.to_csv(folder / "tracks.csv", index=False, float_format="%.4f")
    if len(gone):
        cols = ["crab_id", "excluded_reason"] + [c for c in gone.columns if c not in ("crab_id", "excluded_reason")]
        gone[cols].to_csv(folder / EXCLUDED_CSV, index=False, float_format="%.3f")
    elif (folder / EXCLUDED_CSV).exists():
        (folder / EXCLUDED_CSV).unlink()

    plots = list(getattr(cfg, "plots", []) or [])
    new_plots = write_plots(kept_tracks, kept, plots, folder / "plots") if plots and len(kept) else []
    (folder / REVIEW_FILE).write_text(json.dumps({
        "saved": datetime.now().isoformat(timespec="seconds"),
        "excluded": {str(k): v for k, v in sorted(state.excluded.items())},
        "joins": [list(j) for j in state.joins],
        "checked": {str(k): v for k, v in sorted(state.checked.items())},
        "proof_frames": {str(k): v for k, v in sorted(state.proof_frames.items())},
        "analysed_joins": [list(j) for j in state.joins],
    }, indent=2))

    info["n_crabs"] = int(len(kept))
    info["n_flagged"] = int((kept["flags"] != "").sum())
    info["n_excluded"] = int(len(gone))
    info["n_not_crabs"] = int((gone["excluded_reason"] == NOT_CRAB).sum()) if len(gone) else 0
    info["n_joins"] = len(state.joins)
    info["n_checked"] = int(kept["checked"].sum())
    info["plots"] = new_plots
    files = [f for f in info.get("files", []) if not f.startswith("plots/") and f != EXCLUDED_CSV]
    info["files"] = files + new_plots + ([EXCLUDED_CSV] if len(gone) else [])
    info["reviewed"] = datetime.now().isoformat(timespec="seconds")
    (folder / "results.json").write_text(json.dumps(info, indent=2))
    return info
