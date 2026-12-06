"""Load a finished results folder (for the results page and the video viewer)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from crabtrack.pipeline.config import RunConfig
from crabtrack.pipeline.review import (ReviewState, base_tables, decorate, load_reviewed, load_state,
                                      quick_tables)
from crabtrack.pipeline.runner import build_paths


class Results:
    """A run with its saved review applied. `apply_review` shows unsaved review changes.

    obs / tracks / crabs hold every crab, excluded ones included (crabs["excluded"]).
    """

    def __init__(self, folder: str | Path):
        self.dir = Path(folder)
        self.info = json.loads((self.dir / "results.json").read_text())
        self.config = RunConfig.load(self.dir / "run_config.json")
        self.obs_raw = pd.read_parquet(self.dir / "observations.parquet")   # as detected, never changed
        self.state: ReviewState = load_state(self.dir)
        self.frames = np.arange(self.info["frame_start"], self.info["frame_stop"], self.info["frame_step"])
        self.apply_review(self.state, analyse=True)

    def apply_review(self, state: ReviewState, analyse: bool = False):
        """Rebuild obs/tracks/crabs for this review state. Changed joins are applied quickly
        (detections relabelled); analyse=True re-analyses the joined crabs (done on load and
        after saving, about 2 s)."""
        self.state = state
        joins = tuple(state.joins)
        analyse = analyse or not joins                 # without joins the run's tables are exact
        have = getattr(self, "_base_key", None)        # (joins, analysed) of the cached tables
        if have is None or have[0] != joins or (analyse and not have[1]):
            if not analyse:
                self._base = quick_tables(self.dir, self.obs_raw, state.joins)
            else:
                self._base = (load_reviewed(self.dir, state.joins)      # saved with the review
                              or base_tables(self.dir, self.obs_raw, state.joins, self.config, self.info))
            self._base_key = (joins, analyse)
        self.obs, self.tracks, crabs = self._base
        self.crabs = decorate(self.dir, crabs, state).set_index("crab_id", drop=False)
        self._groups = self.obs.groupby("frame").indices
        self.paths = build_paths(self.obs)
        self.sizes = dict(zip(self.crabs["crab_id"], self.crabs["carapace_width_mm"]))

    def reload_info(self):
        self.info = json.loads((self.dir / "results.json").read_text())

    @property
    def excluded(self) -> dict[int, str]:
        return self.state.excluded

    @property
    def video(self) -> str:
        return self.info["video"]

    @property
    def fps(self) -> float:
        return float(self.info["fps"])

    def rows_at(self, frame: int) -> pd.DataFrame:
        idx = self._groups.get(int(frame))
        return self.obs.iloc[idx] if idx is not None else self.obs.iloc[0:0]

    @staticmethod
    def is_results_dir(folder: str | Path) -> bool:
        return (Path(folder) / "results.json").exists()
