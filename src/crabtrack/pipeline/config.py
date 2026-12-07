"""All user-facing run settings in one serialisable object."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from crabtrack.export.plots import PLOTS
from crabtrack.tracking.kalman import TrackerParams

# The trained YOLO-seg model shipped with the repo (project root).
DEFAULT_WEIGHTS = Path(__file__).resolve().parents[3] / "best.pt"


def default_weights() -> str:
    """Path of the bundled model, or "" if it is not there (e.g. a non-editable install)."""
    return str(DEFAULT_WEIGHTS) if DEFAULT_WEIGHTS.is_file() else ""


@dataclass
class RunConfig:
    video: str = ""
    output_dir: str = ""
    calibration_frame: int = 0

    # video range
    start_s: float = 0.0
    end_s: float = 0.0              # 0 = until the end
    frame_step: int = 1             # process every Nth frame

    # detection
    detector: str = "yolo"          # "yolo" (trained model) | "color" (baseline, tests only)
    weights: str = field(default_factory=default_weights)
    det_conf: float = 0.35

    # tracking
    tracker: TrackerParams = field(default_factory=TrackerParams)
    stitch_gap_s: float = 1.0
    stitch_dist_mm: float = 60.0
    min_track_s: float = 1.0

    # analysis
    sample_interval_s: float = 0.5
    smooth_window_s: float = 0.5
    kp_conf_min: float = 0.5
    measure_k: int = 5
    size_flag_pct: float = 10.0

    # outputs
    proofread_images: bool = True
    overlay_video: bool = False
    plots: list[str] = field(default_factory=lambda: list(PLOTS))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        d = dict(d)
        tp = d.pop("tracker", {}) or {}
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        tracker = TrackerParams(**{k: v for k, v in tp.items() if k in TrackerParams.__dataclass_fields__})
        return cls(tracker=tracker, **known)

    def save(self, path: str | Path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "RunConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))
