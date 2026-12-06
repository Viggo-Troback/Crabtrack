import json

import cv2
import numpy as np
import pandas as pd
import pytest

from crabtrack.analysis.trajectory import fix_heading_flips, sample_track
from crabtrack.calibration import calibrate_manual
from crabtrack.pipeline.config import RunConfig
from crabtrack.pipeline.results import Results
from crabtrack.pipeline.runner import Cancelled, run_pipeline
from crabtrack.tracking.kalman import KalmanTracker, TrackerParams
from crabtrack.tracking.stitch import renumber, stitch_tracks


def test_tracker_keeps_ids_through_crossing_and_gap():
    tr = KalmanTracker(TrackerParams(gate_mm=20, max_missed=3, min_hits=2), dt=0.04)
    for f in range(60):
        a = np.array([f * 2.0, 0.0])            # moving right
        b = np.array([120 - f * 2.0, 6.0])      # moving left, passes 6 mm from a
        pts = [a, b] if not (30 <= f < 32) else [b]   # a missed for 2 frames
        tr.update(f, np.array(pts))
    tracks = tr.all_tracks()
    assert len(tracks) == 2
    for t in tracks:
        assert len(t.obs) >= 55


def test_stitch_joins_fragments():
    rows = [dict(crab_id=1, frame=f, x_mm=f * 1.0, y_mm=0) for f in range(10)]
    rows += [dict(crab_id=5, frame=f, x_mm=f * 1.0, y_mm=0) for f in range(15, 25)]
    rows += [dict(crab_id=9, frame=f, x_mm=500, y_mm=500) for f in range(15, 25)]  # far away
    out = renumber(stitch_tracks(pd.DataFrame(rows), max_gap_frames=10, max_dist_mm=20))
    assert sorted(out["crab_id"].unique()) == [1, 2]
    assert (out[out.x_mm < 100]["crab_id"] == 1).all()


def test_heading_flip_fix():
    h = np.array([90, 92, 272, 91, 93.0])
    conf = np.array([1, 1, 0.1, 1, 1.0])
    np.testing.assert_allclose(fix_heading_flips(h, conf), [90, 92, 92, 91, 93])


def test_sample_track_direction_and_speed():
    t = np.arange(0, 4.01, 0.04)
    g = pd.DataFrame({"t": t, "frame": np.arange(len(t)), "x_mm": 0 * t, "y_mm": 100 * t,
                      "body_heading_deg": 90.0, "conf": 1.0})
    s = sample_track(g, interval_s=0.5, smooth_s=0.2, fps_eff=25)
    assert np.nanmedian(s["travel_dir_deg"]) == pytest.approx(0, abs=1)   # moving north
    assert np.nanmedian(s["speed_m_s"]) == pytest.approx(0.1, rel=0.02)
    assert s["rel_y_m"].iloc[-1] == pytest.approx(0.4, rel=0.02)


def test_config_roundtrip(tmp_path):
    c = RunConfig(video="v.mp4", frame_step=3, tracker=TrackerParams(gate_mm=55), plots=["trajectories"])
    c.save(tmp_path / "c.json")
    d = RunConfig.load(tmp_path / "c.json")
    assert d == c
    # unknown keys from future versions are ignored
    raw = json.loads((tmp_path / "c.json").read_text())
    raw["new_option"] = 1
    assert RunConfig.from_dict(raw).frame_step == 3


def _synthetic_video(path, n=50, size=(640, 480)):
    """Two cartoon crabs (dark carapace, red legs ring) walking across grey ground."""
    w, h = size
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
    for f in range(n):
        img = np.full((h, w, 3), 150, np.uint8)
        for (x0, y0, vx, vy) in [(100, 150, 4, 1), (500, 350, -4, -1)]:
            c = (int(x0 + vx * f), int(y0 + vy * f))
            for a in range(0, 360, 30):   # legs
                e = (int(c[0] + 38 * np.cos(np.radians(a))), int(c[1] + 38 * np.sin(np.radians(a))))
                cv2.line(img, c, e, (40, 40, 200), 6)
            cv2.ellipse(img, (c[0], c[1] - 14), (16, 10), 0, 0, 360, (40, 40, 210), -1)  # claws (front)
            cv2.ellipse(img, c, (22, 16), 0, 0, 360, (45, 30, 35), -1)                 # carapace
        vw.write(img)
    vw.release()


@pytest.fixture(scope="module")
def demo_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("run")
    video = d / "v.mp4"
    _synthetic_video(video)
    cal = calibrate_manual((640, 480), (0, 0), (100, 0), length_mm=50)
    cfg = RunConfig(video=str(video), output_dir=str(d / "out"), min_track_s=0.5, overlay_video=True,
                    detector="color",
                    plots=["trajectories", "size_histogram"])
    stages = []
    out = run_pipeline(cfg, cal, progress=lambda s, *_: stages.append(s))
    return out, stages


def test_pipeline_end_to_end(demo_run):
    out, stages = demo_run
    assert stages[0] == "Detecting and tracking" and stages[-1] == "Saving"
    res = Results(out)
    assert res.info["n_crabs"] == 2
    for f in ["tracks.csv", "crabs.csv", "observations.parquet", "overlay.mp4",
              "plots/trajectories.png", "proofread/crab_0001.jpg"]:
        assert (out / f).exists(), f
    c = res.crabs
    # carapace 44 px wide at 0.5 mm/px ~= 22 mm
    assert c["carapace_width_mm"].between(17, 27).all()
    # crab 1 walks right (east, ~90 deg), crab 2 left (west, ~270 deg)
    dirs = sorted(c["net_direction_deg"].round())
    assert abs(dirs[0] - 104) < 15 and abs(dirs[1] - 284) < 15
    assert len(res.rows_at(res.frames[10])) == 2


def test_pipeline_cancel(tmp_path):
    video = tmp_path / "v.mp4"
    _synthetic_video(video, n=20)
    import threading
    ev = threading.Event()
    ev.set()
    cfg = RunConfig(video=str(video), output_dir=str(tmp_path / "out"), detector="color")
    with pytest.raises(Cancelled):
        run_pipeline(cfg, calibrate_manual((640, 480), (0, 0), (10, 0), 5), cancel=ev)


def test_review_exclude_check_join_and_restore(demo_run):
    from crabtrack.pipeline.review import ReviewState, join_problem, save_review

    out, _ = demo_run
    res = Results(out)
    cfg = res.config
    st = ReviewState(excluded={1: "manual"})
    info = save_review(out, st, cfg)
    assert info["n_crabs"] == 1 and info["n_excluded"] == 1
    assert pd.read_csv(out / "crabs.csv")["crab_id"].tolist() == [2]
    assert set(pd.read_csv(out / "tracks.csv")["crab_id"]) == {2}
    assert pd.read_csv(out / "excluded_crabs.csv")["excluded_reason"].tolist() == ["manual"]
    res = Results(out)
    assert res.excluded == {1: "manual"} and len(res.crabs) == 2   # excluded crab kept in the full data

    # checked: flags cleared but remembered
    st = ReviewState(checked={2: "size_unstable"})
    save_review(out, st, cfg)
    c = pd.read_csv(out / "crabs.csv", dtype={"flags": str, "cleared_flags": str}).fillna("")
    assert c.loc[c.crab_id == 2, "checked"].item() and c.loc[c.crab_id == 2, "flags"].item() == ""

    assert join_problem(res.obs, 1, 1) is not None
    assert join_problem(res.obs, 1, 2) is None      # same frames allowed: pieces of an obscured crab

    from crabtrack.pipeline.review import NOT_CRAB, load_reviewed

    info = save_review(out, ReviewState(excluded={2: NOT_CRAB}), cfg)
    assert info["n_not_crabs"] == 1 and pd.read_csv(out / "crabs.csv")["crab_id"].tolist() == [1]
    assert set(pd.read_csv(out / "tracks.csv")["crab_id"]) == {1}

    save_review(out, ReviewState(joins=[(1, 2)]), cfg)             # re-analysed tables are stored
    assert load_reviewed(out, [(1, 2)]) is not None and load_reviewed(out, [(2, 1)]) is None
    assert Results(out).crabs["crab_id"].tolist() == [1]

    info = save_review(out, ReviewState(), cfg)                    # undo everything
    assert info["n_crabs"] == 2 and info["n_excluded"] == 0 and info["n_checked"] == 0
    assert not (out / "excluded_crabs.csv").exists()
    assert sorted(pd.read_csv(out / "crabs.csv")["crab_id"]) == [1, 2]


def test_join_merges_tracks(demo_run):
    from crabtrack.pipeline.review import ReviewState, apply_joins, join_map

    assert join_map([(1, 5), (5, 9)]) == {5: 1, 9: 1}              # chains resolve to the first id
    out, _ = demo_run
    res = Results(out)
    early = res.obs[res.obs.frame < 20].copy()
    late = res.obs[(res.obs.frame >= 30) & (res.obs.crab_id == 1)].copy()
    late["crab_id"] = 7                                            # pretend the tracker lost crab 1
    obs = pd.concat([early[early.crab_id == 1], late])
    joined = apply_joins(obs, [(1, 7)])
    assert set(joined.crab_id) == {1} and len(joined) == len(obs)
    res.apply_review(ReviewState())                                # no joins: the run's own tables
    assert len(res.crabs) == 2

    # pieces in the same frame become one detection, never measured, both outlines kept
    from crabtrack.export.overlay import join_outlines, unpack_outline

    sq = lambda x: [x, 0, x + 5, 0, x + 5, 5, x, 5]
    two = res.obs[res.obs.frame == res.obs.frame.min()].copy()
    assert len(two) == 2
    two["outline"] = [sq(0), sq(20)]
    m = apply_joins(two, [(1, 2)])
    assert len(m) == 1 and m.crab_id.item() == 1
    assert m.box_x1.item() == two.box_x1.min() and m.box_x2.item() == two.box_x2.max()
    assert m[["kp_left_c", "kp_right_c"]].to_numpy().max() == 0
    assert len(unpack_outline(m.outline.item())) == 2
    assert join_outlines([None, sq(0)]) == sq(0)
    res.apply_review(ReviewState(joins=[(1, 2)]))                  # full re-analysis runs
    assert list(res.crabs.crab_id) == [1] and not res.obs.duplicated(["crab_id", "frame"]).any()


def test_frame_reader_is_frame_accurate(tmp_path):
    from crabtrack.io import FrameReader

    path = tmp_path / "count.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48))
    for f in range(120):                       # every frame different
        vw.write(np.full((48, 64, 3), 2 * f, np.uint8))
    vw.release()
    cap = cv2.VideoCapture(str(path))         # reference: plain sequential decode
    ref = [cap.read()[1] for _ in range(120)]
    r = FrameReader(path)
    for f in [5, 100, 3, 60, 61, 119, 0, 80]:
        assert np.array_equal(r.read(f), ref[f]), f
