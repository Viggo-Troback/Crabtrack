"""Offline joining of track fragments (a crab lost for a moment gets a new ID otherwise)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def stitch_tracks(obs: pd.DataFrame, max_gap_frames: int, max_dist_mm: float) -> pd.DataFrame:
    """Merge track B into track A when B starts shortly after A ends, close to where A ended.

    obs needs columns crab_id, frame, x_mm, y_mm. Returns a copy with merged crab_id.
    Greedy, smallest gap first; each track end/start is used at most once.
    """
    if obs.empty:
        return obs
    g = obs.sort_values("frame").groupby("crab_id")
    first = g.head(1).set_index("crab_id")
    last = g.tail(1).set_index("crab_id")

    cands = []
    for a in last.index:
        fa, pa = last.at[a, "frame"], last.loc[a, ["x_mm", "y_mm"]].to_numpy(float)
        for b in first.index:
            if a == b:
                continue
            gap = first.at[b, "frame"] - fa
            if 0 < gap <= max_gap_frames:
                d = np.linalg.norm(first.loc[b, ["x_mm", "y_mm"]].to_numpy(float) - pa)
                if d <= max_dist_mm:
                    cands.append((gap, d, a, b))
    cands.sort()

    parent: dict[int, int] = {}
    used_end, used_start = set(), set()
    for _, _, a, b in cands:
        if a in used_end or b in used_start:
            continue
        used_end.add(a)
        used_start.add(b)
        parent[b] = a

    def root(i):
        while i in parent:
            i = parent[i]
        return i

    out = obs.copy()
    out["crab_id"] = out["crab_id"].map(lambda i: root(i))
    return out


def renumber(obs: pd.DataFrame) -> pd.DataFrame:
    """Consecutive IDs 1..N in order of first appearance."""
    order = obs.sort_values("frame").drop_duplicates("crab_id")["crab_id"].tolist()
    mapping = {old: i + 1 for i, old in enumerate(order)}
    out = obs.copy()
    out["crab_id"] = out["crab_id"].map(mapping)
    return out
