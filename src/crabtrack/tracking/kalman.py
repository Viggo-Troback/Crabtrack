"""Multi-object tracker: constant-velocity Kalman filter + Hungarian assignment.

Works in world coordinates (mm) so the gate is a physical distance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class TrackerParams:
    process_noise: float = 300.0    # acceleration noise, mm/s^2 (higher = more agile crabs)
    measurement_noise: float = 3.0  # position noise of a detection, mm
    gate_mm: float = 40.0           # max distance between prediction and detection
    max_missed: int = 10            # processed frames a track may go undetected
    min_hits: int = 3               # detections before a track is confirmed


@dataclass
class _Track:
    id: int
    x: np.ndarray                   # state [x, y, vx, vy]
    P: np.ndarray
    hits: int = 1
    missed: int = 0
    obs: list = field(default_factory=list)  # (frame, det_index)


class KalmanTracker:
    def __init__(self, params: TrackerParams, dt: float):
        self.p, self.dt = params, dt
        self.F = np.eye(4)
        self.F[0, 2] = self.F[1, 3] = dt
        q = params.process_noise ** 2
        g = np.array([[dt**2 / 2, 0], [0, dt**2 / 2], [dt, 0], [0, dt]])
        self.Q = g @ g.T * q
        self.Hm = np.eye(2, 4)
        self.R = np.eye(2) * params.measurement_noise ** 2
        self.tracks: list[_Track] = []
        self.finished: list[_Track] = []
        self._next_id = 1

    def update(self, frame: int, positions_mm: np.ndarray) -> dict[int, int]:
        """Feed one frame of detections (Nx2 mm). Returns {det_index: track_id} for confirmed tracks."""
        for t in self.tracks:  # predict
            t.x = self.F @ t.x
            t.P = self.F @ t.P @ self.F.T + self.Q

        n_t, n_d = len(self.tracks), len(positions_mm)
        matches: list[tuple[int, int]] = []
        if n_t and n_d:
            pred = np.array([t.x[:2] for t in self.tracks])
            cost = np.linalg.norm(pred[:, None] - positions_mm[None], axis=2)
            ri, ci = linear_sum_assignment(np.where(cost > self.p.gate_mm, 1e9, cost))
            matches = [(r, c) for r, c in zip(ri, ci) if cost[r, c] <= self.p.gate_mm]
        mt = {r for r, _ in matches}
        md = {c for _, c in matches}

        assigned: dict[int, int] = {}
        for r, c in matches:  # correct
            t = self.tracks[r]
            z = positions_mm[c]
            S = self.Hm @ t.P @ self.Hm.T + self.R
            K = t.P @ self.Hm.T @ np.linalg.inv(S)
            t.x = t.x + K @ (z - self.Hm @ t.x)
            t.P = (np.eye(4) - K @ self.Hm) @ t.P
            t.hits += 1
            t.missed = 0
            t.obs.append((frame, c))
            if t.hits >= self.p.min_hits:
                assigned[c] = t.id

        alive = []
        for i, t in enumerate(self.tracks):
            if i not in mt:
                t.missed += 1
            (alive if t.missed <= self.p.max_missed else self.finished).append(t)
        self.tracks = alive

        for c in range(n_d):  # new tentative tracks
            if c not in md:
                x = np.array([*positions_mm[c], 0.0, 0.0])
                P = np.diag([self.p.measurement_noise**2] * 2 + [100.0**2] * 2)
                self.tracks.append(_Track(self._next_id, x, P, obs=[(frame, c)]))
                self._next_id += 1

        return assigned

    @property
    def n_active(self) -> int:
        return sum(1 for t in self.tracks if t.hits >= self.p.min_hits and t.missed == 0)

    def all_tracks(self) -> list[_Track]:
        """All confirmed tracks (finished + still alive)."""
        return [t for t in self.finished + self.tracks if t.hits >= self.p.min_hits]
