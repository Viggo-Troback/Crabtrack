"""Calibration data model: maps image pixels to a north-aligned ground-plane frame."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from crabtrack.geometry import rotation_matrix

FLIP_Y = np.diag([1.0, -1.0, 1.0])


@dataclass
class Calibration:
    """Pixel -> world mapping for a fixed, top-down camera.

    homography maps *undistorted* pixel coordinates to a right-handed ground frame
    in millimetres (y "up" when viewed from above). rotation_deg then rotates that
    frame so +y points north (or image-up if no north was given).
    """

    image_size: tuple[int, int]  # (width, height)
    homography: list[list[float]]
    method: str = "checkerboard"  # "checkerboard" | "manual"
    camera_matrix: list[list[float]] | None = None
    dist_coeffs: list[float] | None = None
    rotation_deg: float = 0.0
    north_set: bool = False
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.image_size = tuple(int(v) for v in self.image_size)
        if not self.north_set and self.rotation_deg == 0.0:
            self._align_to_image_up()

    # ------------------------------------------------------------------ mapping
    @property
    def H(self) -> np.ndarray:
        return np.asarray(self.homography, dtype=float)

    def undistort_points(self, px) -> np.ndarray:
        pts = np.asarray(px, dtype=np.float64).reshape(-1, 2)
        if self.camera_matrix is None:
            return pts
        K = np.asarray(self.camera_matrix, dtype=float)
        d = np.asarray(self.dist_coeffs, dtype=float)
        return cv2.undistortPoints(pts.reshape(-1, 1, 2), K, d, P=K).reshape(-1, 2)

    def _base_world_mm(self, px) -> np.ndarray:
        pts = self.undistort_points(px)
        return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), self.H).reshape(-1, 2)

    def pixel_to_world_mm(self, px) -> np.ndarray:
        """Nx2 pixel coordinates -> Nx2 north-aligned world coordinates in mm."""
        base = self._base_world_mm(px)
        return base @ rotation_matrix(self.rotation_deg).T

    def world_mm_to_pixel(self, xy) -> np.ndarray:
        """Inverse of pixel_to_world_mm (re-applies lens distortion if known)."""
        world = np.asarray(xy, dtype=float).reshape(-1, 2)
        base = world @ rotation_matrix(self.rotation_deg)
        und = cv2.perspectiveTransform(base.reshape(-1, 1, 2), np.linalg.inv(self.H)).reshape(-1, 2)
        if self.camera_matrix is None:
            return und
        K = np.asarray(self.camera_matrix, dtype=float)
        d = np.asarray(self.dist_coeffs, dtype=float)
        norm = (np.linalg.inv(K) @ np.hstack([und, np.ones((len(und), 1))]).T).T
        out, _ = cv2.projectPoints(norm, np.zeros(3), np.zeros(3), K, d)
        return out.reshape(-1, 2)

    def pixel_to_world_m(self, px) -> np.ndarray:
        return self.pixel_to_world_mm(px) / 1000.0

    def mm_per_px(self, px) -> np.ndarray:
        """Local isotropic scale (mm per pixel) at each pixel location."""
        pts = np.asarray(px, dtype=float).reshape(-1, 2)
        eps = 1.0
        o = self.pixel_to_world_mm(pts)
        ex = self.pixel_to_world_mm(pts + [eps, 0]) - o
        ey = self.pixel_to_world_mm(pts + [0, eps]) - o
        det = np.abs(ex[:, 0] * ey[:, 1] - ex[:, 1] * ey[:, 0])
        return np.sqrt(det) / eps

    # ------------------------------------------------------------------ north
    def _align_to_image_up(self):
        w, h = self.image_size
        c = np.array([[w / 2, h / 2], [w / 2, h / 2 - 100]])
        v = np.diff(self._base_world_mm(c), axis=0)[0]
        self.rotation_deg = 90.0 - float(np.degrees(np.arctan2(v[1], v[0])))
        self.north_set = False

    def set_north_from_pixels(self, tail, head):
        """Set north from two pixel points along a compass needle (tail -> head = north)."""
        v = np.diff(self._base_world_mm([tail, head]), axis=0)[0]
        self.rotation_deg = 90.0 - float(np.degrees(np.arctan2(v[1], v[0])))
        self.north_set = True

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        d = json.loads(Path(path).read_text())
        return cls(**d)


def ensure_upright(H: np.ndarray, image_size) -> np.ndarray:
    """Make the ground frame right-handed with y up (image y points down).

    A mapping that keeps the image's handedness has a positive Jacobian
    determinant; viewed with y-up that would be mirrored, so flip y.
    """
    w, h = image_size
    c = np.array([[[w / 2, h / 2]], [[w / 2 + 1, h / 2]], [[w / 2, h / 2 + 1]]], dtype=float)
    o, ex, ey = cv2.perspectiveTransform(c, H).reshape(3, 2)
    a, b = ex - o, ey - o
    if a[0] * b[1] - a[1] * b[0] > 0:
        H = FLIP_Y @ H
    return H
