"""Checkerboard-based calibration: ground-plane homography and optional lens distortion."""

from __future__ import annotations

from typing import Iterable, Sequence

import cv2
import numpy as np

from crabtrack.calibration.model import Calibration, ensure_upright

# Inner-corner patterns tried when none is given, largest first.
_CANDIDATES = sorted(
    {(c, r) for c in range(3, 16) for r in range(3, c + 1)},
    key=lambda p: (-p[0] * p[1], -p[0]),
)


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def find_corners(
    image: np.ndarray, pattern: tuple[int, int] | None = None
) -> tuple[tuple[int, int], np.ndarray] | None:
    """Find checkerboard inner corners.

    Returns (pattern, Nx2 corners in pixels) or None. If pattern is None the
    largest detectable pattern is searched for on a downscaled copy first.
    """
    gray = _gray(image)
    if pattern is not None:
        c = _refine(gray, pattern)
        return None if c is None else (tuple(pattern), c)
    # Fast search on a downscaled copy, then full resolution (compressed video
    # frames can lose edges when downscaled). Every hit must refine at full res.
    for scale in (min(1.0, 960 / max(gray.shape)), 1.0):
        img = gray if scale == 1.0 else cv2.resize(gray, None, fx=scale, fy=scale,
                                                   interpolation=cv2.INTER_AREA)
        for cand in _CANDIDATES:
            if cv2.findChessboardCornersSB(img, cand)[0]:
                c = _refine(gray, cand)
                if c is not None:
                    return cand, c
    return None


def _refine(gray: np.ndarray, pattern) -> np.ndarray | None:
    for flags in (cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY, 0):
        ok, corners = cv2.findChessboardCornersSB(gray, tuple(pattern), flags=flags)
        if ok:
            return corners.reshape(-1, 2)
    return None


def board_points_mm(pattern: tuple[int, int], square_mm: float) -> np.ndarray:
    """Board-frame coordinates (mm) of inner corners, row-major like OpenCV."""
    cols, rows = pattern
    xs, ys = np.meshgrid(np.arange(cols), np.arange(rows))
    return np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float64) * square_mm


def calibrate_intrinsics(
    corner_sets: Sequence[np.ndarray], pattern, square_mm: float, image_size
) -> tuple[np.ndarray, np.ndarray, float]:
    """Lens calibration from several board views. Returns (K, dist, rms px)."""
    obj = board_points_mm(pattern, square_mm)
    obj3 = np.hstack([obj, np.zeros((len(obj), 1))]).astype(np.float32)
    rms, K, dist, _, _ = cv2.calibrateCamera(
        [obj3] * len(corner_sets),
        [c.reshape(-1, 1, 2).astype(np.float32) for c in corner_sets],
        tuple(image_size),
        None,
        None,
    )
    return K, dist.ravel(), float(rms)


def calibrate_from_images(
    ground_image: np.ndarray,
    square_mm: float,
    pattern: tuple[int, int] | None = None,
    extra_images: Iterable[np.ndarray] = (),
) -> Calibration:
    """Build a Calibration from a frame with the board lying on the ground.

    extra_images: further frames with the board in other positions. With at
    least 3 usable views in total, lens distortion is also estimated.
    """
    h, w = ground_image.shape[:2]
    found = find_corners(ground_image, pattern)
    if found is None:
        raise ValueError("Checkerboard not found in the ground image.")
    pattern, corners = found

    corner_sets = [corners]
    for img in extra_images:
        f = find_corners(img, pattern)
        if f is not None:
            corner_sets.append(f[1])

    K = dist = None
    meta: dict = {"pattern": list(pattern), "square_mm": square_mm, "n_views": len(corner_sets)}
    if len(corner_sets) >= 3:
        K, dist, rms = calibrate_intrinsics(corner_sets, pattern, square_mm, (w, h))
        meta["intrinsics_rms_px"] = rms
        corners = cv2.undistortPoints(corners.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)

    # Robust fit: objects lying on the board (e.g. the compass) can displace a
    # few corners, so reject outliers (> 5% of a square) with RANSAC.
    obj = board_points_mm(pattern, square_mm)
    H_raw, inl = cv2.findHomography(corners, obj, cv2.RANSAC, 0.05 * square_mm)
    if H_raw is None:
        raise ValueError("Could not fit a ground-plane homography to the board.")
    inl = inl.ravel().astype(bool)
    proj = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), H_raw).reshape(-1, 2)
    err = np.linalg.norm(proj - obj, axis=1)
    meta["n_corners"] = int(len(corners))
    meta["n_outlier_corners"] = int((~inl).sum())
    meta["homography_rms_mm"] = float(np.sqrt(np.mean(err[inl] ** 2)))
    meta["homography_max_mm"] = float(err[inl].max())
    if (~inl).mean() > 0.2:
        meta["warning"] = "Many corners rejected; check that the board is flat and unobstructed."
    H = ensure_upright(H_raw, (w, h))

    return Calibration(
        image_size=(w, h),
        homography=H.tolist(),
        method="checkerboard",
        camera_matrix=None if K is None else K.tolist(),
        dist_coeffs=None if dist is None else dist.tolist(),
        meta=meta,
    )
