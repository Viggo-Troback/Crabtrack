from pathlib import Path

import cv2
import numpy as np
import pytest

from crabtrack.calibration import Calibration, calibrate_from_images, calibrate_manual
from crabtrack.geometry import bearing_deg, wrap_deg

REF = Path(__file__).resolve().parents[1] / "docs" / "reference" / "checkerboard.png"


def synthetic_board(cols=10, rows=7, sq_px=40, angle_deg=25.0, scale=1.5, size=(1920, 1080)):
    """Checkerboard (cols x rows squares) warped by a known similarity transform."""
    margin = sq_px
    board = np.full((rows * sq_px + 2 * margin, cols * sq_px + 2 * margin), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                y, x = margin + r * sq_px, margin + c * sq_px
                board[y : y + sq_px, x : x + sq_px] = 0
    w, h = size
    centre = (board.shape[1] / 2, board.shape[0] / 2)
    M = cv2.getRotationMatrix2D(centre, angle_deg, scale)
    M[:, 2] += (w / 2 - centre[0], h / 2 - centre[1])
    canvas = cv2.warpAffine(board, M, (w, h), borderValue=200)
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR), sq_px * scale


def test_checkerboard_scale_and_orientation():
    img, sq_px_img = synthetic_board()
    cal = calibrate_from_images(img, square_mm=25.0)
    assert tuple(cal.meta["pattern"]) == (9, 6)
    expected = 25.0 / sq_px_img
    w, h = cal.image_size

    # Scale is uniform across the image for a similarity transform.
    for p in [(w / 2, h / 2), (100, 100), (w - 50, h - 50)]:
        assert cal.mm_per_px([p])[0] == pytest.approx(expected, rel=0.01)

    # Long distances, far from the board.
    a, b = cal.pixel_to_world_mm([[50, 50], [1850, 1000]])
    px = np.hypot(1800, 950)
    assert np.linalg.norm(b - a) == pytest.approx(px * expected, rel=0.01)

    # Without north: image-up is bearing 0, image-right is bearing 90 (not mirrored).
    c, up, right = cal.pixel_to_world_mm([[w / 2, h / 2], [w / 2, h / 2 - 100], [w / 2 + 100, h / 2]])
    assert bearing_deg(*(up - c)) == pytest.approx(0, abs=0.5)
    assert bearing_deg(*(right - c)) == pytest.approx(90, abs=0.5)


def test_world_to_pixel_roundtrip():
    img, _ = synthetic_board()
    cal = calibrate_from_images(img, square_mm=25.0)
    cal.set_north_from_pixels((0, 0), (30, 70))
    px = np.array([[10.0, 20.0], [960, 540], [1900, 1070]])
    np.testing.assert_allclose(cal.world_mm_to_pixel(cal.pixel_to_world_mm(px)), px, atol=1e-6)


def test_north_alignment():
    img, _ = synthetic_board()
    cal = calibrate_from_images(img, square_mm=25.0)
    w, h = cal.image_size
    cal.set_north_from_pixels((w / 2, h / 2), (w / 2 + 200, h / 2))  # north = image right
    c, up, down = cal.pixel_to_world_mm([[w / 2, h / 2], [w / 2, h / 2 - 100], [w / 2, h / 2 + 100]])
    assert bearing_deg(*(up - c)) == pytest.approx(270, abs=0.5)  # west
    assert bearing_deg(*(down - c)) == pytest.approx(90, abs=0.5)  # east


def test_manual_scale():
    cal = calibrate_manual((1920, 1080), (100, 100), (200, 100), length_mm=50)
    assert cal.mm_per_px([[960, 540]])[0] == pytest.approx(0.5)
    np.testing.assert_allclose(cal.pixel_to_world_mm([[960, 540]]), [[0, 0]], atol=1e-9)
    # image-up -> north (+y)
    np.testing.assert_allclose(cal.pixel_to_world_mm([[960, 440]]), [[0, 50]], atol=1e-9)


def test_save_load_roundtrip(tmp_path):
    cal = calibrate_manual((1920, 1080), (0, 0), (10, 0), length_mm=10)
    cal.set_north_from_pixels((0, 0), (10, 10))

    path = tmp_path / "calibration.json"
    cal.save(path)
    loaded = Calibration.load(path)
    pts = [[10, 20], [1500, 900]]
    np.testing.assert_allclose(loaded.pixel_to_world_mm(pts), cal.pixel_to_world_mm(pts))
    assert loaded.north_set


def test_angle_helpers():
    assert bearing_deg(0, 1) == pytest.approx(0)
    assert bearing_deg(1, 0) == pytest.approx(90)
    assert bearing_deg(-1, 0) == pytest.approx(270)
    assert wrap_deg(350 - 10) == pytest.approx(-20)
    assert wrap_deg(10 - 350) == pytest.approx(20)


@pytest.mark.skipif(not REF.exists(), reason="reference image missing")
def test_reference_checkerboard_frame():
    img = cv2.imread(str(REF))
    cal = calibrate_from_images(img, square_mm=25.0)  # square size only affects units
    assert cal.meta["homography_rms_mm"] < 0.5
