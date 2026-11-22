"""Small angle helpers shared across the pipeline.

Conventions
-----------
World frame: x = east, y = north (after north alignment), units in mm or m.
Bearings are compass style: 0 deg = north, 90 deg = east, clockwise, in [0, 360).
"""

from __future__ import annotations

import numpy as np


def bearing_deg(dx, dy):
    """Compass bearing of a world-frame vector (0 = +y/north, clockwise)."""
    return np.degrees(np.arctan2(dx, dy)) % 360.0


def wrap_deg(angle):
    """Wrap an angle difference to [-180, 180)."""
    return (np.asarray(angle) + 180.0) % 360.0 - 180.0


def rotation_matrix(deg: float) -> np.ndarray:
    """2x2 counter-clockwise rotation matrix."""
    r = np.radians(deg)
    c, s = np.cos(r), np.sin(r)
    return np.array([[c, -s], [s, c]])
