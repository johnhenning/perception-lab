"""Planar scan coordinates and sensor-frame clearance in metres."""

from collections.abc import Iterable
from math import isfinite

Point = tuple[float, float]
Pose = tuple[float, float, float]


def clearance(points: Iterable[Point], half_width: float) -> float | None:
    """Find the nearest forward hit within the inclusive lateral bounds."""
    if not isfinite(half_width) or half_width <= 0:
        raise ValueError("Invalid half width")
    nearest = None
    for x, y in points:
        if not (isfinite(x) and isfinite(y)):
            raise ValueError("Nonfinite point")
        if x >= 0 and abs(y) <= half_width and (nearest is None or x < nearest):
            nearest = x
    return nearest
