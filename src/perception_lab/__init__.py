"""Planar scan geometry."""

from collections.abc import Iterable
from math import isfinite

from .occupancy import OccupancyGrid
from .tracking import Cluster, ScanTracker, Segmenter, Track

__all__ = ["Cluster", "OccupancyGrid", "ScanTracker", "Segmenter", "Track", "clearance"]


def clearance(points: Iterable[tuple[float, float]], half_width: float) -> float | None:
    if not isfinite(half_width) or half_width <= 0:
        raise ValueError("Invalid half width")
    nearest = None
    for x, y in points:
        if not (isfinite(x) and isfinite(y)):
            raise ValueError("Nonfinite point")
        if x >= 0 and abs(y) <= half_width and (nearest is None or x < nearest):
            nearest = x
    return nearest
