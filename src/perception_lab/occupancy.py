"""Planar evidence map for one fixed world frame."""

from collections.abc import Iterable
from math import exp, floor, inf, isfinite

from .planar import Point as Point


class OccupancyGrid:
    """Fuse one sweep per update. Cell indices increase along world X and Y."""

    def __init__(
        self,
        *,
        width: int = 52,
        height: int = 27,
        resolution: float = 0.2,
        origin: Point = (-0.2, -2.7),
        decay: float = 0.96,
    ) -> None:
        if any(type(n) is not int or n <= 0 for n in (width, height)):
            raise ValueError("Grid dimensions must be positive integers")
        if not isfinite(resolution) or resolution <= 0 or not 0 <= decay <= 1:
            raise ValueError("Invalid resolution or decay")
        x, y = origin
        if not (isfinite(x) and isfinite(y)):
            raise ValueError("Invalid origin")
        self._width, self._height = width, height
        self._resolution = resolution
        self._origin = (x, y)
        self._decay = decay
        self._odds = [0.0] * (width * height)

    def _grid(self, point: Point) -> Point:
        x, y = point
        u = (float(x) - self._origin[0]) / self._resolution
        v = (float(y) - self._origin[1]) / self._resolution
        if not (isfinite(u) and isfinite(v)):
            raise ValueError("Nonfinite grid coordinate")
        return u, v

    def _index(self, u: float, v: float) -> int:
        if not (0 <= u < self._width and 0 <= v < self._height):
            raise ValueError("Outside map")
        return floor(v) * self._width + floor(u)

    def update(self, sensor: Point, endpoints: Iterable[Point]) -> None:
        """Trace world-space returns from the estimated acquisition pose."""
        u, v = self._grid(sensor)
        self._index(u, v)
        free: set[int] = set()
        hits: set[int] = set()
        for point in endpoints:
            ex, ey = self._grid(point)
            tx, ty = floor(ex), floor(ey)
            x, y = floor(u), floor(v)
            # Parametric distance to the next cell boundary along each axis.
            dx, dy = ex - u, ey - v
            sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
            step_x = 1 / abs(dx) if dx else inf
            step_y = 1 / abs(dy) if dy else inf
            next_x = ((x + (dx > 0)) - u) / dx if dx else inf
            next_y = ((y + (dy > 0)) - v) / dy if dy else inf
            while 0 <= x < self._width and 0 <= y < self._height:
                index = y * self._width + x
                if x == tx and y == ty:
                    hits.add(index)
                    break
                free.add(index)
                # Advance both at corners, never beyond the endpoint's cell.
                move_x = x != tx and (y == ty or next_x <= next_y)
                if y != ty and (x == tx or next_y <= next_x):
                    y += sy
                    next_y += step_y
                if move_x:
                    x += sx
                    next_x += step_x

        # Apply at most one observation per cell per scan, with hits winning.
        for index, value in enumerate(self._odds):
            self._odds[index] = value * self._decay
        for index in free - hits:
            self._odds[index] = max(-4.0, self._odds[index] - 0.4)
        for index in hits:
            self._odds[index] = min(4.0, self._odds[index] + 1.0)

    def probability(self, point: Point) -> float:
        """Return the probability in the containing cell (unknown = 0.5)."""
        return 1 / (1 + exp(-self._odds[self._index(*self._grid(point))]))

    def occupied(self, threshold: float = 0.7) -> list[tuple[float, float, float]]:
        """Return cell centres and probabilities at or above threshold, in row order."""
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be in [0, 1]")
        result = []
        for index, value in enumerate(self._odds):
            probability = 1 / (1 + exp(-value))
            if probability >= threshold:
                y, x = divmod(index, self._width)
                result.append(
                    (
                        self._origin[0] + (x + 0.5) * self._resolution,
                        self._origin[1] + (y + 0.5) * self._resolution,
                        probability,
                    )
                )
        return result
