"""Extract compact clusters from one ordered scan at its acquisition pose."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import cos, dist, hypot, isfinite, sin

from .planar import Point, Pose


@dataclass(frozen=True, slots=True)
class Cluster:
    """Visible geometry only. Radius bounds the observed points."""

    position: Point
    radius: float
    hits: int


@dataclass(frozen=True, slots=True)
class Segmenter:
    """Split ordered returns at Euclidean gaps and reject noncompact groups."""

    gap_m: float = 0.35
    min_hits: int = 3
    max_extent_m: float = 1.5
    beam_factor: float = 1.4
    noise_m: float = 0.02

    def __post_init__(self) -> None:
        if type(self.min_hits) is not int or self.min_hits < 1:
            raise ValueError("Expected a positive minimum hit count")
        if not isfinite(self.noise_m) or self.noise_m < 0:
            raise ValueError("Invalid noise tolerance")
        if not all(
            isfinite(v) and v > 0 for v in (self.gap_m, self.max_extent_m, self.beam_factor)
        ):
            raise ValueError("Expected positive finite distances")

    def _split(self, a: Point, b: Point) -> bool:
        """Limit gaps using the chord between rays at the nearer return range."""
        gap = dist(a, b)
        if gap > self.gap_m:
            return True
        ra, rb = hypot(*a), hypot(*b)
        if not min(ra, rb):
            return gap > self.noise_m
        chord = min(ra, rb) * dist((a[0] / ra, a[1] / ra), (b[0] / rb, b[1] / rb))
        return gap > self.noise_m + self.beam_factor * chord

    def _compact(self, group: list[Point]) -> Cluster | None:
        if len(group) < self.min_hits:
            return None
        xs, ys = zip(*group, strict=True)
        xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
        if hypot(xmax - xmin, ymax - ymin) > self.max_extent_m:
            return None
        center = (xmin + (xmax - xmin) / 2, ymin + (ymax - ymin) / 2)
        return Cluster(center, max(dist(center, p) for p in group), len(group))

    def segment(self, points: Iterable[Point], pose: Pose = (0.0, 0.0, 0.0)) -> tuple[Cluster, ...]:
        """Transform local XY hits by world-from-sensor (x, y, yaw radians)."""
        ox, oy, yaw = pose
        if not all(map(isfinite, (ox, oy, yaw))):
            raise ValueError("Invalid sensor pose")
        c, s = cos(yaw), sin(yaw)
        group: list[Point] = []
        clusters = []
        previous = (0.0, 0.0)
        for x, y in points:
            world = (ox + c * x - s * y, oy + s * x + c * y)
            if not all(map(isfinite, world)):
                raise ValueError("Invalid scan coordinates")
            current = (x, y)
            if group and self._split(previous, current):
                if (cluster := self._compact(group)) is not None:
                    clusters.append(cluster)
                group.clear()
            group.append(world)
            previous = current
        if (cluster := self._compact(group)) is not None:
            clusters.append(cluster)
        return tuple(clusters)
