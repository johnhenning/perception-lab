"""Compact clusters and causal, ego-compensated tracks in a fixed planar frame."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import cos, dist, expm1, hypot, isfinite, sin

Point = tuple[float, float]
Pose = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class Cluster:
    """Visible geometry only. Radius bounds the observed points."""

    position: Point
    radius: float
    hits: int


@dataclass(frozen=True, slots=True)
class Track:
    track_id: int
    stamp_ns: int
    position: Point
    velocity: Point | None
    radius: float
    hits: int

    @property
    def observed(self) -> bool:
        """The tracker never emits extrapolated positions."""
        return True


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


class ScanTracker:
    """One ordered stream. Predict for matching, publish only fresh observations."""

    def __init__(
        self,
        *,
        segmenter: Segmenter = Segmenter(),
        gate_m: float = 0.5,
        ttl_ns: int = 500_000_000,
        velocity_tau_s: float = 0.15,
    ) -> None:
        if not isfinite(gate_m) or gate_m <= 0:
            raise ValueError("Expected a positive finite matching distance")
        if type(ttl_ns) is not int or ttl_ns <= 0:
            raise ValueError("Expected a positive lifetime in nanoseconds")
        if not isfinite(velocity_tau_s) or velocity_tau_s < 0:
            raise ValueError("Invalid velocity filter time constant")
        self.velocity_tau_s = velocity_tau_s
        self.segmenter = segmenter
        self.gate_m = gate_m
        self.ttl_ns = ttl_ns
        self._last = -1
        self._next_id = 1
        self._tracks: dict[int, Track] = {}

    def _match(
        self, stamp_ns: int, active: dict[int, Track], clusters: tuple[Cluster, ...]
    ) -> dict[int, Track]:
        """Greedy one-to-one matching by predicted distance with stable ID ties."""
        pairs = []
        for track in active.values():
            dt = (stamp_ns - track.stamp_ns) * 1e-9
            x, y = track.position
            vx, vy = track.velocity or (0.0, 0.0)
            expected = (x + vx * dt, y + vy * dt)
            for i, cluster in enumerate(clusters):
                error = dist(expected, cluster.position)
                if error <= self.gate_m:
                    pairs.append((error, track.track_id, i))
        matched: dict[int, Track] = {}
        used: set[int] = set()
        for _, key, i in sorted(pairs):
            if key not in used and i not in matched:
                matched[i] = active[key]
                used.add(key)
        return matched

    def update(
        self,
        stamp_ns: int,
        points: Iterable[Point],
        pose: Pose = (0.0, 0.0, 0.0),
        *,
        now_ns: int | None = None,
    ) -> tuple[Track, ...]:
        """Advance one scan, optionally checking delivery age in the same clock."""
        if type(stamp_ns) is not int or stamp_ns <= self._last:
            raise ValueError("Expected increasing nonnegative integer scan timestamps")
        if now_ns is not None and (
            type(now_ns) is not int or not 0 <= now_ns - stamp_ns <= self.ttl_ns
        ):
            raise ValueError("Stale or future scan")
        clusters = self.segmenter.segment(points, pose)
        active = {key: t for key, t in self._tracks.items() if stamp_ns - t.stamp_ns <= self.ttl_ns}
        matches = self._match(stamp_ns, active, clusters)
        observed = []
        next_id = self._next_id
        for i, cluster in enumerate(clusters):
            velocity = None
            if i in matches:
                old = matches[i]
                key = old.track_id
                dt = (stamp_ns - old.stamp_ns) * 1e-9
                velocity = (
                    (cluster.position[0] - old.position[0]) / dt,
                    (cluster.position[1] - old.position[1]) / dt,
                )
                if old.velocity is not None and self.velocity_tau_s:
                    # Filter angular sampling noise at the actual acquisition interval.
                    alpha = -expm1(-dt / self.velocity_tau_s)
                    vx, vy = old.velocity
                    velocity = (vx + alpha * (velocity[0] - vx), vy + alpha * (velocity[1] - vy))
            else:
                key = next_id
                next_id += 1
            track = Track(key, stamp_ns, cluster.position, velocity, cluster.radius, cluster.hits)
            observed.append(track)
            active[key] = track
        self._last = stamp_ns
        self._tracks = active
        self._next_id = next_id
        return tuple(observed)
