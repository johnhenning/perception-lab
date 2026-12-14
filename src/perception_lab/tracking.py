"""Causal association and velocity filtering for a stream of planar scans."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import dist, expm1, isfinite

from .planar import Point, Pose
from .segmentation import Cluster, Segmenter

__all__ = ["Cluster", "Point", "Pose", "ScanTracker", "Segmenter", "Track"]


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
