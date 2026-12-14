from collections.abc import Iterable

from .planar import Point, Pose
from .segmentation import Segmenter
from .tracking import Track

class ScanTracker:
    def __init__(
        self,
        *,
        segmenter: Segmenter = ...,
        gate_m: float = ...,
        ttl_ns: int = ...,
        velocity_tau_s: float = ...,
    ) -> None: ...
    def update(
        self,
        stamp_ns: int,
        points: Iterable[Point],
        pose: Pose = ...,
        *,
        now_ns: int | None = None,
    ) -> tuple[Track, ...]: ...

class OccupancyGrid:
    def __init__(
        self,
        *,
        width: int = ...,
        height: int = ...,
        resolution: float = ...,
        origin: Point = ...,
        decay: float = ...,
    ) -> None: ...
    def update(self, sensor: Point, endpoints: Iterable[Point]) -> None: ...
    def occupied(self, threshold: float = ...) -> list[tuple[float, float, float]]: ...
    def probability(self, point: Point) -> float: ...
