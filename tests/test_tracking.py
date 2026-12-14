from math import cos, hypot, pi, sin

import pytest

from perception_lab import ScanTracker, Segmenter


def _blob(x: float, y: float = 0.0) -> list[tuple[float, float]]:
    return [(x, y - 0.1), (x, y), (x, y + 0.1)]


def test_segment_filters_and_frame() -> None:
    points = _blob(2.0) + [(5.0, 0.0)] + [(7.0, i * 0.25) for i in range(11)] + _blob(10.0)
    clusters = Segmenter().segment(points, (3.0, -1.0, pi / 2))
    assert len(clusters) == 2
    for cluster, y in zip(clusters, (1.0, 9.0), strict=True):
        assert cluster.hits == 3
        assert cluster.radius == pytest.approx(0.1)
        assert cluster.position == pytest.approx((3.0, y))


def test_translating_and_rotating_ego() -> None:
    tracker = ScanTracker()
    (first,) = tracker.update(0, _blob(3.0))
    (second,) = tracker.update(
        100_000_000, [(0.1, -2.0), (0.0, -2.0), (-0.1, -2.0)], (1.0, 0.0, pi / 2)
    )
    assert first.track_id == second.track_id
    assert first.velocity is None
    assert second.position == pytest.approx(first.position)
    assert second.velocity == pytest.approx((0.0, 0.0), abs=1e-12)


def test_occlusion_and_timeout() -> None:
    tracker = ScanTracker()
    (first,) = tracker.update(0, _blob(1.0))
    (second,) = tracker.update(100_000_000, _blob(1.25))
    assert second.velocity == pytest.approx((2.5, 0.0))
    assert tracker.update(200_000_000, []) == ()
    # Missed by a stationary gate. Predicted motion still associates this detection.
    (third,) = tracker.update(500_000_000, _blob(2.25))
    assert third.observed and third.track_id == first.track_id
    assert third.stamp_ns == 500_000_000
    assert third.velocity == pytest.approx((2.5, 0.0))
    (fresh,) = tracker.update(1_000_000_001, _blob(3.5))
    assert fresh.track_id != third.track_id and fresh.velocity is None


def test_association_is_one_to_one() -> None:
    tracker = ScanTracker()
    (old,) = tracker.update(0, _blob(1.0))
    left, right = tracker.update(100_000_000, _blob(0.6) + _blob(1.2))
    assert right.track_id == old.track_id
    assert left.track_id != right.track_id and left.velocity is None


def test_invalid_scan_does_not_advance_clock() -> None:
    tracker = ScanTracker(ttl_ns=10)
    (first,) = tracker.update(0, _blob(1.0), now_ns=10)
    for ns, now in [(0, 0), (2, 1), (2, 13)]:
        with pytest.raises(ValueError):
            tracker.update(ns, [], now_ns=now)
    with pytest.raises(ValueError):
        tracker.update(2, [(float("nan"), 0.0)])
    with pytest.raises(ValueError):
        tracker.update(2, [], (0.0, 0.0, float("inf")))
    (second,) = tracker.update(2, _blob(1.0))
    assert first.track_id == second.track_id


def _corridor(ego_x: float, center_y: float) -> list[tuple[float, float]]:
    """Independent ray/box fixture matching the scripted corridor cross section."""
    points = []
    for i in range(-90, 91):
        angle = pi * i / 180
        dx, dy = cos(angle), sin(angle)
        depths = [(8.9 - ego_x) / dx]
        if dy:
            depths.append(1.9 / abs(dy))
        front = (5.7 - ego_x) / dx
        if abs(front * dy - center_y) <= 0.3:
            depths.append(front)
        if dy:
            for edge in (center_y - 0.3, center_y + 0.3):
                t = edge / dy
                if 5.7 <= ego_x + t * dx <= 6.3:
                    depths.append(t)
        points.append((dx * min(depths), dy * min(depths)))
    return points


@pytest.mark.parametrize("center_y", [0.0, 1.5])
def test_changed_corridor(center_y: float) -> None:
    tracker = ScanTracker()
    ids = []
    for i in range(60):
        x = i * 4.0 / 59
        tracks = tracker.update(round(i * 1e9 / 30), _corridor(x, center_y), (x, 0.0, 0.0))
        target = [
            t
            for t in tracks
            if abs(t.position[0] - 6.0) < 0.4 and abs(t.position[1] - center_y) < 0.3
        ]
        assert len(target) == 1
        if i:
            assert target[0].velocity is not None
            assert hypot(*target[0].velocity) < 1.0
        ids.append(target[0].track_id)
    assert len(set(ids)) == 1


def test_order_changes_between_scans() -> None:
    tracker = ScanTracker()
    left, right = tracker.update(0, _blob(1.0) + _blob(2.0))
    a, b = tracker.update(100_000_000, _blob(2.1) + _blob(0.9))
    assert (a.track_id, b.track_id) == (right.track_id, left.track_id)
    assert a.velocity == pytest.approx((1.0, 0.0))
    assert b.velocity == pytest.approx((-1.0, 0.0))


def test_invalid_config() -> None:
    with pytest.raises(ValueError):
        Segmenter(gap_m=0.0)
    with pytest.raises(ValueError):
        Segmenter(min_hits=0)
    with pytest.raises(ValueError):
        ScanTracker(gate_m=float("inf"))
    with pytest.raises(ValueError):
        ScanTracker(ttl_ns=-1)


def test_segmenter_injection_and_legacy_imports() -> None:
    from perception_lab import Cluster, tracking
    from perception_lab.segmentation import Cluster as ScanCluster
    from perception_lab.segmentation import Segmenter as ScanSegmenter

    assert Cluster is ScanCluster is tracking.Cluster
    assert Segmenter is ScanSegmenter is tracking.Segmenter
    hits = [(1.0, 0.0), (1.1, 0.01), (1.0, 0.02)]
    assert not ScanTracker().update(0, hits)
    tracker = ScanTracker(segmenter=ScanSegmenter(noise_m=0.13))
    (track,) = tracker.update(0, hits)
    assert track.position == pytest.approx((1.05, 0.01))
    assert track.hits == len(hits)
