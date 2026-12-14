"""Compare native scan, tracking and mapping state against the Python reference."""

import math

import numpy as np
import pytest

from perception_lab import OccupancyGrid, ScanTracker, Segmenter, Track, native


@pytest.mark.parametrize("noise", [0.02, 0.1273])
def test_tracks(noise: float) -> None:
    rng = np.random.default_rng(41)
    params = Segmenter(noise_m=noise)
    ref = ScanTracker(segmenter=params)
    cpp = native.ScanTracker(segmenter=params)
    observations = 0
    for i in range(100):
        stamp = round(i * 1e9 / 30)
        pose = (0.003 * i, 0.1, 0.002 * i)
        points = [
            (x + float(rng.normal(0, 0.02)), offset * 0.02)
            for x in [1 + i * 0.01, 3 - i * 0.01]
            for offset in range(-8, 9)
            if rng.random() > 0.1
        ]
        if 30 < i < 52 or i % 11 == 0:
            points.clear()
        expected = ref.update(stamp, points, pose, now_ns=stamp)
        found = cpp.update(stamp, iter(points), pose, now_ns=stamp)
        for a, b in zip(found, expected, strict=True):
            assert isinstance(a, Track) and a.observed
            assert (a.track_id, a.stamp_ns, a.hits) == (b.track_id, b.stamp_ns, b.hits)
            assert a.position == pytest.approx(b.position, abs=1e-12)
            assert a.radius == pytest.approx(b.radius, abs=1e-12)
            if b.velocity is None:
                assert a.velocity is None
            else:
                assert a.velocity == pytest.approx(b.velocity, abs=1e-12)
            observations += 1
    assert observations > 100


def test_tied_associations_and_bad_inputs() -> None:
    tracker = native.ScanTracker(segmenter=Segmenter(min_hits=1), ttl_ns=10, gate_m=1)
    tracker.update(0, [(1, 0), (3, 0)])
    for stamp, now in [(0, 0), (1, 0), (1, 12), (True, 1)]:
        with pytest.raises(ValueError):
            tracker.update(stamp, [], now_ns=now)
    with pytest.raises(ValueError):
        tracker.update(1, [(math.nan, 0)])
    with pytest.raises(ValueError):
        tracker.update(1, [], (0, 0, math.inf))
    assert tracker.update(1, [(2, 0)])[0].track_id == 1
    with pytest.raises(ValueError):
        native.ScanTracker(ttl_ns=0)
    with pytest.raises(ValueError):
        native.ScanTracker(velocity_tau_s=math.nan)


def test_grid() -> None:
    rng = np.random.default_rng(41)
    ref = OccupancyGrid()
    cpp = native.OccupancyGrid()
    for i in range(50):
        sensor = (1 + i / 20, 0.0)
        points = rng.uniform([-1, -3], [12, 3], size=(361, 2))
        if i % 10 == 0:
            points = points[:0]
        elif i % 3 == 0:
            points = points[::-1]
        ref.update(sensor, points)
        cpp.update(sensor, points)
        np.testing.assert_allclose(cpp.occupied(0), ref.occupied(0), rtol=0, atol=1e-14)
        np.testing.assert_allclose(cpp.occupied(), ref.occupied(), rtol=0, atol=1e-14)
        assert cpp.probability(sensor) == pytest.approx(ref.probability(sensor), abs=1e-14)


def test_grid_corners_and_rejected_sweep() -> None:
    grid = native.OccupancyGrid(width=5, height=5, resolution=1, origin=(0, 0))
    grid.update((2.5, 2.5), [(0, 0), (8, 8), (-3, 2.5), (2.5, 9)])
    assert grid.probability((0, 0)) > 0.7
    assert grid.probability((1, 1)) < 0.5
    assert grid.probability((1, 0)) == 0.5
    before = grid.occupied(0)
    with pytest.raises(ValueError):
        grid.update((2, 2), [(3, 3), (math.inf, 0)])
    with pytest.raises(ValueError):
        grid.update((-2, 1), [])
    assert before == grid.occupied(0)
    with pytest.raises(ValueError):
        grid.occupied(math.nan)
    with pytest.raises(ValueError):
        native.OccupancyGrid(width=True)
