from math import exp

import pytest

from perception_lab import OccupancyGrid


def grid(decay: float = 1) -> OccupancyGrid:
    return OccupancyGrid(width=5, height=5, origin=(0, 0), resolution=1, decay=decay)


def test_near_hit_wins_across_beams_and_behind_is_unknown() -> None:
    m = grid()
    m.update((0.1, 0.8), [(2.1, 0.2)] * 100 + [(3.2, 0.3)])
    assert m.occupied() == [(2.5, 0.5, 1 / (1 + exp(-1))), (3.5, 0.5, 1 / (1 + exp(-1)))]
    assert m.probability((1.5, 0.7)) == pytest.approx(1 / (1 + exp(0.4)))
    assert m.probability((4.1, 0.2)) == 0.5


def test_diagonal_corner_and_clipping() -> None:
    m = grid()
    m.update((2.5, 2.5), [(0, 0), (8, 8), (-3, 2.5), (2.5, 9)])
    assert m.probability((0, 0)) > 0.7
    for cell in [(1, 1), (3, 3), (4, 4), (0, 2), (2, 4)]:
        assert m.probability(cell) < 0.5
    for cell in [(1, 0), (0, 1), (3, 4), (4, 3)]:
        assert m.probability(cell) == 0.5


def test_fractional_crossing() -> None:
    m = grid()
    m.update((0.99, 0.01), [(1.01, 3.99)])
    for cell in [(0, 0), (0, 1), (1, 2)]:
        assert m.probability(cell) < 0.5
    assert m.probability((1, 3)) > 0.7


def test_clamp_and_temporal_forgetting() -> None:
    m = grid(0.95)
    for _ in range(100):
        m.update((4.5, 0.5), [(0.5, 0.5)])
    assert m.probability((0, 0)) == pytest.approx(1 / (1 + exp(-4)))
    assert m.probability((1, 0)) == pytest.approx(1 / (1 + exp(4)))
    for _ in range(200):
        m.update((4.5, 0.5), [])
    assert m.occupied() == []
    assert abs(m.probability((1, 0)) - 0.5) < 0.0001


def test_invalid_scan_is_atomic() -> None:
    m = OccupancyGrid()
    m.update((1, 1), [(2, 2)])
    initial = m.occupied(0)
    with pytest.raises(ValueError):
        m.update((1, 1), [(3, 1), (float("nan"), 0)])
    with pytest.raises(ValueError):
        m.update((-2, 1), [])
    assert m.occupied(0) == initial
    with pytest.raises(ValueError):
        m.occupied(1.1)
    with pytest.raises(ValueError):
        m.probability((0, 8))
    with pytest.raises(ValueError):
        OccupancyGrid(width=0)
    with pytest.raises(ValueError):
        OccupancyGrid(resolution=0)
    with pytest.raises(ValueError):
        OccupancyGrid(decay=-0.01)
