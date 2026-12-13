import pytest

from perception_lab import clearance


def test_clearance() -> None:
    assert clearance([(4.0, 0.0), (1.0, 1.0), (-2.0, 0.0), (3.0, -0.5)], 0.5) == 3
    assert clearance([], 1.0) is None
    with pytest.raises(ValueError):
        clearance([(float("nan"), 1.0)], 0.5)
