import json

import pytest

from perception_lab.methods import methods


def test_paired_segmentation() -> None:
    scores = {}
    for method in methods():
        config = {"sweeps": 60}
        run = method.run(41, config)
        assert method.run(41, config) == run
        assert run["hits"] != method.run(21, config)["hits"]
        json.dumps(run, allow_nan=False)
        scores[method.name] = run
    assert len({r["hits"] for r in scores.values()}) == 1
    assert scores["calibrated"]["metrics"]["f1"] > scores["standard"]["metrics"]["f1"]
    assert scores["calibrated"]["metrics"]["recall"] > scores["fixed-gap"]["metrics"]["recall"]


def test_absent_and_clean_returns() -> None:
    method = methods()[1]
    empty = method.run(41, {"dropout": 1, "sweeps": 3})
    assert empty["detections"] == empty["hits"] == 0
    assert empty["metrics"]["f1"] == 0
    assert empty["metrics"]["capped_center_error_m"] == pytest.approx(empty["gate_m"])
    clean = method.run(41, {"noise_m": 0, "dropout": 0})
    # A narrow gap can merge the faces even without noise.
    assert 0 < clean["metrics"]["recall"] < 1
    assert clean["metrics"]["recall"] == clean["metrics"]["exact_pair_fraction"]


def test_bad_options() -> None:
    for config in ({"sweeps": False}, {"noise_m": -1}, {"dropout": float("nan")}, {"extra": 0}):
        with pytest.raises(ValueError):
            methods()[0].run(1, config)
