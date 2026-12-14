"""Paired synthetic sweeps of two nearby planar object faces."""

from functools import partial
from math import dist, sqrt
from random import Random
from typing import Any

from robolab_methods import Method, serve

from .planar import Point
from .segmentation import Cluster, Segmenter

_GATE = 0.18


def _match(truth: tuple[Point, Point], clusters: tuple[Cluster, ...]) -> list[float]:
    # The 0.18 m gates do not overlap. At most one return group earns each detection.
    distances = [min((dist(p, c.position) for c in clusters), default=_GATE) for p in truth]
    return [d for d in distances if d < _GATE]


def _run(mode: str, seed: int, config: dict[str, Any]) -> dict[str, Any]:
    if unknown := config.keys() - {"sweeps", "noise_m", "dropout"}:
        raise ValueError(f"Unknown options: {sorted(unknown)}")
    sweeps = config.get("sweeps", 200)
    sigma = config.get("noise_m", 0.03)
    dropout = config.get("dropout", 0.25)
    if type(sweeps) is not int or not 1 <= sweeps <= 10000:
        raise ValueError("Expected 1 to 10000 sweeps")
    for name, value in (("noise_m", sigma), ("dropout", dropout)):
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"Expected {name} in [0, 1]")
    baseline = Segmenter()
    tolerance = {
        "standard": baseline.noise_m,
        "fixed-gap": baseline.gap_m,
        "calibrated": max(baseline.noise_m, 3 * sqrt(2) * sigma),
    }[mode]
    segmenter = Segmenter(noise_m=tolerance)
    rng = Random(seed)
    hits = detections = matches = complete = 0
    error = 0.0
    for _ in range(sweeps):
        depth = rng.uniform(2, 4)
        offset = rng.uniform(0.25, 0.45)
        truth = ((depth, -offset), (depth + rng.uniform(0.0, 0.7), offset))
        points = []
        for x, y in truth:
            for i in range(-8, 9):
                noisy_x = x + rng.gauss(0, sigma)
                if rng.random() >= dropout:
                    points.append((noisy_x, y + i * 0.025))
        hits += len(points)
        clusters = segmenter.segment(points)
        errors = _match(truth, clusters)
        detections += len(clusters)
        matches += len(errors)
        complete += len(errors) == len(clusters) == 2
        error += sum(errors) + (2 - len(errors)) * _GATE

    return {
        "metrics": {
            "precision": matches / detections if detections else 0.0,
            "recall": matches / (2 * sweeps),
            "f1": 2 * matches / (detections + 2 * sweeps),
            "exact_pair_fraction": complete / sweeps,
            "capped_center_error_m": error / (2 * sweeps),
        },
        "sweeps": sweeps,
        "hits": hits,
        "detections": detections,
        "matches": matches,
        "noise_m": sigma,
        "dropout": dropout,
        "tolerance_m": tolerance,
        "gate_m": _GATE,
    }


def methods() -> list[Method]:
    return [
        Method("fixed-gap", "Fixed 0.35 m Euclidean split", partial(_run, "fixed-gap")),
        Method("standard", "Default chord and depth gap thresholds", partial(_run, "standard")),
        Method(
            "calibrated",
            "Chord threshold with paired range noise tolerance",
            partial(_run, "calibrated"),
        ),
    ]


def main() -> None:
    serve("perception-lab", methods())
