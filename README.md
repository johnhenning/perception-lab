# perception-lab

Scene perception, geometry and object tracking.

## Initial scope

Measure nearest forward clearance inside a corridor of a given half-width. Supply obstacle points in sensor coordinates, metres, X forward and Y left. Missing returns yield unknown clearance. This baseline assumes a prefiltered planar scan.

## Development

```sh
uv sync --locked
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pyrefly check
uv run --no-sync pytest -q
uv build --wheel
```

Import `perception_lab` from Python 3.12. See [the executable examples](tests/test_baseline.py).
The [integration project](https://github.com/johnhenning/robotics-lab) coordinates
the stack. Keep the package usable without sibling checkouts. Research use only.
