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

Import `perception_lab` from Python 3.14. See [the executable examples](tests/test_baseline.py).
The [integration project](https://github.com/johnhenning/robotics-lab) coordinates
the stack. Keep the package usable without sibling checkouts. Research use only.

## Planar segmentation and tracking

Pass one sweep in beam order, with X forward and Y left. Supply the sensor
pose **at acquisition** in a fixed frame, in metres and yaw radians. Create
a separate tracker per sensor stream and restart after frame resets.

```python
from perception_lab import ScanTracker

tracker = ScanTracker()
tracker.update(0, [(3, -0.1), (3, 0), (3, 0.1)])
tracks = tracker.update(
    100_000_000, [(2, -0.1), (2, 0), (2, 0.1)], pose=(1, 0, 0), now_ns=105_000_000
)
assert tracks[0].position == (3, 0)
assert tracks[0].velocity == (0, 0)
```

- Segmenter splits on gaps above 0.35 m or 1.4 times the chord between
  beams at the nearer range plus 0.02 m. This reduces mergers across
  depth edges. It requires three hits and rejects groups with world-axis
  bounding box diagonal over 1.5 m. Parameters are configurable.
- Each track describes the **visible returns**. Position is the bounding
  box midpoint. Radius covers those hits. Velocity is unknown on first
  sighting. The first difference in m/s initializes an exponential filter
  with a 0.15 s time constant. Set velocity_tau_s to zero for raw estimates.
  Smoothing reduces sampling noise but delays response to acceleration.
- The default 0.5 m gate compares detections to constant-velocity
  predictions. Greedy matches are one-to-one. Empty scans yield no
  observations. States expire after 500 ms of acquisition time. Supply
  now_ns in the same clock to also reject future or expired scans.
  For prediction, accumulate (track.stamp_ns, track.position) by track_id.
- Partial surfaces can move when visibility changes. Wall fragments may
  be tracked, and crossing objects can swap IDs. Missing detections do
  not certify free space. Use the full scan for clearance checks.

Tests include deterministic ray intersections for two corridor layouts,
sensor translation and rotation, temporary occlusion, expiration and
invalid data. They exercise geometric behavior under known poses.
Real-sensor accuracy and safe operation remain untested.

## Incremental occupancy mapping

Create one `OccupancyGrid` per fixed frame. Pass the **estimated** sensor
position and hit coordinates in that same frame at acquisition time, in metres.
Feed ordered sweeps, including empty sweeps, once each.

```python
from perception_lab import OccupancyGrid

grid = OccupancyGrid(width=52, height=27, resolution=0.2, origin=(-0.2, -2.7), decay=0.96)
grid.update((1.0, 0.0), [(3.1, 0.0), (4.2, 0.1)])
assert grid.probability((2.0, 0.0)) < 0.5
assert grid.probability((3.1, 0.0)) > 0.7
cells = grid.occupied()  # (centre X, centre Y, probability) with p >= 0.7
```

The origin is the lower-left corner. The sensor must be inside. Returns beyond
the grid carve free cells up to its edge. Omit missing returns. Each sweep
multiplies previous log odds by decay, then applies at most one update per cell
(+1 hit, −0.4 traversed, hit wins), clamped to ±4. Unseen cells start at 0.5.
Decay is per scan, so use consistent sampling intervals. This inverse sensor
model uses fixed weights and ignores pose uncertainty. Its probabilities are
heuristic, and moving objects may leave temporary traces.

## Registered RGB-D point clouds

Install the optional NumPy dependency with `uv sync --locked --extra rgbd`.
Standalone scan tracking and occupancy mapping do not require it.

```python
from perception_lab.rgbd import Intrinsics, backproject

camera = Intrinsics(fx=517.3, fy=516.5, cx=318.6, cy=255.3)
cloud = backproject(depth, rgb, camera, units_per_meter=5000, stride=8, max_depth_m=5)
```

Supply registered numeric H×W optical depth and H×W×3 uint8 RGB.
The example uses Freiburg 1 pinhole parameters and the
[TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) PNG scale.
For metre inputs leave `units_per_meter` at 1. Pair frames by acquisition
time and retain those timestamps separately. Rectify images beforehand
if lens distortion matters.

`cloud.xyz` contains float32 camera points in metres with X right, Y down
and Z forward. Transform to the desired world or robot frame before fusion.
`cloud.rgb` and `cloud.uv` give matching colors and original (column, row)
indices. Sampling starts at (0, 0) before masking. Nonfinite, nonpositive
and out-of-range values produce no points. A fully invalid frame yields
empty arrays. This is single-frame geometry without pose estimation.
