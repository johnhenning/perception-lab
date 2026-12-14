# perception-lab

Scene perception, geometry and object tracking.

## Package layout

The package root re-exports the planar API. Use `perception_lab.planar` for
point and pose types and clearance, `perception_lab.segmentation` for single-scan
clusters, `perception_lab.tracking` for temporal association and
`perception_lab.occupancy` for mapping. The optional `perception_lab.rgbd`
module owns registered colour and depth projection.

## Forward clearance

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

[View the example](examples/guide/ego_motion.py)

```sh
uv run --locked examples/guide/ego_motion.py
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

[View the example](examples/guide/occupancy.py)

```sh
uv run --locked examples/guide/occupancy.py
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

[View the example](examples/guide/backproject.py)

```sh
uv run --locked --extra rgbd examples/guide/backproject.py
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

## Compare scan segmentation

```sh
uv run --locked perception-lab methods
uv run --locked perception-lab run --method calibrated --seed 41
uv run --locked perception-lab compare --methods fixed-gap standard calibrated --seed 41
uv run --locked perception-lab benchmark --seed 41
```

The synthetic fixture generates two 40 cm faces side by side with a first
depth of 2–4 m and a second face 0–70 cm farther away. The lateral gap varies from 10 to 50 cm. Each face contributes 17
ordered samples before dropout. Only the evaluator receives face centres.
The fixed-gap baseline splits at 0.35 m. Standard segmentation additionally
uses the ray chord. Calibrated segmentation replaces the 2 cm noise allowance
with the larger of 2 cm and three standard deviations of adjacent X errors.
The 0.35 m hard gap applies to all three.

Use a JSON object with `--config FILE` to change `sweeps` (1–10000, default
200), X-axis Gaussian deviation `noise_m` (0–1, default 0.03) or independent
`dropout` (0–1, default 0.25). The seed pairs all sweeps. Each true centre
matches at most one detection within 18 cm. An absent detection costs 18 cm
in the capped error. Extra clusters reduce precision, defined as zero with
no detections. Exact pairs require two matches and no extra detections.
These synthetic scores measure segmentation alone.

## Selecting the C++20 implementation

Import `ScanTracker` and `OccupancyGrid` from `perception_lab.native` to select
the compiled path. The package root retains the Python reference. Building
from source requires a C++20 compiler. The native tracker copies the numeric
settings of a Python `Segmenter` at construction. C++ performs the segmentation,
association, filtering and mapping, and returns the existing Python `Track`
records. Custom Python segmentation callbacks require the Python tracker.

See the [paired tests](tests/test_native.py) for sensor and map usage.
Both implementations use the units, clocks and cell conventions above.
Native timestamps are signed 64-bit integer nanoseconds. The native grid
accepts point iterables and copies contiguous double XY buffers directly.
For a standalone build use the [headers](include/perception_lab) and
[smoke test](tests/cpp/planar.cpp).
Wheel installs place the headers under the environment's `include/perception_lab`
directory. With a wheel installed in an activated environment, replace
`-Iinclude` below with `-I"$VIRTUAL_ENV/include"`.

```sh
c++ -std=c++20 -ffp-contract=off -Iinclude tests/cpp/planar.cpp -o /tmp/perception-planar
/tmp/perception-planar
```
