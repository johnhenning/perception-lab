"""Registered RGB-D backprojection in the optical camera frame."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True, slots=True)
class Intrinsics:
    """Pinhole focal lengths and principal point in native image pixels."""

    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self) -> None:
        if not all(isfinite(x) for x in (self.fx, self.fy, self.cx, self.cy)):
            raise ValueError("Expected finite intrinsics")
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("Expected positive focal lengths")


@dataclass(frozen=True, slots=True, eq=False)
class PointCloud:
    """Aligned rows of XYZ metres, RGB bytes and source (column, row) pixels."""

    xyz: NDArray[np.float32]
    rgb: NDArray[np.uint8]
    uv: NDArray[np.intp]


def backproject(
    depth: ArrayLike,
    rgb: ArrayLike,
    intrinsics: Intrinsics,
    *,
    units_per_meter: float = 1.0,
    stride: int = 1,
    max_depth_m: float | None = None,
) -> PointCloud:
    """Sample aligned depth and RGB, with X right, Y down and Z forward.

    Depth is optical-axis distance, not radial range. Sample from pixel (0, 0)
    every stride pixels on both axes. Drop nonfinite or nonpositive depths and
    those beyond the optional inclusive depth limit. Preserve raster order.
    """
    if not isfinite(units_per_meter) or units_per_meter <= 0:
        raise ValueError("Expected positive finite units per metre")
    if type(stride) is not int or stride < 1:
        raise ValueError("Expected positive integer stride")
    if max_depth_m is not None and (not isfinite(max_depth_m) or max_depth_m <= 0):
        raise ValueError("Expected positive finite depth limit")
    raw, colors = np.asarray(depth), np.asarray(rgb)
    if raw.ndim != 2 or not raw.size or raw.dtype.kind not in "uif":
        raise ValueError("Expected a nonempty H x W numeric depth image")
    if colors.shape != (*raw.shape, 3) or colors.dtype != np.uint8:
        raise ValueError("Expected registered H x W x 3 uint8 RGB")

    # Reduce the image before conversion. No dense coordinate mesh or resized intrinsics.
    with np.errstate(over="ignore", invalid="ignore"):
        z = raw[::stride, ::stride].astype(np.float64, copy=False) / units_per_meter
        valid = np.isfinite(z) & (z > 0)
        if max_depth_m is not None:
            valid &= z <= max_depth_m
        row, col = np.nonzero(valid)
        d = z[row, col]
        u, v = col * stride, row * stride
        xyz = np.empty((len(d), 3), dtype=np.float32)
        xyz[:, 0] = (u - intrinsics.cx) * d / intrinsics.fx
        xyz[:, 1] = (v - intrinsics.cy) * d / intrinsics.fy
        xyz[:, 2] = d
    if not np.isfinite(xyz).all() or (xyz[:, 2] <= 0).any():
        raise ValueError("Geometry outside float32 range")
    return PointCloud(xyz, colors[v, u], np.column_stack((u, v)))
