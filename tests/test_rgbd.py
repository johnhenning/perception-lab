import numpy as np
import pytest

from perception_lab.rgbd import Intrinsics, backproject

K = Intrinsics(2, 4, 1, 1)


def test_registered_colors_stride_and_units() -> None:
    depth = np.full((3, 5), 10000, dtype=np.uint16)
    rgb = np.arange(45, dtype=np.uint8).reshape(3, 5, 3)
    cloud = backproject(depth, rgb, K, units_per_meter=5000, stride=2, max_depth_m=2)
    np.testing.assert_array_equal(cloud.uv, [[0, 0], [2, 0], [4, 0], [0, 2], [2, 2], [4, 2]])
    np.testing.assert_array_equal(
        cloud.xyz,
        [[-1, -0.5, 2], [1, -0.5, 2], [3, -0.5, 2], [-1, 0.5, 2], [1, 0.5, 2], [3, 0.5, 2]],
    )
    np.testing.assert_array_equal(cloud.rgb, rgb[::2, ::2].reshape(-1, 3))
    assert cloud.xyz.dtype == np.float32
    assert cloud.rgb.dtype == np.uint8
    assert not np.shares_memory(cloud.rgb, rgb)


def test_invalid_and_range_mask_keep_pixel_correspondence() -> None:
    depth = np.array([[0, -1, np.inf, np.nan], [-np.inf, 1, 1.51, 1.5]])
    rgb = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    cloud = backproject(depth, rgb, K, max_depth_m=1.5)
    np.testing.assert_array_equal(cloud.xyz, [[0, 0, 1], [1.5, 0, 1.5]])
    np.testing.assert_array_equal(cloud.uv, [[1, 1], [3, 1]])
    np.testing.assert_array_equal(cloud.rgb, rgb[1, [1, 3]])
    empty = backproject(depth, rgb, K, max_depth_m=0.5)
    assert empty.rgb.shape == empty.xyz.shape == (0, 3)
    assert empty.uv.shape == (0, 2)


def test_pinhole_round_trip() -> None:
    rng = np.random.default_rng(7)
    depth = rng.uniform(0.1, 5, (480, 640))
    k = Intrinsics(517.3, 516.5, 318.6, 255.3)
    cloud = backproject(depth, np.zeros((480, 640, 3), dtype=np.uint8), k, stride=7)
    x, y, z = cloud.xyz.astype(np.float64).T
    uv = np.column_stack((k.fx * x / z + k.cx, k.fy * y / z + k.cy))
    np.testing.assert_allclose(uv, cloud.uv, rtol=0, atol=5e-5)
    np.testing.assert_allclose(z, depth[::7, ::7].ravel(), rtol=1e-7)


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf")])
def test_parameters(bad: float) -> None:
    with pytest.raises(ValueError):
        Intrinsics(bad, 1, 0, 0)
    rgb = np.zeros((1, 1, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        backproject([[1]], rgb, K, units_per_meter=bad)
    with pytest.raises(ValueError):
        backproject([[1]], rgb, K, max_depth_m=bad)


def test_shape_and_types() -> None:
    rgb = np.zeros((1, 1, 3), dtype=np.uint8)
    for depth in ([], [[False]], [[1j]], [[1, 2]], [1], [[1e60]]):
        with pytest.raises(ValueError):
            backproject(depth, rgb, K)
    with pytest.raises(ValueError):
        backproject([[1]], rgb.astype(np.float32), K)
    with pytest.raises(ValueError):
        backproject([[1]], rgb, K, stride=0)
