import numpy as np

from perception_lab.rgbd import Intrinsics, backproject


def main() -> None:
    # A synthetic registered plane one metre in front of the camera.
    depth = np.full((480, 640), 5000, dtype=np.uint16)
    rgb = np.full((480, 640, 3), [32, 150, 230], dtype=np.uint8)
    camera = Intrinsics(fx=517.3, fy=516.5, cx=318.6, cy=255.3)
    cloud = backproject(depth, rgb, camera, units_per_meter=5000, stride=8, max_depth_m=5)
    print(cloud.xyz.shape, cloud.xyz[0])


if __name__ == "__main__":
    main()
