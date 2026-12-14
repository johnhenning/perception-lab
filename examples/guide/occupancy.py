from perception_lab import OccupancyGrid


def main() -> None:
    grid = OccupancyGrid(width=52, height=27, resolution=0.2, origin=(-0.2, -2.7), decay=0.96)
    grid.update((1.0, 0.0), [(3.1, 0.0), (4.2, 0.1)])
    assert grid.probability((2.0, 0.0)) < 0.5
    assert grid.probability((3.1, 0.0)) > 0.7
    cells = grid.occupied()  # (centre X, centre Y, probability) with p >= 0.7
    print(cells)


if __name__ == "__main__":
    main()
