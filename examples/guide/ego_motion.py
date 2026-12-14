from perception_lab import ScanTracker


def main() -> None:
    tracker = ScanTracker()
    tracker.update(0, [(3, -0.1), (3, 0), (3, 0.1)])
    tracks = tracker.update(
        100_000_000, [(2, -0.1), (2, 0), (2, 0.1)], pose=(1, 0, 0), now_ns=105_000_000
    )
    assert tracks[0].position == (3, 0)
    assert tracks[0].velocity == (0, 0)
    print(tracks)


if __name__ == "__main__":
    main()
