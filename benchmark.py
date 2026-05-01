#!/usr/bin/env python3
import time
import numpy as np
from src.color_tracker import ColorTracker
from src.face_tracker import FaceTracker


def benchmark(tracker, frames: list, label: str):
    start = time.monotonic()
    for frame in frames:
        tracker.process(frame)
    elapsed = time.monotonic() - start
    fps = len(frames) / elapsed
    print(f"  {label:<35} {fps:>7.1f} FPS  ({elapsed * 1000:.1f} ms total)")


def main():
    n = 300
    print(f"Generating {n} synthetic 640x480 frames...")
    frames = [np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(n)]

    print("\n--- Benchmark Results ---")
    benchmark(ColorTracker("green"),  frames, "ColorTracker (green)")
    benchmark(ColorTracker("red"),    frames, "ColorTracker (red)")
    benchmark(FaceTracker(),          frames, "FaceTracker")
    print("-------------------------")


if __name__ == "__main__":
    main()
