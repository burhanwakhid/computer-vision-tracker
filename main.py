#!/usr/bin/env python3
import argparse
import cv2
from src.color_tracker import ColorTracker
from src.face_tracker import FaceTracker
from src.threaded_capture import ThreadedCapture
from src.fps_counter import FPSCounter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time Computer Vision Object Tracker")
    parser.add_argument("--mode", choices=["color", "face"], default="color",
                        help="Tracking mode (default: color)")
    parser.add_argument("--source", type=int, default=0,
                        help="Camera index (default: 0)")
    parser.add_argument("--color", default="green",
                        choices=["green", "red", "blue", "yellow"],
                        help="Color to track in color mode (default: green)")
    parser.add_argument("--threaded", action="store_true",
                        help="Use threaded frame capture for higher FPS")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.threaded:
        cap = ThreadedCapture(args.source)
    else:
        cap = cv2.VideoCapture(args.source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera source: {args.source}")

    tracker = ColorTracker(args.color) if args.mode == "color" else FaceTracker()
    fps_counter = FPSCounter()

    window_title = f"CV Tracker — {args.mode} mode"
    print(f"Starting tracker in '{args.mode}' mode. Press 'q' to quit.")

    try:
        while True:
            frame = cap.read() if args.threaded else _read_sync(cap)
            if frame is None:
                break

            fps_counter.update()
            result = tracker.process(frame)
            fps_counter.draw(result)

            cv2.imshow(window_title, result)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        if args.threaded:
            cap.stop()
        else:
            cap.release()
        cv2.destroyAllWindows()


def _read_sync(cap: cv2.VideoCapture):
    ret, frame = cap.read()
    return frame if ret else None


if __name__ == "__main__":
    main()
