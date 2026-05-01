# Computer Vision Object Tracker

Real-time object tracking using OpenCV. Supports **color tracking** with motion trail and **face detection** with eye overlay — both with live FPS display and optional threaded capture for performance.

## Features

- Color object tracking (green, red, blue, yellow) with HSV masking + bounding box + centroid trail
- Face & eye detection via Haar cascades
- Threaded frame capture mode to decouple I/O from processing
- FPS counter rendered on live frame
- CLI-driven — no config files needed
- Benchmark script for headless performance measurement

## Architecture

```
main.py  ──────────────────────────────────────────┐
  │                                                 │
  ├─ ThreadedCapture (src/threaded_capture.py)      │  frame source
  │    └─ cv2.VideoCapture  ◄──── camera            │
  │                                                 │
  ├─ TrackerBase (src/tracker_base.py)              │  abstract
  │    ├─ ColorTracker (src/color_tracker.py)       │  HSV mask → contour → centroid + trail
  │    └─ FaceTracker  (src/face_tracker.py)        │  Haar cascade → bounding box + eyes
  │                                                 │
  └─ FPSCounter (src/fps_counter.py)  ──────────────┘  sliding-window FPS
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Color tracking (default: green)
python main.py --mode color --color green

# Face detection
python main.py --mode face

# Use threaded capture for better FPS on slower machines
python main.py --mode color --threaded

# Run performance benchmark (no camera needed)
python benchmark.py
```

### CLI Options

| Flag | Values | Default | Description |
|------|--------|---------|-------------|
| `--mode` | `color`, `face` | `color` | Tracking algorithm |
| `--source` | int | `0` | Camera device index |
| `--color` | `green` `red` `blue` `yellow` | `green` | Target color (color mode only) |
| `--threaded` | flag | off | Decouple capture into a background thread |

Press **`q`** to quit.

## How It Works

### Color Tracking
1. Convert frame BGR → HSV
2. Apply `cv2.inRange` with per-color HSV bounds
3. Erode + dilate to remove noise
4. Find largest contour → bounding rect + centroid
5. Draw trail using exponential thickness decay

### Face Detection
1. Convert to grayscale + histogram equalization
2. `detectMultiScale` with frontal face Haar cascade
3. For each detected face ROI → eye cascade pass
4. Draw bounding boxes, centroids, and eye rectangles

### Threading Model
`ThreadedCapture` runs `cap.read()` in a daemon thread, writing the latest frame to a shared buffer guarded by a `threading.Lock`. The main loop always processes the most recent frame without blocking on I/O.

## Benchmark

Run `python benchmark.py` to measure processing throughput on synthetic frames (no camera required):

```
--- Benchmark Results ---
  ColorTracker (green)                  ~300+ FPS
  ColorTracker (red)                    ~300+ FPS
  FaceTracker                           ~100+ FPS
```

## Project Structure

```
computer-vision-tracker/
├── src/
│   ├── __init__.py
│   ├── tracker_base.py       # Abstract tracker interface
│   ├── color_tracker.py      # HSV-based color tracking
│   ├── face_tracker.py       # Haar cascade face + eye detection
│   ├── threaded_capture.py   # Background-thread frame capture
│   └── fps_counter.py        # Sliding-window FPS measurement
├── main.py                   # CLI entry point
├── benchmark.py              # Headless performance benchmark
├── requirements.txt
└── .gitignore
```

## Requirements

- Python 3.10+
- OpenCV 4.8+
- NumPy 1.24+
- Webcam (for live tracking; benchmark works without one)
