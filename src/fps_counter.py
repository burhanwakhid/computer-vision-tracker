import cv2
import time
import numpy as np
from collections import deque


class FPSCounter:
    def __init__(self, window_size: int = 30):
        self._timestamps: deque = deque(maxlen=window_size)

    def update(self):
        self._timestamps.append(time.monotonic())

    @property
    def fps(self) -> float:
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed == 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed

    def draw(self, frame: np.ndarray):
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
