import cv2
import numpy as np
from src.tracker_base import TrackerBase

COLOR_RANGES = {
    "green":  ([35,  50,  50], [85,  255, 255]),
    "red":    ([0,   120, 70],  [10,  255, 255]),
    "blue":   ([100, 150, 50],  [140, 255, 255]),
    "yellow": ([20,  100, 100], [35,  255, 255]),
}


class ColorTracker(TrackerBase):
    def __init__(self, color: str = "green"):
        if color not in COLOR_RANGES:
            raise ValueError(f"Unsupported color '{color}'. Choose from: {list(COLOR_RANGES.keys())}")
        lower, upper = COLOR_RANGES[color]
        self.lower = np.array(lower, dtype=np.uint8)
        self.upper = np.array(upper, dtype=np.uint8)
        self.color_name = color
        self._trail: list[tuple[int, int]] = []
        self._max_trail = 30

    def process(self, frame: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower, self.upper)
        mask = cv2.erode(mask, None, iterations=2)
        mask = cv2.dilate(mask, None, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        output = frame.copy()

        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) > 500:
                x, y, w, h = cv2.boundingRect(largest)
                cx, cy = x + w // 2, y + h // 2

                cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.circle(output, (cx, cy), 5, (0, 0, 255), -1)
                cv2.putText(output, f"{self.color_name} ({cx},{cy})",
                            (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                self._trail.append((cx, cy))
                if len(self._trail) > self._max_trail:
                    self._trail.pop(0)

                for i in range(1, len(self._trail)):
                    thickness = max(1, int(np.sqrt(self._max_trail / float(i + 1)) * 2.5))
                    cv2.line(output, self._trail[i - 1], self._trail[i], (0, 0, 255), thickness)
        else:
            self._trail.clear()

        return output
