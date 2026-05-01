import cv2
import numpy as np
from src.tracker_base import TrackerBase


class FaceTracker(TrackerBase):
    def __init__(self):
        self._face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )
        if self._face_cascade.empty():
            raise RuntimeError("Failed to load face cascade classifier")

    def process(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = self._face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
        )

        output = frame.copy()

        for (x, y, w, h) in faces:
            cx, cy = x + w // 2, y + h // 2
            cv2.rectangle(output, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.circle(output, (cx, cy), 4, (0, 255, 255), -1)
            cv2.putText(output, f"Face ({cx},{cy})",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

            roi_gray = gray[y:y + h, x:x + w]
            roi_color = output[y:y + h, x:x + w]
            eyes = self._eye_cascade.detectMultiScale(
                roi_gray, scaleFactor=1.1, minNeighbors=10
            )
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 1)

        cv2.putText(output, f"Faces: {len(faces)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        return output
