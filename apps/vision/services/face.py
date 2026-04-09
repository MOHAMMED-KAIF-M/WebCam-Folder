from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .artifacts import Detection

_CASCADE: cv2.CascadeClassifier | None = None


def _get_cascade() -> cv2.CascadeClassifier:
    global _CASCADE
    if _CASCADE is None:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        classifier = cv2.CascadeClassifier(str(cascade_path))
        if classifier.empty():
            raise RuntimeError("OpenCV face cascade failed to load.")
        _CASCADE = classifier
    return _CASCADE


def detect_faces(image_bgr: np.ndarray) -> list[Detection]:
    classifier = _get_cascade()
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    faces = classifier.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(32, 32))
    detections: list[Detection] = []
    for (x, y, w, h) in faces:
        detections.append(
            Detection(
                label="face",
                confidence=0.78,
                bbox=(int(x), int(y), int(x + w), int(y + h)),
            )
        )
    return detections
