from __future__ import annotations

import cv2
import numpy as np

from .artifacts import Detection

_HOG: cv2.HOGDescriptor | None = None


def _get_hog() -> cv2.HOGDescriptor:
    global _HOG
    if _HOG is None:
        descriptor = cv2.HOGDescriptor()
        descriptor.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        _HOG = descriptor
    return _HOG


def detect_people(image_bgr: np.ndarray) -> list[Detection]:
    hog = _get_hog()
    boxes, weights = hog.detectMultiScale(
        image_bgr,
        winStride=(8, 8),
        padding=(16, 16),
        scale=1.05,
    )

    detections: list[Detection] = []
    for (x, y, w, h), weight in zip(boxes, weights):
        confidence = float(weight)
        if confidence < 0.3:
            continue
        detections.append(
            Detection(
                label="person",
                confidence=min(confidence, 0.99),
                bbox=(int(x), int(y), int(x + w), int(y + h)),
            )
        )
    return detections
