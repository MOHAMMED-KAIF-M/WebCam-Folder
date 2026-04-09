from __future__ import annotations

import numpy as np

from .artifacts import Detection
from .face import detect_faces


def detect_emotions(image_bgr: np.ndarray, model_artifacts: list[str]) -> tuple[list[Detection], list[str]]:
    detections = detect_faces(image_bgr)
    if detections:
        messages = [
            "Emotion classification is wired for a dedicated model, but only face-region fallback is available in the current workspace.",
        ]
    else:
        messages = [
            "No faces were found for the emotion fallback pipeline.",
        ]

    if model_artifacts:
        messages.append("Emotion model artifacts were discovered and can be connected to the detector later.")

    return detections, messages
