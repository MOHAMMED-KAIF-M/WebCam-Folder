from __future__ import annotations

import cv2
import numpy as np

from .artifacts import Detection


def detect_actions(image_bgr: np.ndarray, model_artifacts: list[str]) -> tuple[list[Detection], list[str]]:
    del image_bgr
    messages = [
        "Image-based action recognition is not enabled without the original temporal model pipeline.",
    ]
    if model_artifacts:
        messages.append("Action model artifacts were found and can be integrated later.")
    return [], messages


def estimate_motion(previous_gray: np.ndarray | None, frame_bgr: np.ndarray) -> tuple[np.ndarray, float, str]:
    current_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    if previous_gray is None:
        return current_gray, 0.0, "warming up"

    delta = cv2.absdiff(previous_gray, current_gray)
    score = float(delta.mean() / 255.0)

    if score >= 0.12:
        label = "high motion"
    elif score >= 0.05:
        label = "moderate motion"
    else:
        label = "still"

    return current_gray, score, label
