from __future__ import annotations

import numpy as np

from .artifacts import Detection
from .human import detect_people


def detect_pose_regions(image_bgr: np.ndarray, model_artifacts: list[str]) -> tuple[list[Detection], list[str]]:
    detections = detect_people(image_bgr)
    messages = [
        "Pose keypoints require a dedicated pose model; this build currently exposes person regions as the handoff point.",
    ]
    if model_artifacts:
        messages.append("Pose model artifacts were discovered and can be attached to this pipeline later.")
    return detections, messages
