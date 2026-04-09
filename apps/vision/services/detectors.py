from __future__ import annotations

from time import perf_counter

import numpy as np

from .action import detect_actions
from .artifacts import DetectionRun
from .detection_modes import get_detection_mode
from .emotion import detect_emotions
from .face import detect_faces
from .human import detect_people
from .model_registry import get_model_artifacts
from .object import detect_objects
from .pose import detect_pose_regions


def run_image_detector(mode_key: str, image_bgr: np.ndarray) -> DetectionRun:
    mode = get_detection_mode(mode_key)
    artifacts = get_model_artifacts(mode_key)
    messages: list[str] = []

    started = perf_counter()

    if mode_key == "face":
        detections = detect_faces(image_bgr)
    elif mode_key == "human":
        detections = detect_people(image_bgr)
    elif mode_key == "object":
        detections, messages = detect_objects(image_bgr, artifacts)
    elif mode_key == "emotion":
        detections, messages = detect_emotions(image_bgr, artifacts)
    elif mode_key == "action":
        detections, messages = detect_actions(image_bgr, artifacts)
    elif mode_key == "pose":
        detections, messages = detect_pose_regions(image_bgr, artifacts)
    else:
        detections = detect_faces(image_bgr)
        messages.append("Unknown mode requested, defaulted to face detection.")

    processing_ms = int((perf_counter() - started) * 1000)
    if not detections:
        messages.append("No detections were produced for this input.")

    return DetectionRun(
        mode_key=mode.key,
        mode_label=mode.label,
        detections=detections,
        messages=messages,
        processing_ms=processing_ms,
        model_artifacts=artifacts,
    )
