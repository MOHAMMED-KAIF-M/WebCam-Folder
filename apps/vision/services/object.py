from __future__ import annotations

import numpy as np

from .artifacts import Detection


def detect_objects(image_bgr: np.ndarray, model_artifacts: list[str]) -> tuple[list[Detection], list[str]]:
    del image_bgr
    if model_artifacts:
        return [], [
            "Object model artifacts were discovered, but the original model-specific post-processing code was not present in this workspace.",
        ]
    return [], [
        "No object model files were found under mod/object or legacy_yolov5.",
    ]
