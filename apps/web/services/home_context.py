from __future__ import annotations

DEFAULT_MODE = "combined"

AVAILABLE_DETECTION_MODES = [
    {"key": "combined", "label": "Phase 1 Scene Understanding"},
    {"key": "human", "label": "Human Detection"},
    {"key": "face", "label": "Face Detection"},
    {"key": "human_face_emotion", "label": "Human + Face + Emotion Detection"},
    {"key": "action", "label": "Action Detection"},
    {"key": "pose", "label": "Pose Detection (Keypoint R-CNN)"},
    {"key": "object", "label": "Object Detection"},
]

_MODE_LABELS = {
    mode["key"]: mode["label"]
    for mode in AVAILABLE_DETECTION_MODES
}


def build_home_context(selected_mode: str | None = None) -> dict:
    active_mode = selected_mode if selected_mode in _MODE_LABELS else DEFAULT_MODE
    return {
        "available_detection_modes": AVAILABLE_DETECTION_MODES,
        "selected_mode": active_mode,
        "active_model_label": _MODE_LABELS[active_mode],
        "model_load_errors": {},
    }
