from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DetectionModeDefinition:
    key: str
    label: str
    description: str
    supports_image: bool = True
    supports_video: bool = True


_MODES = [
    DetectionModeDefinition("face", "Face Detection", "OpenCV face bounding boxes with annotated output."),
    DetectionModeDefinition("human", "Human Detection", "HOG-based person localization for quick video and image scans."),
    DetectionModeDefinition("object", "Object Detection", "Artifact-aware object pipeline placeholder ready for model-specific loaders."),
    DetectionModeDefinition("emotion", "Emotion Detection", "Face-region output wired for a future emotion classifier."),
    DetectionModeDefinition("action", "Action Detection", "Motion-intensity scoring for uploaded videos."),
    DetectionModeDefinition("pose", "Pose Detection", "Person-region detection with a hook for full keypoint models."),
]

_MODE_LOOKUP = {mode.key: mode for mode in _MODES}


def list_detection_modes() -> list[DetectionModeDefinition]:
    return list(_MODES)


def detection_mode_choices() -> list[tuple[str, str]]:
    return [(mode.key, f"{mode.label} - {mode.description}") for mode in _MODES]


def get_detection_mode(mode_key: str) -> DetectionModeDefinition:
    return _MODE_LOOKUP.get(mode_key, _MODE_LOOKUP["face"])
