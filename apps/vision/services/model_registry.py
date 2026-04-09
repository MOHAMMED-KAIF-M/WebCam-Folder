from __future__ import annotations

from pathlib import Path

from django.conf import settings

from .detection_modes import get_detection_mode, list_detection_modes

MODEL_SUFFIXES = {
    ".pt",
    ".pth",
    ".onnx",
    ".pb",
    ".tflite",
    ".weights",
    ".cfg",
    ".h5",
    ".json",
    ".yaml",
    ".yml",
    ".xml",
    ".bin",
    ".txt",
}


def _candidate_roots(mode_key: str) -> list[Path]:
    base_dir = Path(settings.BASE_DIR)
    return [
        base_dir / "mod" / mode_key,
        base_dir / "mod",
        base_dir / "legacy_yolov5",
    ]


def get_model_artifacts(mode_key: str) -> list[str]:
    matches: list[str] = []
    seen: set[Path] = set()

    for root in _candidate_roots(mode_key):
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() not in MODEL_SUFFIXES:
                continue
            lowered_name = path.name.lower()
            if root.name == mode_key or mode_key in lowered_name or root.name in {"mod", "legacy_yolov5"}:
                resolved = path.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    matches.append(str(path.relative_to(settings.BASE_DIR)))

    return sorted(matches)


def registry_overview() -> list[dict]:
    rows = []
    for mode in list_detection_modes():
        artifacts = get_model_artifacts(mode.key)
        rows.append(
            {
                "key": mode.key,
                "label": mode.label,
                "artifacts": artifacts,
                "artifact_count": len(artifacts),
                "description": get_detection_mode(mode.key).description,
            }
        )
    return rows
