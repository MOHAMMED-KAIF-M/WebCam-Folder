from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class MediaAsset:
    name: str
    url: str


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]
    meta: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": self.confidence,
            "bbox": self.bbox,
            "meta": self.meta,
        }


@dataclass
class DetectionRun:
    mode_key: str
    mode_label: str
    detections: list[Detection]
    messages: list[str] = field(default_factory=list)
    processing_ms: int = 0
    model_artifacts: list[str] = field(default_factory=list)


@dataclass
class ImagePipelineResult:
    mode_key: str
    mode_label: str
    detections: list[dict[str, Any]]
    messages: list[str]
    processing_ms: int
    detection_count: int
    original_asset: MediaAsset
    annotated_asset: MediaAsset
    model_artifacts: list[str]


@dataclass
class VideoPipelineSummary:
    mode_key: str
    mode_label: str
    processed_frames: int
    detection_events: int
    output_asset: MediaAsset
    source_asset: MediaAsset
    artifact_asset: MediaAsset | None
    messages: list[str]
