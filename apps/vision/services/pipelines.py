from __future__ import annotations

from django.core.files.uploadedfile import UploadedFile

from apps.jobs.services.storage import (
    save_bytes_to_generated,
    save_cv_image_to_generated,
)

from .artifacts import ImagePipelineResult
from .detectors import run_image_detector
from .detection_modes import get_detection_mode
from .overlays import draw_detections
from .utils import decode_image


def run_image_pipeline(uploaded_file: UploadedFile, mode_key: str) -> ImagePipelineResult:
    image_bytes = uploaded_file.read()
    image_bgr = decode_image(image_bytes)
    run = run_image_detector(mode_key, image_bgr)
    annotated_bgr = draw_detections(
        image_bgr,
        run.detections,
        banner_lines=[
            f"Mode: {run.mode_label}",
            f"Detections: {len(run.detections)}",
            f"Time: {run.processing_ms} ms",
        ],
    )

    original_asset = save_bytes_to_generated(image_bytes, uploaded_file.name, prefix="original")
    annotated_asset = save_cv_image_to_generated(annotated_bgr, uploaded_file.name, prefix="annotated")
    mode = get_detection_mode(mode_key)

    return ImagePipelineResult(
        mode_key=mode.key,
        mode_label=mode.label,
        detections=[detection.as_dict() for detection in run.detections],
        messages=run.messages,
        processing_ms=run.processing_ms,
        detection_count=len(run.detections),
        original_asset=original_asset.as_media_asset(),
        annotated_asset=annotated_asset.as_media_asset(),
        model_artifacts=run.model_artifacts,
    )
