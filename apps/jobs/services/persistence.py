from __future__ import annotations

from typing import Any

from django.db import close_old_connections

from apps.jobs.models import DetectionRecord


def _blank_to_none(value: Any) -> Any:
    return value if value not in ("", None) else None


def _payload_fields(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "media_type": payload.get("media_type") or DetectionRecord.MEDIA_TYPE_IMAGE,
        "selected_mode": payload.get("selected_mode") or "combined",
        "selected_mode_label": payload.get("selected_mode_label") or "",
        "job_status": payload.get("job_status") or DetectionRecord.STATUS_COMPLETED,
        "job_message": payload.get("job_message") or "",
        "source_media_name": (
            payload.get("source_media_name")
            or payload.get("source_video_filename")
            or ""
        ),
        "source_media_original_name": (
            payload.get("source_media_original_name")
            or payload.get("source_video_original_name")
            or ""
        ),
        "source_media_path": (
            payload.get("source_media_path")
            or payload.get("source_video_path")
            or ""
        ),
        "source_origin_record_id": (
            payload.get("source_origin_record_id")
            or payload.get("source_video_origin_job_id")
            or ""
        ),
        "result_media_url": (
            payload.get("result_media_url")
            or payload.get("result_video_url")
            or payload.get("result_image_url")
            or ""
        ),
        "result_media_mime": (
            payload.get("result_media_mime")
            or payload.get("result_video_mime")
            or ""
        ),
        "result_json_url": payload.get("result_json_url") or "",
        "detection_count": int(payload.get("detection_count") or 0),
        "image_width": _blank_to_none(payload.get("image_width")),
        "image_height": _blank_to_none(payload.get("image_height")),
        "frames_processed": _blank_to_none(payload.get("frames_processed")),
        "video_total_frames": _blank_to_none(payload.get("video_total_frames")),
        "video_fps": _blank_to_none(payload.get("video_fps")),
        "payload": payload,
    }


def upsert_detection_record(record_id: str, payload: dict[str, Any]) -> DetectionRecord:
    close_old_connections()
    try:
        defaults = _payload_fields(payload)
        record, _ = DetectionRecord.objects.update_or_create(
            record_id=record_id,
            defaults=defaults,
        )
        return record
    finally:
        close_old_connections()


def get_detection_record_payload(record_id: str) -> dict[str, Any] | None:
    close_old_connections()
    try:
        record = (
            DetectionRecord.objects.filter(record_id=record_id)
            .only("payload")
            .first()
        )
        if record is None:
            return None
        return dict(record.payload or {})
    finally:
        close_old_connections()


def detection_record_exists(record_id: str) -> bool:
    close_old_connections()
    try:
        return DetectionRecord.objects.filter(record_id=record_id).exists()
    finally:
        close_old_connections()
