from __future__ import annotations

from uuid import uuid4

from django.db import models


def _record_id() -> str:
    return uuid4().hex


class DetectionRecord(models.Model):
    MEDIA_TYPE_IMAGE = "image"
    MEDIA_TYPE_VIDEO = "video"
    MEDIA_TYPE_LIVE = "live"
    MEDIA_TYPE_CHOICES = (
        (MEDIA_TYPE_IMAGE, "Image"),
        (MEDIA_TYPE_VIDEO, "Video"),
        (MEDIA_TYPE_LIVE, "Live"),
    )

    STATUS_PROCESSING = "processing"
    STATUS_COMPLETED = "completed"
    STATUS_FAILED = "failed"
    STATUS_CHOICES = (
        (STATUS_PROCESSING, "Processing"),
        (STATUS_COMPLETED, "Completed"),
        (STATUS_FAILED, "Failed"),
    )

    record_id = models.CharField(
        primary_key=True,
        max_length=32,
        default=_record_id,
        editable=False,
    )
    media_type = models.CharField(
        max_length=16,
        choices=MEDIA_TYPE_CHOICES,
        default=MEDIA_TYPE_IMAGE,
        db_index=True,
    )
    selected_mode = models.CharField(max_length=64, db_index=True)
    selected_mode_label = models.CharField(max_length=128, blank=True)
    job_status = models.CharField(
        max_length=32,
        choices=STATUS_CHOICES,
        default=STATUS_COMPLETED,
        db_index=True,
    )
    job_message = models.TextField(blank=True)
    source_media_name = models.CharField(max_length=255, blank=True)
    source_media_original_name = models.CharField(max_length=255, blank=True)
    source_media_path = models.TextField(blank=True)
    source_origin_record_id = models.CharField(max_length=32, blank=True, db_index=True)
    result_media_url = models.TextField(blank=True)
    result_media_mime = models.CharField(max_length=64, blank=True)
    result_json_url = models.TextField(blank=True)
    detection_count = models.PositiveIntegerField(default=0)
    image_width = models.PositiveIntegerField(null=True, blank=True)
    image_height = models.PositiveIntegerField(null=True, blank=True)
    frames_processed = models.PositiveIntegerField(null=True, blank=True)
    video_total_frames = models.PositiveIntegerField(null=True, blank=True)
    video_fps = models.FloatField(null=True, blank=True)
    payload = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-updated_at"]
        indexes = [
            models.Index(fields=["media_type", "created_at"]),
            models.Index(fields=["selected_mode", "created_at"]),
            models.Index(fields=["job_status", "updated_at"]),
        ]

    def __str__(self) -> str:
        return f"{self.record_id} [{self.media_type}:{self.selected_mode}]"
