from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from threading import RLock

from django.http import Http404
from django.urls import reverse


@dataclass
class JobRecord:
    job_id: str
    mode_key: str
    mode_label: str
    source_filename: str
    source_url: str
    state: str = "queued"
    progress: float = 0.0
    output_filename: str | None = None
    output_url: str | None = None
    artifact_filename: str | None = None
    artifact_url: str | None = None
    error: str | None = None
    messages: list[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    processed_frames: int = 0
    detection_events: int = 0

    def public_payload(self) -> dict:
        return {
            "job_id": self.job_id,
            "mode_key": self.mode_key,
            "mode_label": self.mode_label,
            "source_filename": self.source_filename,
            "source_url": self.source_url,
            "state": self.state,
            "progress": self.progress,
            "progress_percent": int(self.progress * 100),
            "output_filename": self.output_filename,
            "output_url": self.output_url,
            "artifact_filename": self.artifact_filename,
            "artifact_url": self.artifact_url,
            "error": self.error,
            "messages": self.messages,
            "processed_frames": self.processed_frames,
            "detection_events": self.detection_events,
            "status_url": reverse("video-job-status", kwargs={"job_id": self.job_id}),
        }


_JOBS: dict[str, JobRecord] = {}
_LOCK = RLock()


def create_job(record: JobRecord) -> JobRecord:
    with _LOCK:
        _JOBS[record.job_id] = record
        return record


def update_job(job_id: str, **fields) -> JobRecord:
    with _LOCK:
        if job_id not in _JOBS:
            raise Http404("Job not found.")
        record = _JOBS[job_id]
        for key, value in fields.items():
            setattr(record, key, value)
        record.updated_at = datetime.utcnow()
        return record


def get_job(job_id: str) -> JobRecord:
    with _LOCK:
        if job_id not in _JOBS:
            raise Http404("Job not found.")
        return _JOBS[job_id]
