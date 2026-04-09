from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from django.core.files.uploadedfile import UploadedFile

from apps.vision.services.detection_modes import get_detection_mode

from .processor import process_video_job
from .runtime_state import JobRecord, create_job, get_job, update_job
from .storage import save_uploaded_source_video

_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="video-jobs")


def create_video_job(uploaded_file: UploadedFile, *, mode_key: str, filter_style: str) -> JobRecord:
    source_asset = save_uploaded_source_video(uploaded_file)
    mode = get_detection_mode(mode_key)
    job_id = uuid4().hex
    job = create_job(
        JobRecord(
            job_id=job_id,
            mode_key=mode.key,
            mode_label=mode.label,
            source_filename=source_asset.relative_name,
            source_url=source_asset.url_path,
        )
    )

    _EXECUTOR.submit(_run_job, job_id, source_asset, mode.key, filter_style)
    return job


def _run_job(job_id, source_asset, mode_key: str, filter_style: str) -> None:
    update_job(job_id, state="running", progress=0.02)
    try:
        summary = process_video_job(
            job_id=job_id,
            source_asset=source_asset,
            mode_key=mode_key,
            filter_style=filter_style,
        )
        update_job(
            job_id,
            state="completed",
            progress=1.0,
            output_filename=summary.output_asset.name,
            output_url=summary.output_asset.url,
            artifact_filename=summary.artifact_asset.name if summary.artifact_asset else None,
            artifact_url=summary.artifact_asset.url if summary.artifact_asset else None,
            messages=summary.messages,
            processed_frames=summary.processed_frames,
            detection_events=summary.detection_events,
        )
    except Exception as exc:
        update_job(job_id, state="failed", progress=1.0, error=str(exc))


def get_job_or_404(job_id: str) -> JobRecord:
    return get_job(job_id)
