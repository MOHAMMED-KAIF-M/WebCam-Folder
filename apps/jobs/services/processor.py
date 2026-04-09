from __future__ import annotations

import cv2

from apps.vision.services.action import estimate_motion
from apps.vision.services.artifacts import VideoPipelineSummary
from apps.vision.services.detectors import run_image_detector
from apps.vision.services.detection_modes import get_detection_mode
from apps.vision.services.overlays import draw_detections
from apps.vision.services.video_filters import apply_video_filter

from .runtime_state import update_job
from .storage import reserve_generated_output, save_json_artifact


def process_video_job(
    *,
    job_id: str,
    source_asset,
    mode_key: str,
    filter_style: str,
) -> VideoPipelineSummary:
    capture = cv2.VideoCapture(str(source_asset.absolute_path))
    if not capture.isOpened():
        raise RuntimeError("The uploaded video could not be opened.")

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 24.0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError("The uploaded video did not expose valid frame dimensions.")

    output_asset = reserve_generated_output(source_asset.relative_name, f"{mode_key}-processed", ".mp4")
    writer = cv2.VideoWriter(
        str(output_asset.absolute_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError("Video writer initialization failed.")

    processed_frames = 0
    detection_events = 0
    previous_gray = None
    messages: list[str] = []
    last_motion_label = "warming up"

    try:
        while True:
            has_frame, frame = capture.read()
            if not has_frame:
                break

            processed_frames += 1
            banner_lines = [f"Mode: {get_detection_mode(mode_key).label}"]

            if mode_key == "action":
                previous_gray, motion_score, motion_label = estimate_motion(previous_gray, frame)
                last_motion_label = motion_label
                if motion_score >= 0.05:
                    detection_events += 1
                banner_lines.extend(
                    [
                        f"Motion: {motion_label}",
                        f"Score: {motion_score:.3f}",
                    ]
                )
                annotated = draw_detections(frame, [], banner_lines=banner_lines)
            else:
                run = run_image_detector(mode_key, frame)
                detection_events += len(run.detections)
                if run.messages:
                    messages = run.messages
                banner_lines.append(f"Detections: {len(run.detections)}")
                annotated = draw_detections(frame, run.detections, banner_lines=banner_lines)

            filtered = apply_video_filter(annotated, filter_style)
            writer.write(filtered)

            if processed_frames == 1 or processed_frames % 10 == 0:
                progress = processed_frames / total_frames if total_frames else 0.5
                update_job(
                    job_id,
                    state="running",
                    progress=min(progress, 0.98),
                    processed_frames=processed_frames,
                    detection_events=detection_events,
                )
    finally:
        capture.release()
        writer.release()

    if mode_key == "action":
        messages = [f"Final motion state: {last_motion_label}."]

    artifact_asset = save_json_artifact(
        {
            "job_id": job_id,
            "mode_key": mode_key,
            "filter_style": filter_style,
            "processed_frames": processed_frames,
            "detection_events": detection_events,
            "source_filename": source_asset.relative_name,
            "output_filename": output_asset.relative_name,
            "messages": messages,
        },
        original_name=f"{job_id}.json",
        prefix=f"{mode_key}-artifact",
    )

    return VideoPipelineSummary(
        mode_key=mode_key,
        mode_label=get_detection_mode(mode_key).label,
        processed_frames=processed_frames,
        detection_events=detection_events,
        output_asset=output_asset.as_media_asset(),
        source_asset=source_asset.as_media_asset(),
        artifact_asset=artifact_asset.as_media_asset(),
        messages=messages,
    )
