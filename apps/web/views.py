from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass
from urllib.parse import urlencode

import cv2
import numpy as np
from PIL import Image
from django.http import HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import redirect, render
from django.urls import reverse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods

from .services.home_context import build_home_context
from .services.reference_runtime import (
    get_reference_runtime,
    peek_reference_runtime,
    preload_reference_runtime_async,
)


@dataclass(slots=True)
class UploadedFileAdapter:
    uploaded_file: object

    @property
    def filename(self) -> str:
        return str(getattr(self.uploaded_file, "name", "") or "")

    @property
    def content_type(self) -> str:
        return str(getattr(self.uploaded_file, "content_type", "") or "")

    def save(self, destination: str) -> None:
        with open(destination, "wb") as handle:
            for chunk in self.uploaded_file.chunks():
                handle.write(chunk)


def _runtime():
    return get_reference_runtime()


def _base_context(selected_mode: str | None = None, **extra) -> dict:
    runtime = _runtime()
    page_defaults = {
        "result": None,
        "result_video_url": None,
        "result_video_mime": "video/mp4",
        "result_json_url": None,
        "source_video_url": None,
        "video_overlay_frames": [],
        "video_overlay_width": None,
        "video_overlay_height": None,
        "media_type": "image",
        "media_label": "Image",
        "video_job_id": None,
        "job_status": None,
        "job_message": None,
        "detections": [],
        "detection_count": 0,
        "image_width": None,
        "image_height": None,
        "phase1_output": None,
        "frames_processed": None,
        "video_total_frames": None,
        "video_fps": None,
        "artifact_filter_applied": False,
        "artifact_source_mode": None,
        "artifact_source_mode_label": None,
        "error": None,
    }
    page_defaults.update(runtime.make_json_compatible(extra))
    context = runtime.get_template_context(selected_mode=selected_mode, **page_defaults)
    job_id = context.get("video_job_id")
    context["video_job_status_url"] = (
        reverse("video_job_status", kwargs={"job_id": job_id})
        if job_id
        else None
    )
    return context


def _render_webcam_template(
    request: HttpRequest,
    template_name: str,
    selected_mode: str | None = None,
    status: int = 200,
    **extra,
) -> HttpResponse:
    return render(
        request,
        template_name,
        _base_context(selected_mode=selected_mode, **extra),
        status=status,
        using="webcam_jinja",
    )


def _redirect_to_image_detection(selected_mode: str, job_id: str) -> HttpResponse:
    target = reverse("image_detection")
    query = urlencode({"mode": selected_mode, "job_id": job_id})
    return redirect(f"{target}?{query}")


def _load_json_body(request: HttpRequest) -> dict:
    if not request.body:
        return {}
    return json.loads(request.body.decode("utf-8"))


def _decode_base64_image(image_payload: str) -> np.ndarray:
    encoded = image_payload.split(",", 1)[1] if "," in image_payload else image_payload
    image = Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB")
    return np.array(image)


def index(request: HttpRequest) -> HttpResponse:
    selected_mode = None
    runtime = peek_reference_runtime()
    if runtime is None:
        preload_reference_runtime_async()
        context = build_home_context(selected_mode=selected_mode)
    else:
        context = runtime.get_template_context(selected_mode=selected_mode)
    return render(request, "index.html", context, using="webcam_jinja")


def image_detection(request: HttpRequest) -> HttpResponse:
    runtime = _runtime()
    job_id = request.GET.get("job_id")
    selected_mode = request.GET.get("mode") if job_id else None

    if job_id and job_id in runtime.VIDEO_JOBS:
        job_payload = dict(runtime.VIDEO_JOBS[job_id])
        if (
            job_payload.get("media_type") == "video"
            and job_payload.get("job_status") == "completed"
        ):
            artifact = runtime.load_video_artifact(job_payload)
            if artifact is not None:
                compatible_modes = runtime.filterable_detection_modes_for_artifact(artifact)
                compatible_mode_keys = [mode["key"] for mode in compatible_modes]
                source_mode = artifact.get("selected_mode")
                if selected_mode not in compatible_mode_keys:
                    if source_mode in compatible_mode_keys:
                        selected_mode = source_mode
                    elif compatible_mode_keys:
                        selected_mode = compatible_mode_keys[0]
                if selected_mode in compatible_mode_keys:
                    filtered_payload = runtime.build_filtered_video_job_payload(
                        job_payload,
                        artifact,
                        selected_mode,
                    )
                    filtered_payload.pop("selected_mode", None)
                    return _render_webcam_template(
                        request,
                        "detect_result.html",
                        selected_mode=selected_mode,
                        available_detection_modes=compatible_modes,
                        **filtered_payload,
                    )

        job_payload.pop("selected_mode", None)
        return _render_webcam_template(
            request,
            "detect_result.html",
            selected_mode=selected_mode,
            **job_payload,
        )

    return _render_webcam_template(
        request,
        "detect_result.html",
        selected_mode=selected_mode,
    )


@csrf_exempt
@require_http_methods(["POST"])
def detect(request: HttpRequest) -> HttpResponse:
    runtime = _runtime()
    image_np = None
    selected_mode = runtime.default_detection_mode()
    display_width = None
    display_height = None

    try:
        is_json = request.content_type.split(";", 1)[0].lower() == "application/json"
        payload = _load_json_body(request) if is_json else {
            "detection_mode": request.POST.get("detection_mode"),
            "model_type": request.POST.get("model_type"),
        }
        selected_mode = runtime.resolve_mode(payload)

        if is_json:
            display_width = payload.get("display_width")
            display_height = payload.get("display_height")
            image_payload = payload.get("image")
            if image_payload:
                image_np = _decode_base64_image(image_payload)
        else:
            source_video_job_id = (request.POST.get("source_video_job_id") or "").strip()
            if source_video_job_id:
                job_id = runtime.start_video_job_from_existing(source_video_job_id, selected_mode)
                return _redirect_to_image_detection(selected_mode, job_id)

            uploaded_file = request.FILES.get("file")
            if uploaded_file is None:
                return _render_webcam_template(
                    request,
                    "detect_result.html",
                    selected_mode=selected_mode,
                    error="No file uploaded",
                )

            adapted_file = UploadedFileAdapter(uploaded_file)
            if not adapted_file.filename:
                return _render_webcam_template(
                    request,
                    "detect_result.html",
                    selected_mode=selected_mode,
                    error="No file selected",
                )

            upload_media_type = runtime.get_upload_media_type(adapted_file)
            if upload_media_type == "video":
                job_id = runtime.start_video_job(adapted_file, selected_mode)
                return _redirect_to_image_detection(selected_mode, job_id)
            if upload_media_type != "image":
                return _render_webcam_template(
                    request,
                    "detect_result.html",
                    selected_mode=selected_mode,
                    error="Unsupported file type. Upload an image or a video.",
                )

            image = Image.open(io.BytesIO(uploaded_file.read())).convert("RGB")
            image_np = np.array(image)

        if image_np is None:
            return JsonResponse({"error": "No image provided"}, status=400)

        phase1_output = runtime.run_phase1_pipeline(
            selected_mode,
            image_np,
            display_width=display_width,
            display_height=display_height,
        )
        detections = phase1_output["detections"]
        active_model_label = runtime.DETECTION_MODES[selected_mode]["label"]

        if is_json:
            return JsonResponse(
                runtime.make_json_compatible(
                    {
                        **phase1_output,
                        "detections": detections,
                        "model_type": selected_mode,
                        "detection_mode": selected_mode,
                        "model_label": active_model_label,
                    }
                )
            )

        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        runtime.annotate_display_detections(image_bgr, detections)
        result_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        image_height, image_width = result_rgb.shape[:2]
        buffer = io.BytesIO()
        Image.fromarray(result_rgb).save(buffer, format="JPEG")
        buffer.seek(0)
        result_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
        return _render_webcam_template(
            request,
            "detect_result.html",
            selected_mode=selected_mode,
            result=result_base64,
            media_type="image",
            media_label="Image",
            detections=detections,
            detection_count=len(detections),
            image_width=image_width,
            image_height=image_height,
            phase1_output=phase1_output,
        )
    except Exception as exc:
        if request.content_type.split(";", 1)[0].lower() == "application/json":
            return JsonResponse({"error": str(exc)}, status=500)
        return _render_webcam_template(
            request,
            "detect_result.html",
            selected_mode=selected_mode,
            error=str(exc),
        )
