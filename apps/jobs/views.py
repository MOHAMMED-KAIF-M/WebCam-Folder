from django.http import FileResponse, Http404, JsonResponse
from django.views.decorators.http import require_GET

from apps.web.services.reference_runtime import get_reference_runtime


@require_GET
def video_job_status(request, job_id: str) -> JsonResponse:
    runtime = get_reference_runtime()
    job = runtime.get_detection_record(job_id)
    if job is None:
        return JsonResponse({"error": "Video job not found."}, status=404)
    return JsonResponse(runtime.make_json_compatible(job))


def _serve_file(root, filename: str) -> FileResponse:
    root_path = root.resolve()
    requested_path = (root_path / filename).resolve()
    try:
        requested_path.relative_to(root_path)
    except ValueError as exc:
        raise Http404("File not found.") from exc

    if not requested_path.exists() or not requested_path.is_file():
        raise Http404("File not found.")
    return FileResponse(requested_path.open("rb"), as_attachment=False)


@require_GET
def generated_media(request, filename: str) -> FileResponse:
    runtime = get_reference_runtime()
    return _serve_file(runtime.GENERATED_MEDIA_DIR, filename)


@require_GET
def source_video(request, filename: str) -> FileResponse:
    runtime = get_reference_runtime()
    return _serve_file(runtime.VIDEO_UPLOAD_DIR, filename)
