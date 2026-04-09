from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import cv2
from django.conf import settings
from django.core.files.uploadedfile import UploadedFile
from django.utils.text import slugify

from apps.vision.services.artifacts import MediaAsset
from apps.vision.services.utils import normalized_suffix


@dataclass(frozen=True)
class StoredMedia:
    absolute_path: Path
    relative_name: str
    url_path: str

    def as_media_asset(self) -> MediaAsset:
        return MediaAsset(name=self.relative_name, url=self.url_path)


def _media_root() -> Path:
    return Path(settings.BASE_DIR) / "media"


def generated_media_dir() -> Path:
    path = _media_root() / "generated_media"
    path.mkdir(parents=True, exist_ok=True)
    return path


def source_videos_dir() -> Path:
    path = _media_root() / "source_videos"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _unique_name(original_name: str, prefix: str, fallback_suffix: str) -> str:
    safe_stem = slugify(Path(original_name).stem) or "upload"
    suffix = normalized_suffix(original_name, fallback=fallback_suffix)
    return f"{prefix}-{safe_stem}-{uuid4().hex[:12]}{suffix}"


def save_uploaded_source_video(uploaded_file: UploadedFile) -> StoredMedia:
    relative_name = _unique_name(uploaded_file.name, "source", ".mp4")
    absolute_path = source_videos_dir() / relative_name
    with absolute_path.open("wb") as destination:
        for chunk in uploaded_file.chunks():
            destination.write(chunk)
    return StoredMedia(
        absolute_path=absolute_path,
        relative_name=relative_name,
        url_path=f"/source-videos/{relative_name}/",
    )


def save_bytes_to_generated(data: bytes, original_name: str, prefix: str) -> StoredMedia:
    relative_name = _unique_name(original_name, prefix, ".jpg")
    absolute_path = generated_media_dir() / relative_name
    absolute_path.write_bytes(data)
    return StoredMedia(
        absolute_path=absolute_path,
        relative_name=relative_name,
        url_path=f"/generated-media/{relative_name}/",
    )


def save_cv_image_to_generated(image_bgr, original_name: str, prefix: str) -> StoredMedia:
    relative_name = _unique_name(original_name, prefix, ".jpg")
    absolute_path = generated_media_dir() / relative_name
    if not cv2.imwrite(str(absolute_path), image_bgr):
        raise RuntimeError("Failed to write generated image.")
    return StoredMedia(
        absolute_path=absolute_path,
        relative_name=relative_name,
        url_path=f"/generated-media/{relative_name}/",
    )


def reserve_generated_output(original_name: str, prefix: str, fallback_suffix: str) -> StoredMedia:
    relative_name = _unique_name(original_name, prefix, fallback_suffix)
    return StoredMedia(
        absolute_path=generated_media_dir() / relative_name,
        relative_name=relative_name,
        url_path=f"/generated-media/{relative_name}/",
    )


def save_json_artifact(payload: dict, original_name: str, prefix: str) -> StoredMedia:
    slot = reserve_generated_output(original_name, prefix, ".json")
    slot.absolute_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return slot


def generated_media_path(filename: str) -> Path:
    return generated_media_dir() / Path(filename).name


def source_video_path(filename: str) -> Path:
    return source_videos_dir() / Path(filename).name
