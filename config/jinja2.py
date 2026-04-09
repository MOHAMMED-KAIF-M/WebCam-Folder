from __future__ import annotations

from urllib.parse import urlencode

from django.urls import reverse
from jinja2 import Environment

PATH_ARGUMENTS = {
    "video_job_status": {"job_id"},
    "generated_media": {"filename"},
    "source_video": {"filename"},
    "inference_detail": {"job_id"},
}


def url_for(endpoint: str, **values) -> str:
    path_args = PATH_ARGUMENTS.get(endpoint, set())
    kwargs = {
        key: value
        for key, value in values.items()
        if key in path_args and value is not None
    }
    query = {
        key: value
        for key, value in values.items()
        if key not in path_args and value is not None
    }
    url = reverse(endpoint, kwargs=kwargs or None)
    if query:
        url = f"{url}?{urlencode(query, doseq=True)}"
    return url


def environment(**options) -> Environment:
    env = Environment(**options)
    env.globals.update(
        {
            "url_for": url_for,
        }
    )
    return env
