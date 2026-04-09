from django.urls import path

from . import views

urlpatterns = [
    path("video-job-status/<str:job_id>", views.video_job_status, name="video_job_status"),
    path("generated-media/<path:filename>", views.generated_media, name="generated_media"),
    path("source-videos/<path:filename>", views.source_video, name="source_video"),
]
