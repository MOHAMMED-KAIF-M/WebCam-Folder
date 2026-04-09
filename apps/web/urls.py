from django.urls import path

from . import views

urlpatterns = [
    path("", views.upload_view, name="index"),
    path("upload", views.upload_view, name="upload"),
    path("inference", views.inference_view, name="inference"),
    path("inference/<str:job_id>", views.inference_detail_view, name="inference_detail"),
    path("detect", views.detect, name="detect"),
    # Legacy redirect — old /image-detection route
    path("image-detection", views.image_detection_redirect, name="image_detection"),
]
