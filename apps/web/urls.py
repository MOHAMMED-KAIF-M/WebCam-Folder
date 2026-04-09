from django.urls import path

from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("image-detection", views.image_detection, name="image_detection"),
    path("detect", views.detect, name="detect"),
]
