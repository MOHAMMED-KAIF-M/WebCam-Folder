from django import forms

from apps.vision.services.detection_modes import detection_mode_choices

VIDEO_FILTER_CHOICES = [
    ("annotate", "Annotated output"),
    ("grayscale", "Grayscale"),
    ("edges", "Edge highlight"),
]


class DetectionForm(forms.Form):
    mode = forms.ChoiceField(
        choices=detection_mode_choices(),
        label="Detection mode",
    )
    image_file = forms.ImageField(
        required=False,
        label="Upload image",
        widget=forms.ClearableFileInput(attrs={"accept": "image/*"}),
    )
    video_file = forms.FileField(
        required=False,
        label="Upload video",
        widget=forms.ClearableFileInput(attrs={"accept": "video/*"}),
    )
    video_filter = forms.ChoiceField(
        choices=VIDEO_FILTER_CHOICES,
        required=False,
        initial="annotate",
        label="Video filter",
    )

    def clean(self):
        cleaned_data = super().clean()
        image_file = cleaned_data.get("image_file")
        video_file = cleaned_data.get("video_file")

        if not image_file and not video_file:
            raise forms.ValidationError("Upload an image or a video.")

        if image_file and video_file:
            raise forms.ValidationError("Upload either an image or a video, not both.")

        return cleaned_data
