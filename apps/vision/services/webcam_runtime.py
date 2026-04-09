"""Shared computer-vision runtime for Django views.

This module intentionally stays framework-agnostic so the active HTTP layer
remains entirely in Django.
"""

import base64
import importlib
import io
import json
import os
import sys
import threading
from datetime import datetime, timezone
from itertools import count
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
APP_ROOT = Path(__file__).resolve().parents[3]
YOLOV5_REPO = APP_ROOT / 'legacy_yolov5'
MODELS_DIR = APP_ROOT / 'mod'
LEGACY_MODELS_DIR = APP_ROOT / 'models'
FACE_CASCADE_PATH = MODELS_DIR / 'haarcascade_frontalface_default.xml'
EMOTION_MODEL_H5_PATH = MODELS_DIR / 'model.h5'
EMOTION_MODEL_SAFE_PATH = MODELS_DIR / 'model.safetensors'
EMOTION_MODEL_BIN_PATH = MODELS_DIR / 'pytorch_model.bin'
ACTION_MODEL_PATH = MODELS_DIR / 'action_best_model.pt'
ACTION_LABEL_MAP_PATH = MODELS_DIR / 'action_label_map.json'
ACTION_HF_MODEL_DIR = MODELS_DIR / 'action_hf_model'
POSE_MODEL_PATH = MODELS_DIR / 'keypointrcnn_resnet50_fpn_coco-fc266e95.pth'
LEGACY_FACE_CASCADE_PATH = APP_ROOT / 'haarcascade_frontalface_default.xml'
LEGACY_EMOTION_MODEL_H5_PATH = APP_ROOT / 'model.h5'
LEGACY_EMOTION_MODEL_SAFE_PATH = APP_ROOT / 'model.safetensors'
LEGACY_EMOTION_MODEL_BIN_PATH = APP_ROOT / 'pytorch_model.bin'
LEGACY_POSE_MODEL_PATH = APP_ROOT / 'keypointrcnn_resnet50_fpn_coco-fc266e95.pth'
EMOTION_LABELS_PATH = MODELS_DIR / 'emotion_labels.json'
LEGACY_EMOTION_LABELS_PATH = APP_ROOT / 'emotion_labels.json'
LEGACY_ACTION_MODEL_PATH = APP_ROOT / 'best_model.pt'
LEGACY_ACTION_LABEL_MAP_PATH = APP_ROOT / 'label_map.json'
ACTION_PROJECT_DIR = APP_ROOT / 'Human Action Recognition'
ACTION_OUTPUT_DIR = ACTION_PROJECT_DIR / 'outputs'
GENERATED_MEDIA_DIR = APP_ROOT / 'media' / 'generated_media'
RUNTIME_DIR = APP_ROOT / '.runtime'


def env_positive_int(name, default):
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        parsed_value = int(raw_value)
    except ValueError:
        return default
    return parsed_value if parsed_value > 0 else default


def resolve_torch_device():
    requested_device = (os.getenv('MODEL_DEVICE') or '').strip()
    if requested_device:
        try:
            resolved = torch.device(requested_device)
        except (RuntimeError, ValueError):
            resolved = torch.device('cpu')
        if resolved.type == 'cuda' and not torch.cuda.is_available():
            return torch.device('cpu')
        return resolved

    return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def device_string():
    return str(TORCH_DEVICE)


def move_to_device(value):
    if hasattr(value, 'to'):
        return value.to(TORCH_DEVICE)
    if isinstance(value, dict):
        return {key: move_to_device(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(move_to_device(item) for item in value)
    return value


def resolve_runtime_dir(env_name, default_path, fallback_path):
    configured_path = os.getenv(env_name)
    candidate_paths = [
        Path(configured_path).expanduser() if configured_path else default_path,
        fallback_path,
    ]

    for candidate in candidate_paths:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe_path = candidate / f'.write_probe_{uuid4().hex}'
            probe_path.write_text('', encoding='utf-8')
            probe_path.unlink(missing_ok=True)
            return candidate
        except OSError:
            continue

    raise RuntimeError(f'Unable to prepare a writable runtime directory for {env_name}.')

# This default order matches common FER2013-style Keras checkpoints. Override it
# by placing an emotion_labels.json file in the mod folder if needed.
EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
HUMAN_CLASS_LABELS = {'human', 'person'}
TORCH_DEVICE = resolve_torch_device()
IMAGE_FILE_EXTENSIONS = {'.bmp', '.jpeg', '.jpg', '.png', '.webp'}
VIDEO_FILE_EXTENSIONS = {'.avi', '.mkv', '.mov', '.mp4', '.mpeg', '.mpg', '.webm'}
VIDEO_MAX_INFERENCE_FRAMES = env_positive_int('VIDEO_MAX_INFERENCE_FRAMES', 90)
VIDEO_ALWAYS_INFER_FRAME_LIMIT = env_positive_int('VIDEO_ALWAYS_INFER_FRAME_LIMIT', 72)
VIDEO_SLOW_MODE_MAX_INFERENCE_FRAMES = env_positive_int('VIDEO_SLOW_MODE_MAX_INFERENCE_FRAMES', 30)
VIDEO_SLOW_MODE_ALWAYS_INFER_FRAME_LIMIT = env_positive_int('VIDEO_SLOW_MODE_ALWAYS_INFER_FRAME_LIMIT', 24)
VIDEO_MAX_PROCESSING_EDGE = env_positive_int('VIDEO_MAX_PROCESSING_EDGE', 512)
VIDEO_POSE_PROCESSING_EDGE = env_positive_int('VIDEO_POSE_PROCESSING_EDGE', 768)
VIDEO_OUTPUT_MAX_EDGE = env_positive_int('VIDEO_OUTPUT_MAX_EDGE', 512)
VIDEO_SLOW_MODES = {'combined', 'action', 'pose'}
VIDEO_TRACK_MAX_MISSED_INFERENCES = env_positive_int('VIDEO_TRACK_MAX_MISSED_INFERENCES', 6)
VIDEO_TRACK_MIN_IOU = 0.05
VIDEO_TRACK_MAX_CENTER_DISTANCE = 0.45
POSE_DETECTION_THRESHOLD = 0.5
POSE_HUMAN_MATCH_IOU_THRESHOLD = 0.25
HUMAN_POSE_VALIDATION_MIN_VISIBLE_KEYPOINTS = 3
ACTION_CROP_EXPANSION_RATIO = 0.18
FACE_PROXY_HUMAN_PAD_X_RATIO = 0.9
FACE_PROXY_HUMAN_PAD_TOP_RATIO = 0.5
FACE_PROXY_HUMAN_PAD_BOTTOM_RATIO = 3.2
COCO_PERSON_KEYPOINT_NAMES = (
    'nose',
    'left_eye',
    'right_eye',
    'left_ear',
    'right_ear',
    'left_shoulder',
    'right_shoulder',
    'left_elbow',
    'right_elbow',
    'left_wrist',
    'right_wrist',
    'left_hip',
    'right_hip',
    'left_knee',
    'right_knee',
    'left_ankle',
    'right_ankle',
)
COCO_PERSON_SKELETON_EDGES = (
    ('nose', 'left_eye'),
    ('nose', 'right_eye'),
    ('left_eye', 'left_ear'),
    ('right_eye', 'right_ear'),
    ('left_shoulder', 'right_shoulder'),
    ('left_shoulder', 'left_elbow'),
    ('left_elbow', 'left_wrist'),
    ('right_shoulder', 'right_elbow'),
    ('right_elbow', 'right_wrist'),
    ('left_shoulder', 'left_hip'),
    ('right_shoulder', 'right_hip'),
    ('left_hip', 'right_hip'),
    ('left_hip', 'left_knee'),
    ('left_knee', 'left_ankle'),
    ('right_hip', 'right_knee'),
    ('right_knee', 'right_ankle'),
)
COMBINED_CONFIDENCE_THRESHOLDS = {
    'human': 0.4,
    'object': 0.4,
}
UNCERTAINTY_THRESHOLDS = {
    'object': 0.55,
    'human': 0.55,
    'face': 0.75,
    'emotion': 0.6,
    'action': 0.6,
}
PERSON_OVERLAP_IOU_THRESHOLD = 0.55
FRAME_COUNTER = count(1)
GENERATED_MEDIA_DIR.mkdir(parents=True, exist_ok=True)
VIDEO_UPLOAD_DIR = resolve_runtime_dir(
    'VIDEO_UPLOAD_DIR',
    APP_ROOT / 'media' / 'source_videos',
    RUNTIME_DIR / 'video_uploads',
)
VIDEO_JOBS = {}
CASCADE_DETECTION_LOCK = threading.Lock()


def _detection_store():
    from apps.jobs.services.persistence import (
        detection_record_exists,
        get_detection_record_payload,
        upsert_detection_record,
    )

    return {
        'exists': detection_record_exists,
        'get': get_detection_record_payload,
        'upsert': upsert_detection_record,
    }


def persist_detection_record(record_id, payload):
    serialized_payload = make_json_compatible(payload)
    try:
        _detection_store()['upsert'](record_id, serialized_payload)
    except Exception:
        return serialized_payload
    return serialized_payload


def get_detection_record(record_id):
    cached_payload = VIDEO_JOBS.get(record_id)
    if cached_payload is not None:
        return cached_payload

    try:
        stored_payload = _detection_store()['get'](record_id)
    except Exception:
        return None

    if stored_payload is not None and stored_payload.get('media_type') == 'video':
        VIDEO_JOBS[record_id] = dict(stored_payload)
    return stored_payload


def detection_record_exists(record_id):
    if record_id in VIDEO_JOBS:
        return True

    try:
        return _detection_store()['exists'](record_id)
    except Exception:
        return False


def update_video_job_record(job_id, **updates):
    current_payload = dict(get_detection_record(job_id) or VIDEO_JOBS.get(job_id) or {})
    current_payload.update(updates)
    VIDEO_JOBS[job_id] = current_payload
    persist_detection_record(job_id, current_payload)
    return current_payload


def create_detection_run_record(media_type, selected_mode, **extra):
    record_id = uuid4().hex
    payload = {
        'record_id': record_id,
        'media_type': media_type,
        'selected_mode': selected_mode,
        'selected_mode_label': DETECTION_MODES.get(selected_mode, {}).get('label', selected_mode),
        'job_status': 'completed',
        **extra,
    }
    return record_id, persist_detection_record(record_id, payload)

MODEL_CONFIGS = {
    'face': {
        'label': 'Face Detection',
        'path': FACE_CASCADE_PATH,
        'runtime': 'haar',
    },
    'human': {
        'label': 'Human Detection',
        'path': MODELS_DIR / 'best.pt',
        'runtime': 'detector',
        'runtime_preferences': ('ultralytics', 'yolov5'),
        'fallbacks': ['last.pt', 'yolov5su.pt'],
        'class_filter': HUMAN_CLASS_LABELS,
        'output_label': 'human',
    },
    'object': {
        'label': 'Object Detection',
        'path': MODELS_DIR / 'Object Detection Model.pt',
        'runtime': 'detector',
        'runtime_preferences': ('yolov5', 'ultralytics'),
        'fallbacks': ['yolov5su.pt'],
    },
    'emotion': {
        'label': 'Emotion Detection',
        'path': EMOTION_MODEL_H5_PATH,
        'runtime': 'emotion',
    },
    'action': {
        'label': 'Action Recognition',
        'path': ACTION_MODEL_PATH,
        'runtime': 'action',
    },
}
LAZY_MODEL_CONFIGS = {
    'pose': {
        'label': 'Pose Detection (Keypoint R-CNN)',
        'path': POSE_MODEL_PATH,
        'runtime': 'keypoint_rcnn',
    },
}
ALL_MODEL_CONFIGS = {**MODEL_CONFIGS, **LAZY_MODEL_CONFIGS}
LAZY_MODELS = {}
LAZY_MODEL_LOAD_ERRORS = {}

DETECTION_MODES = {
    'combined': {
        'label': 'Phase 1 Scene Understanding',
        'models': ['face', 'emotion', 'human', 'action', 'object'],
    },
    'human': {
        'label': 'Human Detection',
        'models': ['human'],
    },
    'face': {
        'label': 'Face Detection',
        'models': ['human', 'face'],
    },
    'human_face_emotion': {
        'label': 'Human + Face + Emotion Detection',
        'models': ['human', 'face', 'emotion'],
    },
    'face_emotion': {
        'label': 'Face + Emotion Detection',
        'models': ['face', 'emotion'],
    },
    'action': {
        'label': 'Action Detection',
        'models': ['human', 'action'],
    },
    'pose': {
        'label': 'Pose Detection (Keypoint R-CNN)',
        'models': ['pose'],
    },
    'object': {
        'label': 'Object Detection',
        'models': ['object'],
    },
}


def load_face_model(model_path):
    cascade_candidates = (
        model_path,
        LEGACY_MODELS_DIR / model_path.name,
        LEGACY_FACE_CASCADE_PATH,
    )
    cascade_path = next((candidate for candidate in cascade_candidates if candidate.exists()), None)

    if cascade_path is None:
        cascade_path = Path(cv2.data.haarcascades) / 'haarcascade_frontalface_default.xml'

    if not cascade_path.exists():
        raise FileNotFoundError(f'Face cascade file not found: {cascade_path}')

    cascade = cv2.CascadeClassifier(str(cascade_path))
    if cascade.empty():
        raise RuntimeError(f'Failed to load Haar cascade: {cascade_path}')

    eye_cascade_path = Path(cv2.data.haarcascades) / 'haarcascade_eye.xml'
    eye_cascade = cv2.CascadeClassifier(str(eye_cascade_path)) if eye_cascade_path.exists() else None
    if eye_cascade is not None and eye_cascade.empty():
        eye_cascade = None

    smile_cascade_path = Path(cv2.data.haarcascades) / 'haarcascade_smile.xml'
    smile_cascade = cv2.CascadeClassifier(str(smile_cascade_path)) if smile_cascade_path.exists() else None
    if smile_cascade is not None and smile_cascade.empty():
        smile_cascade = None

    return {
        'cascade': cascade,
        'cascade_path': cascade_path,
        'eye_cascade': eye_cascade,
        'smile_cascade': smile_cascade,
    }


def resolve_emotion_weights_path(preferred_path):
    candidates = [
        preferred_path,
        EMOTION_MODEL_H5_PATH,
        LEGACY_MODELS_DIR / 'model.h5',
        LEGACY_EMOTION_MODEL_H5_PATH,
        EMOTION_MODEL_SAFE_PATH,
        LEGACY_MODELS_DIR / 'model.safetensors',
        LEGACY_EMOTION_MODEL_SAFE_PATH,
        EMOTION_MODEL_BIN_PATH,
        LEGACY_MODELS_DIR / 'pytorch_model.bin',
        LEGACY_EMOTION_MODEL_BIN_PATH,
    ]
    seen = set()
    checked = []

    for candidate in candidates:
        candidate_str = str(candidate)
        if candidate_str in seen:
            continue
        seen.add(candidate_str)
        checked.append(candidate.name)
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"Emotion model file not found. Checked: {', '.join(checked)}")


def resolve_emotion_labels():
    for labels_path in (EMOTION_LABELS_PATH, LEGACY_MODELS_DIR / 'emotion_labels.json', LEGACY_EMOTION_LABELS_PATH):
        if not labels_path.exists():
            continue

        with labels_path.open('r', encoding='utf-8') as fh:
            loaded = json.load(fh)

        if not isinstance(loaded, list) or not all(isinstance(label, str) for label in loaded):
            raise ValueError(f'{labels_path.name} must contain a JSON array of label strings.')

        return loaded

    return EMOTION_LABELS


def resolve_action_checkpoint_path(preferred_path):
    candidates = [
        preferred_path,
        MODELS_DIR / 'best_model.pt',
        LEGACY_MODELS_DIR / preferred_path.name,
        LEGACY_MODELS_DIR / 'best_model.pt',
        LEGACY_ACTION_MODEL_PATH,
        ACTION_OUTPUT_DIR / 'best_model.pt',
    ]
    seen = set()
    checked = []

    for candidate in candidates:
        candidate_str = str(candidate)
        if candidate_str in seen:
            continue
        seen.add(candidate_str)
        checked.append(candidate)
        if candidate.exists():
            return candidate

    checked_paths = ', '.join(str(path) for path in checked)
    raise FileNotFoundError(
        'Action model file not found. Checked: '
        + checked_paths
        + '. Train the image-based action model first and place best_model.pt in mod/ or Human Action Recognition/outputs/.'
    )

def resolve_action_class_names():
    candidates = [
        ACTION_LABEL_MAP_PATH,
        MODELS_DIR / 'label_map.json',
        LEGACY_MODELS_DIR / 'action_label_map.json',
        LEGACY_MODELS_DIR / 'label_map.json',
        LEGACY_ACTION_LABEL_MAP_PATH,
        ACTION_OUTPUT_DIR / 'label_map.json',
    ]

    for labels_path in candidates:
        if not labels_path.exists():
            continue

        with labels_path.open('r', encoding='utf-8') as fh:
            loaded = json.load(fh)

        if not isinstance(loaded, dict):
            raise ValueError(f'{labels_path.name} must contain a JSON object of label-to-index mappings.')

        ordered = sorted(loaded.items(), key=lambda item: int(item[1]))
        return [label for label, _ in ordered]

    raise FileNotFoundError(
        'Action label map not found. Provide label_map.json alongside the action checkpoint or ensure the checkpoint stores class_names.'
    )


def resolve_pose_checkpoint_path(preferred_path):
    candidates = [preferred_path, LEGACY_MODELS_DIR / preferred_path.name, LEGACY_POSE_MODEL_PATH]
    seen = set()
    checked = []

    for candidate in candidates:
        candidate_str = str(candidate)
        if candidate_str in seen:
            continue
        seen.add(candidate_str)
        checked.append(candidate)
        if candidate.exists():
            return candidate

    checked_paths = ', '.join(str(path) for path in checked)
    raise FileNotFoundError(
        'Pose model file not found. Checked: '
        + checked_paths
        + '. Download keypointrcnn_resnet50_fpn_coco-fc266e95.pth into mod/ to enable pose detection.'
    )


def resolve_detector_weights_paths(preferred_path, fallback_names=()):
    candidates = [preferred_path]
    if preferred_path.parent == MODELS_DIR:
        candidates.extend([LEGACY_MODELS_DIR / preferred_path.name, APP_ROOT / preferred_path.name])

    for name in fallback_names:
        fallback_path = Path(name)
        if fallback_path.is_absolute():
            candidates.append(fallback_path)
        else:
            candidates.extend([MODELS_DIR / name, LEGACY_MODELS_DIR / name, APP_ROOT / name])

    resolved = []
    seen = set()

    for candidate in candidates:
        candidate_str = str(candidate)
        if candidate_str in seen:
            continue
        seen.add(candidate_str)
        resolved.append(candidate)

    return resolved


class EmotionH5CNN(nn.Module):
    def __init__(self, num_labels):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout(p=0.25)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout2 = nn.Dropout(p=0.25)
        self.fc1 = nn.Linear(2048, 1024)
        self.dropout3 = nn.Dropout(p=0.5)
        self.fc2 = nn.Linear(1024, num_labels)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.pool1(x)
        x = self.dropout1(x)
        x = torch.relu(self.conv3(x))
        x = self.pool2(x)
        x = torch.relu(self.conv4(x))
        x = self.pool3(x)
        x = self.dropout2(x)
        x = x.permute(0, 2, 3, 1).contiguous()
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        x = self.dropout3(x)
        return self.fc2(x)


def _load_h5_conv_layer_weights(h5_file, layer_name, module):
    layer_group = h5_file[layer_name][layer_name]
    kernel = np.array(layer_group['kernel:0'], dtype=np.float32)
    bias = np.array(layer_group['bias:0'], dtype=np.float32)
    module.weight.copy_(torch.from_numpy(np.transpose(kernel, (3, 2, 0, 1))))
    module.bias.copy_(torch.from_numpy(bias))


def _load_h5_dense_layer_weights(h5_file, layer_name, module):
    layer_group = h5_file[layer_name][layer_name]
    kernel = np.array(layer_group['kernel:0'], dtype=np.float32)
    bias = np.array(layer_group['bias:0'], dtype=np.float32)
    module.weight.copy_(torch.from_numpy(np.transpose(kernel, (1, 0))))
    module.bias.copy_(torch.from_numpy(bias))


def load_h5_emotion_model(model_path, labels):
    try:
        h5py = importlib.import_module('h5py')
    except ImportError as exc:
        raise ImportError(
            'Emotion detection with model.h5 requires the optional package `h5py`. '
            'Install the current requirements into the Python environment that runs app.py.'
        ) from exc

    model = EmotionH5CNN(num_labels=len(labels))
    with torch.no_grad():
        with h5py.File(model_path, 'r') as h5_file:
            _load_h5_conv_layer_weights(h5_file, 'conv2d', model.conv1)
            _load_h5_conv_layer_weights(h5_file, 'conv2d_1', model.conv2)
            _load_h5_conv_layer_weights(h5_file, 'conv2d_2', model.conv3)
            _load_h5_conv_layer_weights(h5_file, 'conv2d_3', model.conv4)
            _load_h5_dense_layer_weights(h5_file, 'dense', model.fc1)
            _load_h5_dense_layer_weights(h5_file, 'dense_1', model.fc2)

    model.to(TORCH_DEVICE)
    model.eval()
    return {
        'model': model,
        'labels': labels,
        'weights_path': model_path,
        'runtime': 'keras_h5',
        'input_size': (48, 48),
    }


def load_transformers_emotion_model(model_path, labels):
    try:
        transformers = importlib.import_module('transformers')
        safetensors_torch = importlib.import_module('safetensors.torch')
    except ImportError as exc:
        raise ImportError(
            'Emotion detection requires the optional packages `transformers` and `safetensors`. '
            'Install the current requirements into the Python environment that runs app.py.'
        ) from exc

    ViTConfig = transformers.ViTConfig
    ViTForImageClassification = transformers.ViTForImageClassification
    ViTImageProcessor = transformers.ViTImageProcessor
    config = ViTConfig(
        image_size=224,
        patch_size=16,
        num_channels=3,
        hidden_size=768,
        intermediate_size=3072,
        num_hidden_layers=12,
        num_attention_heads=12,
        qkv_bias=True,
        num_labels=len(labels),
    )
    model = ViTForImageClassification(config)

    if model_path.suffix == '.safetensors':
        state_dict = safetensors_torch.load_file(str(model_path))
    else:
        state_dict = torch.load(str(model_path), map_location=TORCH_DEVICE)

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f'Emotion model state mismatch. Missing keys: {missing}. Unexpected keys: {unexpected}.'
        )

    processor = ViTImageProcessor(
        do_resize=True,
        size={'height': 224, 'width': 224},
        do_rescale=True,
        rescale_factor=1 / 255,
        do_normalize=True,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
    )
    model.to(TORCH_DEVICE)
    model.eval()
    return {
        'model': model,
        'processor': processor,
        'labels': labels,
        'weights_path': model_path,
        'runtime': 'transformers',
    }


def load_emotion_model(model_path):
    weights_path = resolve_emotion_weights_path(model_path)
    labels = resolve_emotion_labels()
    if weights_path.suffix.lower() == '.h5':
        return load_h5_emotion_model(weights_path, labels)
    return load_transformers_emotion_model(weights_path, labels)


def build_action_classifier(num_classes):
    try:
        torchvision_models = importlib.import_module('torchvision.models')
        torchvision_transforms = importlib.import_module('torchvision.transforms')
    except ImportError as exc:
        raise ImportError(
            'Action recognition requires torchvision. Install the current requirements into the Python environment that runs app.py.'
        ) from exc

    model = torchvision_models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    transform = torchvision_transforms.Compose(
        [
            torchvision_transforms.Resize((224, 224)),
            torchvision_transforms.ToTensor(),
            torchvision_transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return model, transform


def load_action_model(model_path):
    for model_dir in (ACTION_HF_MODEL_DIR, LEGACY_MODELS_DIR / 'action_hf_model'):
        if model_dir.exists() and model_dir.is_dir():
            return load_hf_action_model(model_dir)

    checkpoint_path = resolve_action_checkpoint_path(model_path)
    checkpoint = torch.load(str(checkpoint_path), map_location=TORCH_DEVICE, weights_only=False)
    checkpoint_payload = checkpoint if isinstance(checkpoint, dict) else {}
    class_names = checkpoint_payload.get('class_names') or resolve_action_class_names()
    image_size = int(checkpoint_payload.get('image_size', 224))
    state_dict = checkpoint_payload.get('model_state_dict', checkpoint)

    model, transform = build_action_classifier(len(class_names))
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f'Action model state mismatch. Missing keys: {missing}. Unexpected keys: {unexpected}.'
        )

    if image_size != 224:
        torchvision_transforms = importlib.import_module('torchvision.transforms')
        transform = torchvision_transforms.Compose(
            [
                torchvision_transforms.Resize((image_size, image_size)),
                torchvision_transforms.ToTensor(),
                torchvision_transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    model.to(TORCH_DEVICE)
    model.eval()
    return {
        'model': model,
        'transform': transform,
        'labels': class_names,
        'weights_path': checkpoint_path,
        'runtime': 'efficientnet_b0',
        'input_size': image_size,
    }


def load_pose_model(model_path):
    checkpoint_path = resolve_pose_checkpoint_path(model_path)
    torchvision_detection = importlib.import_module('torchvision.models.detection')
    keypointrcnn_resnet50_fpn = torchvision_detection.keypointrcnn_resnet50_fpn
    weights_enum = torchvision_detection.KeypointRCNN_ResNet50_FPN_Weights

    model = keypointrcnn_resnet50_fpn(weights=None, weights_backbone=None)
    checkpoint = torch.load(str(checkpoint_path), map_location=TORCH_DEVICE, weights_only=False)
    if isinstance(checkpoint, dict) and isinstance(checkpoint.get('model_state_dict'), dict):
        state_dict = checkpoint['model_state_dict']
    elif isinstance(checkpoint, dict) and isinstance(checkpoint.get('state_dict'), dict):
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f'Pose model state mismatch. Missing keys: {missing}. Unexpected keys: {unexpected}.'
        )

    model.to(TORCH_DEVICE)
    model.eval()
    keypoint_names = tuple(weights_enum.DEFAULT.meta.get('keypoint_names', COCO_PERSON_KEYPOINT_NAMES))
    return {
        'model': model,
        'weights_path': checkpoint_path,
        'runtime': 'keypoint_rcnn',
        'keypoint_names': keypoint_names,
    }


def load_hf_action_model(model_dir):
    try:
        transformers = importlib.import_module('transformers')
    except ImportError as exc:
        raise ImportError(
            'Action recognition requires transformers. Install the current requirements into the Python environment that runs app.py.'
        ) from exc

    AutoImageProcessor = transformers.AutoImageProcessor
    AutoModelForImageClassification = transformers.AutoModelForImageClassification

    processor = AutoImageProcessor.from_pretrained(
        str(model_dir),
        local_files_only=True,
        use_fast=False,
    )
    model = AutoModelForImageClassification.from_pretrained(str(model_dir), local_files_only=True)
    id2label = getattr(model.config, 'id2label', {}) or {}
    class_names = [
        str(label)
        for _, label in sorted(
            ((int(idx), label) for idx, label in id2label.items()),
            key=lambda item: item[0],
        )
    ]

    if not class_names:
        raise RuntimeError(f'No action labels were found in {model_dir}.')

    model.to(TORCH_DEVICE)
    model.eval()
    return {
        'model': model,
        'processor': processor,
        'labels': class_names,
        'weights_path': model_dir,
        'runtime': 'hf_image_classification',
        'input_size': getattr(model.config, 'image_size', 224),
    }
def load_detector_with_runtime(candidate, runtime):
    if str(YOLOV5_REPO) not in sys.path:
        sys.path.insert(0, str(YOLOV5_REPO))

    if runtime == 'ultralytics':
        from ultralytics import YOLO

        return YOLO(str(candidate))

    if runtime == 'yolov5':
        from models.common import AutoShape
        from models.experimental import attempt_load

        return AutoShape(attempt_load(str(candidate), device=device_string(), fuse=False))

    raise ValueError(f'Unsupported detector runtime: {runtime}')


def load_detector_model(config):
    model_path = config['path']
    if not YOLOV5_REPO.exists():
        raise FileNotFoundError(f'YOLOv5 runtime not found: {YOLOV5_REPO}')

    attempted = []

    for candidate in resolve_detector_weights_paths(model_path, config.get('fallbacks', ())):
        if not candidate.exists():
            attempted.append(f'{candidate.name} (missing)')
            continue

        for runtime in config.get('runtime_preferences', ('ultralytics', 'yolov5')):
            try:
                model = load_detector_with_runtime(candidate, runtime)
                return {
                    'model': model,
                    'weights_path': candidate,
                    'runtime': runtime,
                    'class_filter': set(config.get('class_filter', ())),
                    'output_label': config.get('output_label'),
                }
            except Exception as exc:
                attempted.append(f'{candidate.name} ({runtime}: {exc})')

    raise RuntimeError(
        f"Unable to load {config['label'].lower()}. Tried: "
        + '; '.join(attempted)
    )


MODELS = {}
MODEL_LOAD_ERRORS = {}
MODEL_LOAD_ERROR_SIGNATURES = {}
LAZY_MODEL_LOAD_ERROR_SIGNATURES = {}


def resolve_model_path(model_type, config):
    if model_type == 'pose':
        return resolve_pose_checkpoint_path(config['path'])
    return config['path']


def resolve_face_model_path(model_path):
    cascade_candidates = (
        model_path,
        LEGACY_MODELS_DIR / model_path.name,
        LEGACY_FACE_CASCADE_PATH,
        Path(cv2.data.haarcascades) / 'haarcascade_frontalface_default.xml',
    )
    cascade_path = next((candidate for candidate in cascade_candidates if candidate.exists()), None)
    if cascade_path is None:
        raise FileNotFoundError(f'Face cascade file not found: {model_path.name}')
    return cascade_path


def resolve_action_model_path(model_path):
    for model_dir in (ACTION_HF_MODEL_DIR, LEGACY_MODELS_DIR / 'action_hf_model'):
        if model_dir.exists() and model_dir.is_dir():
            return model_dir
    return resolve_action_checkpoint_path(model_path)


def resolve_detector_model_path(config):
    for candidate in resolve_detector_weights_paths(config['path'], config.get('fallbacks', ())):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Detector weights not found for {config['label']}: {config['path'].name}")


def probe_model_path(model_type):
    config = ALL_MODEL_CONFIGS[model_type]
    runtime = config['runtime']

    if runtime == 'haar':
        return resolve_face_model_path(config['path'])
    if runtime == 'emotion':
        return resolve_emotion_weights_path(config['path'])
    if runtime == 'action':
        return resolve_action_model_path(config['path'])
    if runtime == 'detector':
        return resolve_detector_model_path(config)
    if runtime == 'keypoint_rcnn':
        return resolve_pose_checkpoint_path(config['path'])
    raise ValueError(f"Unsupported runtime for {model_type}: {runtime}")


def _model_store_for(model_type):
    if model_type in LAZY_MODEL_CONFIGS:
        return LAZY_MODELS, LAZY_MODEL_LOAD_ERRORS
    return MODELS, MODEL_LOAD_ERRORS


def _model_error_signature_store_for(model_type):
    if model_type in LAZY_MODEL_CONFIGS:
        return LAZY_MODEL_LOAD_ERROR_SIGNATURES
    return MODEL_LOAD_ERROR_SIGNATURES


def _path_signature(path):
    path = Path(path)
    try:
        path_stat = path.stat()
    except FileNotFoundError:
        return None

    if path.is_dir():
        child_signatures = []
        try:
            for child in sorted(path.iterdir(), key=lambda item: item.name):
                child_stat = child.stat()
                child_signatures.append(
                    (
                        child.name,
                        child.is_dir(),
                        child_stat.st_size,
                        child_stat.st_mtime_ns,
                    )
                )
        except FileNotFoundError:
            return None

        return ('dir', str(path), path_stat.st_mtime_ns, tuple(child_signatures))

    return ('file', str(path), path_stat.st_size, path_stat.st_mtime_ns)


def current_model_path_signature(model_type):
    return _path_signature(probe_model_path(model_type))


def _load_model_bundle(model_type):
    config = ALL_MODEL_CONFIGS.get(model_type)
    if config is None:
        raise KeyError(f'Model {model_type!r} is not configured.')

    runtime = config['runtime']
    if runtime == 'haar':
        return load_face_model(config['path'])
    if runtime == 'emotion':
        return load_emotion_model(config['path'])
    if runtime == 'action':
        return load_action_model(config['path'])
    if runtime == 'detector':
        return load_detector_model(config)
    if runtime == 'keypoint_rcnn':
        return load_pose_model(config['path'])
    raise ValueError(f"Unsupported runtime for {model_type}: {runtime}")


def model_is_available(model_type):
    model_store, error_store = _model_store_for(model_type)
    error_signature_store = _model_error_signature_store_for(model_type)
    if model_type in model_store:
        return True

    current_signature = None
    if model_type in error_store:
        try:
            current_signature = current_model_path_signature(model_type)
        except Exception:
            return False

        if error_signature_store.get(model_type) == current_signature:
            return False

        error_store.pop(model_type, None)
        error_signature_store.pop(model_type, None)

    try:
        if current_signature is None:
            current_signature = current_model_path_signature(model_type)
    except Exception:
        return False
    return current_signature is not None


def get_model_bundle(model_type):
    model_store, error_store = _model_store_for(model_type)
    error_signature_store = _model_error_signature_store_for(model_type)
    if model_type in model_store:
        return model_store[model_type]

    config = ALL_MODEL_CONFIGS.get(model_type)
    if config is None:
        raise KeyError(f'Model {model_type!r} is not configured.')

    try:
        model_bundle = _load_model_bundle(model_type)
    except Exception as exc:
        error_store[model_type] = str(exc)
        try:
            error_signature_store[model_type] = current_model_path_signature(model_type)
        except Exception:
            error_signature_store.pop(model_type, None)
        print(f"Failed to load {config['label']}: {exc}")
        raise

    model_store[model_type] = model_bundle
    error_store.pop(model_type, None)
    error_signature_store.pop(model_type, None)
    return model_bundle


def get_optional_model_bundle(model_type):
    if not model_is_available(model_type):
        return None

    try:
        return get_model_bundle(model_type)
    except Exception:
        return None


def combined_model_load_errors():
    return {
        **MODEL_LOAD_ERRORS,
        **LAZY_MODEL_LOAD_ERRORS,
    }


def available_detection_modes():
    return [
        {
            'key': mode_key,
            'label': config['label'],
        }
        for mode_key, config in DETECTION_MODES.items()
        if mode_key != 'face_emotion'
        if all(model_is_available(model_name) for model_name in config['models'])
    ]


def available_mode_keys():
    return [mode['key'] for mode in available_detection_modes()]


def default_detection_mode():
    mode_keys = available_mode_keys()
    if not mode_keys:
        raise RuntimeError('No detection modes are available.')
    return 'combined' if 'combined' in mode_keys else mode_keys[0]


AVAILABLE_MODE_KEYS = [mode['key'] for mode in available_detection_modes()]
DEFAULT_MODE = 'combined' if 'combined' in AVAILABLE_MODE_KEYS else AVAILABLE_MODE_KEYS[0]


def available_models():
    models = []

    for model_type, config in ALL_MODEL_CONFIGS.items():
        if not model_is_available(model_type):
            continue

        model_bundle = MODELS.get(model_type) or LAZY_MODELS.get(model_type)
        filename = config['path'].name

        if isinstance(model_bundle, dict):
            if 'weights_path' in model_bundle:
                filename = model_bundle['weights_path'].name
            elif 'cascade_path' in model_bundle:
                filename = model_bundle['cascade_path'].name
        else:
            try:
                filename = probe_model_path(model_type).name
            except Exception:
                pass

        models.append({
            'key': model_type,
            'label': config['label'],
            'filename': filename,
        })

    return models


def build_model_artifact_manifest(selected_mode):
    required_models = list(DETECTION_MODES.get(selected_mode, {}).get('models', ()))
    load_errors = combined_model_load_errors()
    manifest = []

    for model_type, config in ALL_MODEL_CONFIGS.items():
        resolved_path = None
        filename = config['path'].name

        model_bundle = MODELS.get(model_type) or LAZY_MODELS.get(model_type)
        if isinstance(model_bundle, dict):
            if 'weights_path' in model_bundle:
                resolved_path = model_bundle['weights_path']
            elif 'cascade_path' in model_bundle:
                resolved_path = model_bundle['cascade_path']

        if resolved_path is None:
            try:
                resolved_path = resolve_model_path(model_type, config)
            except Exception:
                resolved_path = None

        if resolved_path is not None:
            filename = Path(resolved_path).name

        manifest.append({
            'key': model_type,
            'label': config['label'],
            'runtime': config.get('runtime'),
            'required_for_selected_mode': model_type in required_models,
            'available': model_is_available(model_type),
            'loaded': model_type in MODELS or model_type in LAZY_MODELS,
            'filename': filename,
            'path': str(resolved_path) if resolved_path is not None else str(config['path']),
            'load_error': load_errors.get(model_type),
        })

    return {
        'selected_mode': selected_mode,
        'selected_mode_label': DETECTION_MODES[selected_mode]['label'],
        'required_models': required_models,
        'models': manifest,
    }


def required_models_for_mode(mode):
    return list(DETECTION_MODES.get(mode, {}).get('models', ()))


def artifact_required_models(artifact):
    model_manifest = artifact.get('model_manifest') or {}
    required_models = model_manifest.get('required_models')
    if required_models:
        return list(required_models)

    source_mode = artifact.get('selected_mode')
    return required_models_for_mode(source_mode)


def mode_is_filterable_from_artifact(artifact, mode):
    if mode not in DETECTION_MODES:
        return False

    return set(required_models_for_mode(mode)).issubset(set(artifact_required_models(artifact)))


def filterable_detection_modes_for_artifact(artifact):
    return [
        mode
        for mode in available_detection_modes()
        if mode_is_filterable_from_artifact(artifact, mode['key'])
    ]


def load_video_artifact(job_payload):
    if job_payload.get('inference_frames') or job_payload.get('artifact_version'):
        return job_payload

    result_json_url = job_payload.get('result_json_url')
    if not result_json_url:
        return None

    artifact_path = GENERATED_MEDIA_DIR / Path(result_json_url).name
    if not artifact_path.exists():
        return None

    with artifact_path.open('r', encoding='utf-8') as fh:
        return json.load(fh)


def build_source_video_url(filename):
    if not filename:
        return None

    return f"/source-videos/{quote(str(filename))}"


def build_detection_from_object_artifact(det):
    coordinates = det.get('coordinates') or {}
    confidence = float(det.get('confidence') or 0.0)
    label = det.get('label', 'object')
    overlay_lines = [format_overlay_text(label, confidence)]
    return {
        'x1': int(coordinates.get('x1', 0)),
        'y1': int(coordinates.get('y1', 0)),
        'x2': int(coordinates.get('x2', 0)),
        'y2': int(coordinates.get('y2', 0)),
        'id': det.get('id'),
        'label': label,
        'confidence': confidence,
        'source_model': det.get('source_model', 'object'),
        'overlay_lines': overlay_lines,
        'display_label': ' | '.join(overlay_lines),
        'overlay_label': ' | '.join(overlay_lines),
    }


def build_detection_from_human_artifact(det, mode):
    coordinates = det.get('coordinates') or {}
    confidence = float(det.get('confidence') or 0.0)
    person_meta = human_label_metadata(det)
    overlay_lines = [format_human_overlay_text(det)]

    action = det.get('action') or {}
    action_label = action.get('action') or action.get('label')
    if mode in {'combined', 'action'} and action_label and action.get('confidence') is not None:
        overlay_lines.append(format_overlay_text(action_label, action['confidence']))

    include_pose = mode in {'combined', 'pose'}
    if include_pose and det.get('keypoints'):
        visible_total = det.get('visible_keypoint_count', 0)
        keypoint_total = det.get('keypoint_count', len(det.get('keypoints') or ()))
        overlay_lines.append(f'Pose {visible_total}/{keypoint_total}')

    payload = {
        'x1': int(coordinates.get('x1', 0)),
        'y1': int(coordinates.get('y1', 0)),
        'x2': int(coordinates.get('x2', 0)),
        'y2': int(coordinates.get('y2', 0)),
        'id': det.get('id'),
        'label': 'person',
        'confidence': confidence,
        'person_index': person_meta['person_index'],
        'person_label': person_meta['person_label'],
        'source_model': det.get('source_model', 'human'),
        'overlay_lines': overlay_lines,
        'display_label': ' | '.join(overlay_lines),
        'overlay_label': ' | '.join(overlay_lines),
    }
    if include_pose:
        payload['keypoints'] = det.get('keypoints') or []
        payload['visible_keypoint_count'] = det.get('visible_keypoint_count')
        payload['keypoint_count'] = det.get('keypoint_count')
    return payload


def build_detection_from_face_artifact(det, mode):
    coordinates = det.get('coordinates') or {}
    confidence = float(det.get('confidence') or 0.0)
    overlay_lines = [format_overlay_text('face', confidence)]
    emotion = det.get('emotion') or {}
    emotion_label = emotion.get('dominant_emotion') or emotion.get('label')

    if mode in {'combined', 'face_emotion', 'human_face_emotion'} and emotion_label and emotion.get('confidence') is not None:
        overlay_lines.append(format_overlay_text(emotion_label, emotion['confidence']))

    return {
        'x1': int(coordinates.get('x1', 0)),
        'y1': int(coordinates.get('y1', 0)),
        'x2': int(coordinates.get('x2', 0)),
        'y2': int(coordinates.get('y2', 0)),
        'id': det.get('id'),
        'label': 'face',
        'confidence': confidence,
        'parent_human_id': det.get('parent_human_id'),
        'source_model': det.get('source_model', 'face'),
        'overlay_lines': overlay_lines,
        'display_label': ' | '.join(overlay_lines),
        'overlay_label': ' | '.join(overlay_lines),
    }


def normalize_human_artifact_for_mode(det, mode):
    normalized = dict(det)
    summary = dict(normalized.get('summary') or {})

    if mode not in {'combined', 'action'}:
        normalized['action'] = None
        if summary:
            summary['action'] = 'N/A'

    if mode not in {'combined', 'pose'}:
        normalized['keypoints'] = []
        normalized['visible_keypoint_count'] = None
        normalized['keypoint_count'] = None

    if summary:
        normalized['summary'] = summary
    return normalized


def normalize_face_artifact_for_mode(det, mode):
    normalized = dict(det)
    if mode not in {'combined', 'face_emotion', 'human_face_emotion'}:
        normalized['emotion'] = None
    return normalized


def filter_mapped_faces(face_detections):
    return [
        dict(face_det)
        for face_det in face_detections
        if face_det.get('parent_human_id')
    ]


def filter_phase1_output_by_mode(phase1_output, mode):
    model_artifacts = phase1_output.get('model_artifacts') or {}
    if not model_artifacts:
        return None

    objects = model_artifacts.get('objects') or []
    humans = model_artifacts.get('humans') or []
    faces = model_artifacts.get('faces') or []
    emotions = model_artifacts.get('emotions') or []
    actions = model_artifacts.get('actions') or []
    identifications = model_artifacts.get('identifications') or phase1_output.get('identifications') or []
    mapped_face_ids = {
        det.get('face_id') or det.get('id')
        for det in faces
        if (det.get('face_id') or det.get('id')) and det.get('parent_human_id')
    }
    mapped_human_ids = {
        det.get('parent_human_id')
        for det in faces
        if det.get('parent_human_id')
    }

    if mode == 'object':
        filtered_objects = [dict(det) for det in objects]
        filtered_humans = []
        filtered_faces = []
        filtered_emotions = []
        filtered_actions = []
    elif mode == 'human':
        filtered_objects = []
        filtered_humans = [normalize_human_artifact_for_mode(det, mode) for det in humans]
        filtered_faces = []
        filtered_emotions = []
        filtered_actions = []
    elif mode == 'action':
        filtered_objects = []
        filtered_humans = [normalize_human_artifact_for_mode(det, mode) for det in humans]
        filtered_faces = []
        filtered_emotions = []
        filtered_actions = [normalize_action_output(action) for action in actions]
    elif mode == 'pose':
        filtered_objects = []
        filtered_humans = [normalize_human_artifact_for_mode(det, mode) for det in humans]
        filtered_faces = []
        filtered_emotions = []
        filtered_actions = []
    elif mode == 'face':
        filtered_objects = []
        filtered_humans = [
            normalize_human_artifact_for_mode(det, mode)
            for det in humans
            if det.get('id') in mapped_human_ids
        ]
        filtered_faces = [
            normalize_face_artifact_for_mode(det, mode)
            for det in faces
            if det.get('id') in mapped_face_ids
        ]
        filtered_emotions = []
        filtered_actions = []
    elif mode == 'face_emotion':
        filtered_objects = []
        filtered_humans = [
            normalize_human_artifact_for_mode(det, mode)
            for det in humans
            if det.get('id') in mapped_human_ids
        ]
        filtered_faces = [
            normalize_face_artifact_for_mode(det, mode)
            for det in faces
            if det.get('id') in mapped_face_ids
        ]
        filtered_emotions = [
            normalize_emotion_output(emotion)
            for emotion in emotions
            if emotion.get('face_id') in mapped_face_ids
        ]
        filtered_actions = []
    else:
        filtered_objects = [dict(det) for det in objects]
        filtered_humans = [normalize_human_artifact_for_mode(det, mode) for det in humans]
        filtered_faces = [normalize_face_artifact_for_mode(det, mode) for det in faces]
        filtered_emotions = [normalize_emotion_output(emotion) for emotion in emotions]
        filtered_actions = [normalize_action_output(action) for action in actions]

    if mode in {'combined', 'face', 'face_emotion', 'human_face_emotion'}:
        filtered_identifications = [
            dict(identification)
            for identification in identifications
            if not mapped_face_ids or identification.get('face_id') in mapped_face_ids
        ]
    else:
        filtered_identifications = []

    normalized_filtered_emotions = [normalize_emotion_output(emotion) for emotion in filtered_emotions]
    normalized_filtered_actions = [normalize_action_output(action) for action in filtered_actions]

    detections = []
    if mode in {'combined', 'object'}:
        detections.extend(build_detection_from_object_artifact(det) for det in filtered_objects)
    if mode in {'combined', 'human', 'action', 'pose', 'face', 'human_face_emotion'}:
        detections.extend(build_detection_from_human_artifact(det, mode) for det in filtered_humans)
    if mode in {'combined', 'face', 'face_emotion', 'human_face_emotion'}:
        detections.extend(build_detection_from_face_artifact(det, mode) for det in filtered_faces)

    detections = sort_detections(detections)
    filtered_model_artifacts = {
        'mode': mode,
        'mode_label': DETECTION_MODES[mode]['label'],
        'required_models': required_models_for_mode(mode),
        'spatial_context': dict(model_artifacts.get('spatial_context') or {}),
        'objects': filtered_objects,
        'humans': filtered_humans,
        'faces': filtered_faces,
        'emotions': normalized_filtered_emotions,
        'actions': normalized_filtered_actions,
        'identifications': filtered_identifications,
    }

    return {
        'frame_id': phase1_output.get('frame_id'),
        'timestamp': phase1_output.get('timestamp'),
        'objects': [
            {
                'id': det.get('id'),
                'label': det.get('label'),
                'confidence': det.get('confidence'),
                'bbox': det.get('bbox'),
            }
            for det in filtered_objects
        ],
        'humans': [
            {
                'id': det.get('id'),
                'confidence': det.get('confidence'),
                'person_index': det.get('person_index'),
                'person_label': det.get('person_label'),
                'bbox': det.get('bbox'),
                'keypoints': det.get('keypoints') or [],
                'visible_keypoint_count': det.get('visible_keypoint_count'),
                'keypoint_count': det.get('keypoint_count'),
                'summary': det.get('summary'),
            }
            for det in filtered_humans
        ],
        'faces': [
            {
                'face_id': det.get('face_id') or det.get('id'),
                'id': det.get('id'),
                'parent_human_id': det.get('parent_human_id'),
                'confidence': det.get('confidence'),
                'bbox': det.get('bbox'),
                'landmarks': det.get('landmarks') or {},
            }
            for det in filtered_faces
        ],
        'emotions': normalized_filtered_emotions,
        'actions': normalized_filtered_actions,
        'identifications': filtered_identifications,
        'notes': [],
        'detections': detections,
        'model_artifacts': filtered_model_artifacts,
    }


def build_filtered_video_job_payload(job_payload, artifact, selected_mode):
    source_mode = artifact.get('selected_mode')
    filtered_frames = []
    for frame_entry in artifact.get('inference_frames') or []:
        phase1_output = frame_entry.get('phase1_output') or {}
        filtered_output = filter_phase1_output_by_mode(phase1_output, selected_mode)
        if filtered_output is None:
            continue
        filtered_frames.append({
            **frame_entry,
            'phase1_output': filtered_output,
            'detection_count': len(filtered_output.get('detections') or ()),
        })

    if filtered_frames:
        preview_frame = next(
            (frame for frame in filtered_frames if frame['detection_count'] > 0),
            filtered_frames[0],
        )
        preview_output = preview_frame['phase1_output']
        total_detection_count = sum(frame['detection_count'] for frame in filtered_frames)
    else:
        preview_output = filter_phase1_output_by_mode(artifact.get('phase1_output') or {}, selected_mode)
        if preview_output is None:
            preview_output = artifact.get('phase1_output')
        total_detection_count = len(preview_output.get('detections') or ()) if preview_output else 0

    source_video_filename = (
        job_payload.get('source_video_filename')
        or artifact.get('source_video_filename')
    )
    video_processing = artifact.get('video_processing') or {}

    return {
        **job_payload,
        'selected_mode': selected_mode,
        'selected_mode_label': DETECTION_MODES[selected_mode]['label'],
        'detections': list((preview_output or {}).get('detections') or ()),
        'detection_count': total_detection_count,
        'phase1_output': preview_output,
        'artifact_filter_applied': selected_mode != source_mode,
        'artifact_source_mode': source_mode,
        'artifact_source_mode_label': DETECTION_MODES.get(source_mode, {}).get('label'),
        'source_video_url': build_source_video_url(source_video_filename),
        'video_overlay_frames': filtered_frames,
        'video_overlay_width': video_processing.get('output_frame_width') or job_payload.get('image_width'),
        'video_overlay_height': video_processing.get('output_frame_height') or job_payload.get('image_height'),
    }


def get_template_context(selected_mode=None, **extra):
    detection_modes = available_detection_modes()
    mode_keys = [mode['key'] for mode in detection_modes]
    if selected_mode not in mode_keys:
        selected_mode = default_detection_mode()

    context = {
        'available_detection_modes': detection_modes,
        'available_models': available_models(),
        'selected_mode': selected_mode,
        'active_model_label': DETECTION_MODES[selected_mode]['label'],
        'model_load_errors': combined_model_load_errors(),
    }
    context.update(extra)
    return context


def resolve_mode(payload=None):
    requested_mode = None
    if payload is not None:
        requested_mode = payload.get('detection_mode') or payload.get('model_type')

    detection_modes = available_detection_modes()
    mode_keys = [mode['key'] for mode in detection_modes]
    mode = (requested_mode or default_detection_mode()).strip().lower()
    if mode not in mode_keys:
        available = ', '.join(mode_config['label'] for mode_config in detection_modes)
        raise ValueError(f"Detection mode '{mode}' is not available. Available modes: {available}")
    return mode


def get_upload_media_type(file_storage):
    filename = file_storage.filename or ''
    suffix = Path(filename).suffix.lower()
    content_type = (file_storage.content_type or '').lower()

    if content_type.startswith('video/') or suffix in VIDEO_FILE_EXTENSIONS:
        return 'video'
    if content_type.startswith('image/') or suffix in IMAGE_FILE_EXTENSIONS:
        return 'image'
    return None


def annotate_display_detections(image_bgr, detections):
    for det in detections:
        x1 = int(det['x1'])
        y1 = int(det['y1'])
        x2 = int(det['x2'])
        y2 = int(det['y2'])
        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)

        overlay_lines = det.get('overlay_lines') or [det.get('display_label') or f"{det['label']} {det['confidence']:.2f}"]
        for line_index, overlay_text in enumerate(overlay_lines):
            text_y = max(20, y1 - 10 - (len(overlay_lines) - line_index - 1) * 18)
            cv2.putText(
                image_bgr,
                str(overlay_text),
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

        draw_pose_overlay(image_bgr, det.get('keypoints'))

    return image_bgr


def build_video_job_context(job_id, selected_mode, **extra):
    payload = {
        'video_job_id': job_id,
        'job_status': 'processing',
        'job_message': 'Video uploaded. Detection is running in the background.',
        'media_type': 'video',
        'media_label': 'Video',
        'selected_mode_label': DETECTION_MODES[selected_mode]['label'],
        'result_video_url': None,
        'result_video_mime': 'video/mp4',
        'result_json_url': None,
        'detections': [],
        'detection_count': 0,
        'image_width': None,
        'image_height': None,
        'phase1_output': None,
        'frames_processed': 0,
        'video_total_frames': None,
        'video_fps': None,
        'selected_mode': selected_mode,
        'source_video_filename': None,
        'source_video_original_name': None,
        'source_video_origin_job_id': None,
        'source_video_path': None,
    }
    payload.update(extra)
    return payload


def make_json_compatible(value):
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.generic):
        return make_json_compatible(value.item())
    if isinstance(value, np.ndarray):
        return [make_json_compatible(item) for item in value.tolist()]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {
            str(key): make_json_compatible(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [make_json_compatible(item) for item in value]
    return str(value)


def write_json_artifact(output_path, payload):
    serialized_payload = make_json_compatible(payload)
    temp_path = output_path.with_suffix(output_path.suffix + '.tmp')
    temp_path.write_text(
        json.dumps(serialized_payload, indent=2),
        encoding='utf-8',
    )
    temp_path.replace(output_path)


def create_compatible_video_writer(output_stem, fps, frame_width, frame_height):
    candidates = [
        ('.webm', 'video/webm', 'VP80'),
        ('.webm', 'video/webm', 'VP90'),
        ('.mp4', 'video/mp4', 'mp4v'),
        ('.mp4', 'video/mp4', 'avc1'),
        ('.mp4', 'video/mp4', 'H264'),
    ]

    for extension, mime_type, codec in candidates:
        output_path = GENERATED_MEDIA_DIR / f'{output_stem}_annotated{extension}'
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*codec),
            fps,
            (frame_width, frame_height),
        )
        if writer.isOpened():
            return writer, output_path, mime_type
        writer.release()

    raise RuntimeError('Unable to initialize a compatible video writer for the processed output.')


def resize_video_frame_to_max_edge(frame_bgr, target_max_edge):
    frame_height, frame_width = frame_bgr.shape[:2]
    source_max_edge = max(frame_width, frame_height)

    if source_max_edge <= target_max_edge:
        return frame_bgr

    scale = target_max_edge / source_max_edge
    resized_width = max(1, int(round(frame_width * scale)))
    resized_height = max(1, int(round(frame_height * scale)))
    return cv2.resize(frame_bgr, (resized_width, resized_height), interpolation=cv2.INTER_AREA)


def prepare_video_output_frame(frame_bgr):
    return resize_video_frame_to_max_edge(frame_bgr, VIDEO_OUTPUT_MAX_EDGE)


def resolve_video_processing_edge(selected_mode=None):
    if selected_mode in {'combined', 'pose', 'action'}:
        return max(VIDEO_MAX_PROCESSING_EDGE, VIDEO_POSE_PROCESSING_EDGE)
    return VIDEO_MAX_PROCESSING_EDGE


def prepare_video_inference_frame(frame_bgr, selected_mode=None):
    resized = resize_video_frame_to_max_edge(frame_bgr, resolve_video_processing_edge(selected_mode))
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def resolve_video_inference_budget(selected_mode=None):
    if selected_mode in VIDEO_SLOW_MODES:
        return {
            'always_infer_limit': VIDEO_SLOW_MODE_ALWAYS_INFER_FRAME_LIMIT,
            'max_inference_frames': VIDEO_SLOW_MODE_MAX_INFERENCE_FRAMES,
        }

    return {
        'always_infer_limit': VIDEO_ALWAYS_INFER_FRAME_LIMIT,
        'max_inference_frames': VIDEO_MAX_INFERENCE_FRAMES,
    }


def resolve_video_inference_stride(total_frames, selected_mode=None):
    budget = resolve_video_inference_budget(selected_mode)
    always_infer_limit = budget['always_infer_limit']
    max_inference_frames = budget['max_inference_frames']

    if total_frames <= 0 or total_frames <= always_infer_limit:
        return 1
    return max(1, int(np.ceil(total_frames / max_inference_frames)))


def process_video_job(job_id, input_path, output_stem, selected_mode):
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        update_video_job_record(job_id, **{
            'job_status': 'failed',
            'job_message': 'Unable to open the uploaded video.',
        })
        input_path.unlink(missing_ok=True)
        return

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0:
        fps = 24.0

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    inference_budget = resolve_video_inference_budget(selected_mode)
    inference_stride = resolve_video_inference_stride(total_frames, selected_mode)

    update_video_job_record(job_id, **{
        'video_total_frames': total_frames or None,
        'video_fps': round(fps, 2),
        'image_width': frame_width or None,
        'image_height': frame_height or None,
        'job_message': 'Video uploaded. Detection is running frame by frame.',
    })

    writer = None
    output_path = None
    json_artifact_path = GENERATED_MEDIA_DIR / f'{output_stem}.json'
    output_mime = 'video/mp4'
    frames_processed = 0
    detection_count = 0
    preview_output = None
    preview_detections = []
    preview_frame_index = None
    last_detections = []
    output_width = None
    output_height = None
    inference_frames = []
    tracker_state = {
        'step': 0,
        'next_person_index': 1,
        'active_tracks': [],
    }

    try:
        while True:
            success, frame_bgr = capture.read()
            if not success:
                break

            if frame_width <= 0 or frame_height <= 0:
                frame_height, frame_width = frame_bgr.shape[:2]

            output_frame_bgr = prepare_video_output_frame(frame_bgr)
            current_output_height, current_output_width = output_frame_bgr.shape[:2]

            if writer is None:
                output_width = current_output_width
                output_height = current_output_height
                writer, output_path, output_mime = create_compatible_video_writer(
                    output_stem,
                    fps,
                    output_width,
                    output_height,
                )
            elif current_output_width != output_width or current_output_height != output_height:
                output_frame_bgr = cv2.resize(
                    output_frame_bgr,
                    (output_width, output_height),
                    interpolation=cv2.INTER_AREA,
                )

            if frames_processed == 0 or frames_processed % inference_stride == 0:
                current_frame_index = frames_processed + 1
                inference_rgb = prepare_video_inference_frame(frame_bgr, selected_mode)
                phase1_output = run_phase1_pipeline(
                    selected_mode,
                    inference_rgb,
                    display_width=output_width,
                    display_height=output_height,
                    optimize_for_video=True,
                    include_model_artifacts=True,
                )
                phase1_output = assign_video_person_tracks(phase1_output, tracker_state)
                last_detections = phase1_output['detections']
                detection_count += len(last_detections)
                inference_frames.append({
                    'frame_index': current_frame_index,
                    'video_time_seconds': round((current_frame_index - 1) / fps, 3) if fps > 0 else None,
                    'detection_count': len(last_detections),
                    'phase1_output': phase1_output,
                })

                if last_detections or preview_output is None:
                    preview_output = phase1_output
                    preview_detections = list(last_detections)
                    preview_frame_index = current_frame_index

            annotate_display_detections(output_frame_bgr, last_detections)
            writer.write(output_frame_bgr)

            frames_processed += 1
            if frames_processed % 10 == 0 or frames_processed == 1:
                update_video_job_record(job_id, **{
                    'frames_processed': frames_processed,
                    'job_message': f'Processing video frames: {frames_processed}/{total_frames or "?"}',
                    'image_width': output_width,
                    'image_height': output_height,
                })

        if frames_processed == 0:
            raise ValueError('The uploaded video does not contain readable frames.')

        if preview_output is None:
            preview_output = {
                'objects': [],
                'humans': [],
                'faces': [],
                'emotions': [],
                'actions': [],
                'identifications': [],
            }

        if writer is not None:
            writer.release()
            writer = None

        completed_payload = {
            'job_status': 'completed',
            'job_message': 'Detected video is ready.',
            'result_video_url': f'/generated-media/{output_path.name}',
            'result_video_mime': output_mime,
            'result_json_url': f'/generated-media/{json_artifact_path.name}',
            'detections': preview_detections,
            'detection_count': detection_count,
            'image_width': output_width or frame_width,
            'image_height': output_height or frame_height,
            'phase1_output': preview_output,
            'frames_processed': frames_processed,
            'video_total_frames': total_frames or frames_processed,
            'video_fps': round(fps, 2),
        }
        completed_record_payload = {
            **(get_detection_record(job_id) or VIDEO_JOBS.get(job_id) or {}),
            **completed_payload,
            'artifact_version': 3,
            'artifact_schema': 'itc-advance-phase1-v1',
            'selected_mode_label': DETECTION_MODES[selected_mode]['label'],
            'model_manifest': build_model_artifact_manifest(selected_mode),
            'video_processing': {
                'input_filename': input_path.name,
                'result_video_filename': output_path.name,
                'artifact_filename': json_artifact_path.name,
                'input_frame_width': frame_width,
                'input_frame_height': frame_height,
                'output_frame_width': output_width or frame_width,
                'output_frame_height': output_height or frame_height,
                'fps': round(fps, 2),
                'total_frames': total_frames or frames_processed,
                'frames_processed': frames_processed,
                'inference_stride': inference_stride,
                'inference_frame_count': len(inference_frames),
                'max_inference_frames': inference_budget['max_inference_frames'],
                'always_infer_frame_limit': inference_budget['always_infer_limit'],
                'preview_frame_index': preview_frame_index,
                'preview_video_time_seconds': (
                    round((preview_frame_index - 1) / fps, 3)
                    if preview_frame_index and fps > 0 else None
                ),
            },
            'inference_frames': inference_frames,
        }
        artifact_payload = dict(completed_record_payload)
        artifact_payload.pop('source_video_path', None)
        write_json_artifact(json_artifact_path, artifact_payload)
        update_video_job_record(job_id, **completed_record_payload)
    except Exception as exc:
        update_video_job_record(job_id, **{
            'job_status': 'failed',
            'job_message': str(exc),
        })
        if output_path is not None:
            output_path.unlink(missing_ok=True)
        json_artifact_path.unlink(missing_ok=True)
    finally:
        capture.release()
        if writer is not None:
            writer.release()


def queue_video_job(input_path, selected_mode, source_video_original_name=None, source_video_origin_job_id=None):
    input_path = Path(input_path)
    media_stem = f'media_{uuid4().hex}'
    job_id = uuid4().hex
    VIDEO_JOBS[job_id] = build_video_job_context(
        job_id,
        selected_mode,
        source_video_filename=input_path.name,
        source_video_original_name=source_video_original_name or input_path.name,
        source_video_origin_job_id=source_video_origin_job_id,
        source_video_path=str(input_path),
    )
    persist_detection_record(job_id, VIDEO_JOBS[job_id])

    worker = threading.Thread(
        target=process_video_job,
        args=(job_id, input_path, media_stem, selected_mode),
        daemon=True,
    )
    worker.start()
    return job_id


def start_video_job(file_storage, selected_mode):
    input_suffix = Path(file_storage.filename or '').suffix.lower() or '.mp4'
    media_stem = f'media_{uuid4().hex}'
    input_path = VIDEO_UPLOAD_DIR / f'{media_stem}{input_suffix}'
    file_storage.save(str(input_path))
    return queue_video_job(
        input_path,
        selected_mode,
        source_video_original_name=file_storage.filename or input_path.name,
    )


def start_video_job_from_existing(source_job_id, selected_mode):
    source_job = get_detection_record(source_job_id)
    if not source_job or source_job.get('media_type') != 'video':
        raise ValueError('The selected video could not be found for reprocessing.')
    if source_job.get('job_status') == 'processing':
        raise ValueError('Wait for the current video job to finish before changing the detection mode.')

    source_video_path = source_job.get('source_video_path')
    if not source_video_path:
        raise ValueError('The original uploaded video is unavailable for reprocessing.')

    input_path = Path(source_video_path)
    if not input_path.exists():
        raise FileNotFoundError('The original uploaded video file is no longer available.')

    return queue_video_job(
        input_path,
        selected_mode,
        source_video_original_name=source_job.get('source_video_original_name') or input_path.name,
        source_video_origin_job_id=source_job_id,
    )


def get_label(names, cls_idx):
    if isinstance(names, dict):
        return str(names.get(cls_idx, cls_idx))
    if isinstance(names, (list, tuple)) and 0 <= cls_idx < len(names):
        return str(names[cls_idx])
    return str(cls_idx)


def as_int_point(x, y):
    return [int(round(x)), int(round(y))]


def estimate_face_landmarks(x, y, w, h):
    left_eye = as_int_point(x + w * 0.32, y + h * 0.38)
    right_eye = as_int_point(x + w * 0.68, y + h * 0.38)
    nose = as_int_point(x + w * 0.5, y + h * 0.58)
    mouth_left = as_int_point(x + w * 0.36, y + h * 0.76)
    mouth_right = as_int_point(x + w * 0.64, y + h * 0.76)
    return {
        'left_eye': left_eye,
        'right_eye': right_eye,
        'nose': nose,
        'mouth_left': mouth_left,
        'mouth_right': mouth_right,
        'source': 'estimated',
    }


def safe_detect_multiscale(cascade, gray_image, *, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)):
    if cascade is None or getattr(cascade, 'empty', lambda: False)():
        return np.empty((0, 4), dtype=np.int32)
    if gray_image is None or gray_image.size == 0 or gray_image.ndim < 2:
        return np.empty((0, 4), dtype=np.int32)
    if scaleFactor <= 1.0:
        return np.empty((0, 4), dtype=np.int32)

    image_height, image_width = gray_image.shape[:2]
    min_width = max(1, int(minSize[0]))
    min_height = max(1, int(minSize[1]))
    if image_width < min_width or image_height < min_height:
        return np.empty((0, 4), dtype=np.int32)

    try:
        cascade_input = np.ascontiguousarray(gray_image)
        with CASCADE_DETECTION_LOCK:
            return cascade.detectMultiScale(
                cascade_input,
                scaleFactor=scaleFactor,
                minNeighbors=minNeighbors,
                minSize=(min_width, min_height),
            )
    except cv2.error:
        return np.empty((0, 4), dtype=np.int32)


def detect_face_landmarks(model, gray_image, x, y, w, h):
    landmarks = estimate_face_landmarks(x, y, w, h)
    roi_gray = gray_image[y:y + h, x:x + w]
    if roi_gray.size == 0:
        return landmarks

    eye_cascade = model.get('eye_cascade')
    if eye_cascade is not None:
        eye_region = roi_gray[: max(1, int(h * 0.6)), :]
        eyes = safe_detect_multiscale(
            eye_cascade,
            eye_region,
            scaleFactor=1.1,
            minNeighbors=6,
            minSize=(max(10, w // 10), max(10, h // 10)),
        )
        if len(eyes) >= 2:
            sorted_eyes = sorted(eyes, key=lambda eye_box: eye_box[0])[:2]
            left_eye_box, right_eye_box = sorted_eyes
            landmarks['left_eye'] = as_int_point(
                x + left_eye_box[0] + left_eye_box[2] / 2,
                y + left_eye_box[1] + left_eye_box[3] / 2,
            )
            landmarks['right_eye'] = as_int_point(
                x + right_eye_box[0] + right_eye_box[2] / 2,
                y + right_eye_box[1] + right_eye_box[3] / 2,
            )
            landmarks['source'] = 'cascade_heuristic'

    smile_cascade = model.get('smile_cascade')
    if smile_cascade is not None:
        smile_region_y = int(h * 0.45)
        smile_region = roi_gray[smile_region_y:, :]
        smiles = safe_detect_multiscale(
            smile_cascade,
            smile_region,
            scaleFactor=1.7,
            minNeighbors=20,
            minSize=(max(20, w // 5), max(12, h // 10)),
        )
        if len(smiles) > 0:
            smile_box = max(smiles, key=lambda smile: smile[2] * smile[3])
            smile_x, smile_y, smile_w, smile_h = smile_box
            smile_y += smile_region_y
            mouth_center_y = y + smile_y + smile_h / 2
            landmarks['mouth_left'] = as_int_point(x + smile_x, mouth_center_y)
            landmarks['mouth_right'] = as_int_point(x + smile_x + smile_w, mouth_center_y)
            landmarks['source'] = 'cascade_heuristic'

    eye_mid_x = (landmarks['left_eye'][0] + landmarks['right_eye'][0]) / 2
    mouth_mid_y = (landmarks['mouth_left'][1] + landmarks['mouth_right'][1]) / 2
    landmarks['nose'] = as_int_point(eye_mid_x, (landmarks['left_eye'][1] + mouth_mid_y) / 2)
    return landmarks


def face_rect_area(rect):
    return max(0, int(rect[2])) * max(0, int(rect[3]))


def face_rect_iou(rect_a, rect_b):
    ax1, ay1, aw, ah = [int(value) for value in rect_a]
    bx1, by1, bw, bh = [int(value) for value in rect_b]
    ax2 = ax1 + aw
    ay2 = ay1 + ah
    bx2 = bx1 + bw
    by2 = by1 + bh

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    intersection = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    if intersection == 0:
        return 0.0

    union = face_rect_area(rect_a) + face_rect_area(rect_b) - intersection
    return intersection / union if union > 0 else 0.0


def merge_face_rectangles(rectangles, iou_threshold=0.35):
    merged = []
    for rect in sorted(rectangles, key=face_rect_area, reverse=True):
        if any(face_rect_iou(rect, existing) >= iou_threshold for existing in merged):
            continue
        merged.append(rect)
    return sorted(merged, key=lambda rect: (int(rect[1]), int(rect[0])))


def run_face_detection(model, image_np):
    if image_np is None or image_np.size == 0 or image_np.ndim < 2:
        return []
    if image_np.ndim == 2:
        gray = image_np
    else:
        gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    landmark_gray = gray
    faces = safe_detect_multiscale(
        model['cascade'],
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
    )
    if len(faces) == 0:
        equalized_gray = cv2.equalizeHist(gray)
        faces = safe_detect_multiscale(
            model['cascade'],
            equalized_gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
        )
        if len(faces) > 0:
            landmark_gray = equalized_gray

    if len(faces) == 0:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        relaxed_candidates = []
        min_edge = max(24, int(min(gray.shape[:2]) * 0.06))
        for candidate_gray in (gray, clahe):
            for scale_factor, min_neighbors in ((1.06, 5), (1.04, 5)):
                relaxed_candidates.extend(
                    safe_detect_multiscale(
                        model['cascade'],
                        candidate_gray,
                        scaleFactor=scale_factor,
                        minNeighbors=min_neighbors,
                        minSize=(min_edge, min_edge),
                    )
                )
        faces = merge_face_rectangles(relaxed_candidates)
        if len(faces) > 0:
            landmark_gray = gray

    if len(faces) == 0:
        return []

    detections = []
    for x, y, w, h in sorted(faces, key=lambda box: (box[1], box[0])):
        detections.append({
            'x1': int(x),
            'y1': int(y),
            'x2': int(x + w),
            'y2': int(y + h),
            'confidence': 1.0,
            'label': 'face',
            'landmarks': detect_face_landmarks(model, landmark_gray, int(x), int(y), int(w), int(h)),
        })
    return detections


def normalize_keypoints(keypoints, keypoint_scores, image_width, image_height, keypoint_names):
    max_x = max(0, image_width - 1)
    max_y = max(0, image_height - 1)
    normalized = []
    visible_total = 0

    for idx, name in enumerate(keypoint_names):
        raw_point = keypoints[idx]
        raw_score = keypoint_scores[idx] if keypoint_scores is not None else 1.0
        is_visible = bool(float(raw_point[2]) > 0)
        if is_visible:
            visible_total += 1

        normalized.append({
            'name': str(name),
            'x': max(0, min(int(round(float(raw_point[0]))), max_x)),
            'y': max(0, min(int(round(float(raw_point[1]))), max_y)),
            'score': float(raw_score),
            'visible': is_visible,
        })

    return normalized, visible_total


def draw_pose_overlay(image_bgr, keypoints):
    if not keypoints:
        return

    visible_points = {
        point['name']: (int(point['x']), int(point['y']))
        for point in keypoints
        if point.get('visible')
    }

    for start_name, end_name in COCO_PERSON_SKELETON_EDGES:
        start_point = visible_points.get(start_name)
        end_point = visible_points.get(end_name)
        if start_point is None or end_point is None:
            continue
        cv2.line(image_bgr, start_point, end_point, (255, 191, 0), 2, cv2.LINE_AA)

    for point in keypoints:
        if not point.get('visible'):
            continue
        cv2.circle(
            image_bgr,
            (int(point['x']), int(point['y'])),
            3,
            (255, 140, 0),
            -1,
            lineType=cv2.LINE_AA,
        )


def run_pose_detection(model, image_np):
    detector = model['model']
    image_height, image_width = image_np.shape[:2]
    image_tensor = torch.from_numpy(image_np.transpose(2, 0, 1)).float().div(255.0).to(TORCH_DEVICE)

    with torch.inference_mode():
        outputs = detector([image_tensor])[0]

    detections = []
    boxes = outputs.get('boxes')
    labels = outputs.get('labels')
    scores = outputs.get('scores')
    keypoints = outputs.get('keypoints')
    keypoints_scores = outputs.get('keypoints_scores')

    if boxes is None or labels is None or scores is None or keypoints is None:
        return detections

    resolved_keypoint_names = tuple(model.get('keypoint_names') or COCO_PERSON_KEYPOINT_NAMES)
    for box, label, score, person_keypoints, person_keypoint_scores in zip(
        boxes.cpu().numpy(),
        labels.cpu().numpy(),
        scores.cpu().numpy(),
        keypoints.cpu().numpy(),
        keypoints_scores.cpu().numpy() if keypoints_scores is not None else [None] * len(boxes),
    ):
        if int(label) != 1 or float(score) < POSE_DETECTION_THRESHOLD:
            continue

        x1, y1, x2, y2 = clamp_box(box[0], box[1], box[2], box[3], image_width, image_height)
        if x2 <= x1 or y2 <= y1:
            continue

        normalized_keypoints, visible_total = normalize_keypoints(
            person_keypoints,
            person_keypoint_scores,
            image_width,
            image_height,
            resolved_keypoint_names,
        )
        detections.append({
            'x1': x1,
            'y1': y1,
            'x2': x2,
            'y2': y2,
            'confidence': float(score),
            'label': 'person',
            'keypoints': normalized_keypoints,
            'visible_keypoint_count': visible_total,
            'keypoint_count': len(normalized_keypoints),
        })

    return detections


def run_detector_detection(model, image_np):
    detector = model['model']
    detections = []

    if model.get('runtime') == 'ultralytics':
        results = detector.predict(source=image_np, imgsz=640, device=device_string(), verbose=False)
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy()
        names = results[0].names
    else:
        results = detector(image_np, size=640)
        raw_boxes = results.xyxy[0].cpu().numpy()
        if raw_boxes.size == 0:
            return detections

        xyxy = raw_boxes[:, :4]
        confidences = raw_boxes[:, 4]
        class_ids = raw_boxes[:, 5]
        names = detector.names

    class_filter = model.get('class_filter') or None
    output_label = model.get('output_label')

    for box, conf, cls in zip(xyxy, confidences, class_ids):
        x1, y1, x2, y2 = box
        cls_idx = int(cls)
        label = get_label(names, cls_idx).strip()
        if class_filter and label.lower() not in class_filter:
            continue

        detections.append({
            'x1': int(x1),
            'y1': int(y1),
            'x2': int(x2),
            'y2': int(y2),
            'confidence': float(conf),
            'label': output_label or label,
        })

    return detections


def format_entity_label(label):
    return str(label or '').replace('_', ' ').replace('-', ' ').strip().title() or 'Detection'


def format_overlay_text(label, confidence):
    return f'{format_entity_label(label)} ({float(confidence):.2f})'


def coerce_positive_int(value):
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def human_label_metadata(det):
    person_index = coerce_positive_int(det.get('person_index'))
    if person_index is None:
        det_id = str(det.get('id') or '').strip().lower()
        prefix, _, suffix = det_id.rpartition('_')
        if prefix in {'human', 'person'} and suffix.isdigit():
            person_index = int(suffix)

    person_label = str(det.get('person_label') or '').strip()
    if not person_label and person_index is not None:
        person_label = f'Person {person_index}'
    if not person_label:
        person_label = 'Person'

    return {
        'person_index': person_index,
        'person_label': person_label,
    }


def format_human_overlay_text(det):
    person_meta = human_label_metadata(det)
    return f"{person_meta['person_label']} ({float(det.get('confidence') or 0.0):.2f})"


def build_overlay_label(det):
    if det.get('display_label'):
        return det['display_label']

    overlay_lines = det.get('overlay_lines') or []
    if overlay_lines:
        return ' | '.join(overlay_lines)

    return format_overlay_text(det.get('label', 'detection'), det.get('confidence', 0.0))


def next_frame_metadata():
    return {
        'frame_id': next(FRAME_COUNTER),
        'timestamp': datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z'),
    }


def safe_positive_int(value, fallback):
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return fallback
    return parsed if parsed > 0 else fallback


def build_spatial_context(image_np, display_width=None, display_height=None):
    model_height, model_width = image_np.shape[:2]
    resolved_display_width = safe_positive_int(display_width, model_width)
    resolved_display_height = safe_positive_int(display_height, model_height)
    return {
        'model_width': model_width,
        'model_height': model_height,
        'display_width': resolved_display_width,
        'display_height': resolved_display_height,
        'scale_x': resolved_display_width / model_width if model_width else 1.0,
        'scale_y': resolved_display_height / model_height if model_height else 1.0,
    }


def scale_box_coordinates(det, spatial_context=None):
    if not spatial_context:
        return {
            'x1': int(round(det['x1'])),
            'y1': int(round(det['y1'])),
            'x2': int(round(det['x2'])),
            'y2': int(round(det['y2'])),
        }

    scale_x = spatial_context['scale_x']
    scale_y = spatial_context['scale_y']
    return {
        'x1': int(round(det['x1'] * scale_x)),
        'y1': int(round(det['y1'] * scale_y)),
        'x2': int(round(det['x2'] * scale_x)),
        'y2': int(round(det['y2'] * scale_y)),
    }


def scale_keypoints(keypoints, spatial_context=None):
    if not keypoints:
        return []

    if not spatial_context:
        return [
            {
                **point,
                'x': int(round(point['x'])),
                'y': int(round(point['y'])),
            }
            for point in keypoints
        ]

    scale_x = spatial_context['scale_x']
    scale_y = spatial_context['scale_y']
    return [
        {
            **point,
            'x': int(round(point['x'] * scale_x)),
            'y': int(round(point['y'] * scale_y)),
        }
        for point in keypoints
    ]


def scale_point(point, spatial_context=None):
    if not isinstance(point, (list, tuple)) or len(point) < 2:
        return point

    if not spatial_context:
        return [
            int(round(point[0])),
            int(round(point[1])),
        ]

    return [
        int(round(point[0] * spatial_context['scale_x'])),
        int(round(point[1] * spatial_context['scale_y'])),
    ]


def scale_landmarks(landmarks, spatial_context=None):
    if not landmarks:
        return None

    scaled = {}
    for key, value in landmarks.items():
        if key == 'source':
            scaled[key] = value
            continue
        scaled[key] = scale_point(value, spatial_context)
    return scaled


def as_bbox(det, spatial_context=None):
    scaled = scale_box_coordinates(det, spatial_context)
    return {
        'x': scaled['x1'],
        'y': scaled['y1'],
        'width': max(0, scaled['x2'] - scaled['x1']),
        'height': max(0, scaled['y2'] - scaled['y1']),
    }


def bbox_to_detection_box(bbox):
    if not isinstance(bbox, dict):
        return {'x1': 0, 'y1': 0, 'x2': 0, 'y2': 0}

    x = int(round(bbox.get('x') or 0))
    y = int(round(bbox.get('y') or 0))
    width = max(0, int(round(bbox.get('width') or 0)))
    height = max(0, int(round(bbox.get('height') or 0)))
    return {
        'x1': x,
        'y1': y,
        'x2': x + width,
        'y2': y + height,
    }


def box_center(det):
    return (
        (float(det.get('x1') or 0) + float(det.get('x2') or 0)) / 2.0,
        (float(det.get('y1') or 0) + float(det.get('y2') or 0)) / 2.0,
    )


def normalized_center_distance(det_a, det_b):
    ax, ay = box_center(det_a)
    bx, by = box_center(det_b)
    distance = float(np.hypot(ax - bx, ay - by))
    diag = float(np.hypot(
        max(1.0, float(det_a.get('x2') or 0) - float(det_a.get('x1') or 0), float(det_b.get('x2') or 0) - float(det_b.get('x1') or 0)),
        max(1.0, float(det_a.get('y2') or 0) - float(det_a.get('y1') or 0), float(det_b.get('y2') or 0) - float(det_b.get('y1') or 0)),
    ))
    return distance / max(1.0, diag)


def box_size_similarity(det_a, det_b):
    area_a = float(box_area(det_a))
    area_b = float(box_area(det_b))
    if area_a <= 0 or area_b <= 0:
        return 0.0
    return min(area_a, area_b) / max(area_a, area_b)


def video_track_match_score(track_box, detection_box):
    iou = compute_iou(track_box, detection_box)
    center_distance = normalized_center_distance(track_box, detection_box)
    if iou < VIDEO_TRACK_MIN_IOU and center_distance > VIDEO_TRACK_MAX_CENTER_DISTANCE:
        return None

    size_similarity = box_size_similarity(track_box, detection_box)
    score = (
        iou * 1.2
        + (1.0 - min(center_distance, 1.0)) * 0.7
        + size_similarity * 0.25
    )
    return {
        'score': score,
        'iou': iou,
        'center_distance': center_distance,
        'size_similarity': size_similarity,
    }


def sort_detections(detections):
    return sorted(detections, key=lambda det: (int(det['y1']), int(det['x1']), -box_area(det)))


def assign_entity_ids(detections, prefix):
    for idx, det in enumerate(detections, start=1):
        det['id'] = f'{prefix}_{idx}'
    return detections


def box_contains(inner_det, outer_det):
    return (
        inner_det['x1'] >= outer_det['x1']
        and inner_det['y1'] >= outer_det['y1']
        and inner_det['x2'] <= outer_det['x2']
        and inner_det['y2'] <= outer_det['y2']
    )


def match_face_to_human(face_det, human_detections):
    if not human_detections:
        return None

    containing_humans = [
        human_det for human_det in human_detections
        if box_contains(face_det, human_det)
    ]
    if not containing_humans:
        return None

    return max(containing_humans, key=lambda human_det: compute_iou(face_det, human_det))


def map_faces_to_humans(face_detections, human_detections):
    for face_det in face_detections:
        parent_human = match_face_to_human(face_det, human_detections)
        face_det['parent_human_id'] = parent_human['id'] if parent_human else None
    return face_detections


def build_human_proxy_from_face(face_det, image_width, image_height):
    face_width = max(1, int(face_det['x2']) - int(face_det['x1']))
    face_height = max(1, int(face_det['y2']) - int(face_det['y1']))
    x1, y1, x2, y2 = clamp_box(
        face_det['x1'] - face_width * FACE_PROXY_HUMAN_PAD_X_RATIO,
        face_det['y1'] - face_height * FACE_PROXY_HUMAN_PAD_TOP_RATIO,
        face_det['x2'] + face_width * FACE_PROXY_HUMAN_PAD_X_RATIO,
        face_det['y2'] + face_height * FACE_PROXY_HUMAN_PAD_BOTTOM_RATIO,
        image_width,
        image_height,
    )
    return {
        'x1': x1,
        'y1': y1,
        'x2': x2,
        'y2': y2,
        'label': 'person',
        'confidence': float(face_det.get('confidence') or 0.0),
        'source_model': 'human_proxy_from_face',
        'proxy_face_id': face_det.get('id'),
    }


def ensure_human_hierarchy_from_faces(human_detections, face_detections, image_np):
    if not face_detections:
        return human_detections, face_detections

    image_height, image_width = image_np.shape[:2]
    mapped_faces = map_faces_to_humans(face_detections, human_detections)
    unmatched_faces = [face_det for face_det in mapped_faces if not face_det.get('parent_human_id')]
    if not unmatched_faces:
        return human_detections, filter_mapped_faces(mapped_faces)

    synthetic_humans = []
    next_human_index = len(human_detections) + 1
    for offset, face_det in enumerate(unmatched_faces, start=next_human_index):
        human_det = build_human_proxy_from_face(face_det, image_width, image_height)
        human_det['id'] = f'human_{offset}'
        synthetic_humans.append(human_det)

    augmented_humans = sort_detections([*human_detections, *synthetic_humans])
    mapped_faces = map_faces_to_humans(mapped_faces, augmented_humans)
    return augmented_humans, filter_mapped_faces(mapped_faces)


def is_uncertain(confidence, category):
    threshold = UNCERTAINTY_THRESHOLDS.get(category)
    return threshold is not None and confidence is not None and confidence < threshold


def uncertainty_reason(confidence, category):
    threshold = UNCERTAINTY_THRESHOLDS.get(category)
    if threshold is None or confidence is None or confidence >= threshold:
        return None
    return f'confidence_below_{threshold:.2f}'


def box_area(det):
    width = max(0, det['x2'] - det['x1'])
    height = max(0, det['y2'] - det['y1'])
    return width * height


def compute_iou(det_a, det_b):
    x1 = max(det_a['x1'], det_b['x1'])
    y1 = max(det_a['y1'], det_b['y1'])
    x2 = min(det_a['x2'], det_b['x2'])
    y2 = min(det_a['y2'], det_b['y2'])

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)
    intersection = intersection_width * intersection_height
    if intersection == 0:
        return 0.0

    union = box_area(det_a) + box_area(det_b) - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def assign_video_person_tracks(phase1_output, tracker_state):
    humans = phase1_output.get('humans') or []
    current_step = safe_positive_int(tracker_state.get('step'), 0) + 1
    tracker_state['step'] = current_step
    active_tracks = [
        dict(track)
        for track in tracker_state.get('active_tracks') or []
        if current_step - safe_positive_int(track.get('last_seen_step'), current_step) <= VIDEO_TRACK_MAX_MISSED_INFERENCES
    ]

    if not humans:
        tracker_state['active_tracks'] = active_tracks
        return phase1_output

    next_person_index = safe_positive_int(tracker_state.get('next_person_index'), 1)
    assignments = {}
    candidate_pairs = []
    detection_boxes = []
    for det_index, human_det in enumerate(humans):
        detection_boxes.append(bbox_to_detection_box(human_det.get('bbox')))
        for track_index, track in enumerate(active_tracks):
            person_index = safe_positive_int(track.get('person_index'), 0)
            if person_index is None:
                continue
            match_meta = video_track_match_score(track.get('box') or {}, detection_boxes[-1])
            if match_meta is None:
                continue
            candidate_pairs.append({
                'track_index': track_index,
                'det_index': det_index,
                **match_meta,
                'person_index': person_index,
            })

    candidate_pairs.sort(
        key=lambda pair: (
            pair['score'],
            pair['iou'],
            -pair['center_distance'],
            pair['size_similarity'],
            -pair['person_index'],
        ),
        reverse=True,
    )

    assigned_track_indices = set()
    assigned_detection_indices = set()
    matched_detection_to_track = {}
    for pair in candidate_pairs:
        if pair['track_index'] in assigned_track_indices or pair['det_index'] in assigned_detection_indices:
            continue
        assigned_track_indices.add(pair['track_index'])
        assigned_detection_indices.add(pair['det_index'])
        matched_detection_to_track[pair['det_index']] = pair['track_index']

    for det_index, human_det in enumerate(humans):
        old_human_id = human_det.get('id')
        if not old_human_id:
            continue

        current_box = detection_boxes[det_index]
        track_index = matched_detection_to_track.get(det_index)
        if track_index is not None:
            matched_track = active_tracks[track_index]
            person_index = safe_positive_int(matched_track.get('person_index'), next_person_index)
            matched_track['box'] = current_box
            matched_track['last_seen_step'] = current_step
        else:
            person_index = next_person_index
            next_person_index += 1
            active_tracks.append({
                'person_index': person_index,
                'box': current_box,
                'last_seen_step': current_step,
            })

        assignments[old_human_id] = {
            'person_index': person_index,
            'person_label': f'Person {person_index}',
            'tracked_human_id': f'person_{person_index}',
        }

    tracker_state['active_tracks'] = active_tracks
    tracker_state['next_person_index'] = next_person_index

    if not assignments:
        return phase1_output

    def apply_human_tracking(det):
        tracked = assignments.get(det.get('id'))
        if tracked is None:
            return det
        det['person_index'] = tracked['person_index']
        det['person_label'] = tracked['person_label']
        det['id'] = tracked['tracked_human_id']
        return det

    for det in humans:
        apply_human_tracking(det)

    for det in phase1_output.get('faces') or []:
        tracked = assignments.get(det.get('parent_human_id'))
        if tracked is not None:
            det['parent_human_id'] = tracked['tracked_human_id']

    for det in phase1_output.get('actions') or []:
        tracked = assignments.get(det.get('human_id'))
        if tracked is not None:
            det['human_id'] = tracked['tracked_human_id']

    for det in phase1_output.get('detections') or []:
        tracked = assignments.get(det.get('id'))
        if tracked is None:
            tracked = assignments.get(det.get('parent_human_id'))
            if tracked is not None:
                det['parent_human_id'] = tracked['tracked_human_id']
                continue
        if tracked is None:
            continue
        det['id'] = tracked['tracked_human_id']
        det['person_index'] = tracked['person_index']
        det['person_label'] = tracked['person_label']
        if str(det.get('label', '')).strip().lower() in HUMAN_CLASS_LABELS:
            overlay_lines = list(det.get('overlay_lines') or ())
            if overlay_lines:
                overlay_lines[0] = format_human_overlay_text(det)
                det['overlay_lines'] = overlay_lines
            det['display_label'] = ' | '.join(det.get('overlay_lines') or ())
            det['overlay_label'] = det['display_label']

    model_artifacts = phase1_output.get('model_artifacts') or {}
    for det in model_artifacts.get('humans') or []:
        apply_human_tracking(det)

    for det in model_artifacts.get('faces') or []:
        tracked = assignments.get(det.get('parent_human_id'))
        if tracked is not None:
            det['parent_human_id'] = tracked['tracked_human_id']

    for det in model_artifacts.get('actions') or []:
        tracked = assignments.get(det.get('human_id'))
        if tracked is not None:
            det['human_id'] = tracked['tracked_human_id']

    return phase1_output


def merge_human_detections(human_detections, supplemental_detections, allow_unmatched_append=True):
    merged = [dict(det) for det in human_detections]

    for supplemental_det in supplemental_detections:
        supplemental_copy = dict(supplemental_det)
        best_match = None
        best_iou = 0.0

        for human_det in merged:
            iou = compute_iou(human_det, supplemental_copy)
            if iou > best_iou:
                best_iou = iou
                best_match = human_det

        if best_match is not None and best_iou >= POSE_HUMAN_MATCH_IOU_THRESHOLD:
            supplemental_visible = int(supplemental_copy.get('visible_keypoint_count') or 0)
            existing_visible = int(best_match.get('visible_keypoint_count') or 0)
            if supplemental_copy.get('keypoints') and supplemental_visible >= existing_visible:
                best_match['keypoints'] = supplemental_copy['keypoints']
                best_match['visible_keypoint_count'] = supplemental_copy.get('visible_keypoint_count')
                best_match['keypoint_count'] = supplemental_copy.get('keypoint_count')
            supplemental_source = str(supplemental_copy.get('source_model') or '').strip()
            if supplemental_source:
                existing_source = str(best_match.get('source_model') or '').strip()
                existing_parts = [part for part in existing_source.split('+') if part]
                if supplemental_source not in existing_parts:
                    best_match['source_model'] = '+'.join(existing_parts + [supplemental_source]) if existing_parts else supplemental_source
            continue

        if allow_unmatched_append:
            merged.append(supplemental_copy)

    return sort_detections(merged)


def human_detection_has_confirmation(det, mapped_human_ids=None):
    mapped_human_ids = mapped_human_ids or set()
    if det.get('proxy_face_id'):
        return True
    if det.get('id') in mapped_human_ids:
        return True

    visible_total = int(det.get('visible_keypoint_count') or 0)
    return bool(det.get('keypoints')) and visible_total >= HUMAN_POSE_VALIDATION_MIN_VISIBLE_KEYPOINTS


def filter_unconfirmed_humans(human_detections, face_detections):
    if not human_detections:
        return human_detections

    mapped_human_ids = {
        face_det.get('parent_human_id')
        for face_det in face_detections
        if face_det.get('parent_human_id')
    }

    if not any(human_detection_has_confirmation(det, mapped_human_ids) for det in human_detections):
        return human_detections

    filtered = [
        det for det in human_detections
        if human_detection_has_confirmation(det, mapped_human_ids)
    ]
    return filtered or human_detections

def filter_combined_detections(human_detections, object_detections):
    filtered_humans = [
        det for det in human_detections
        if det['confidence'] >= COMBINED_CONFIDENCE_THRESHOLDS['human']
    ]
    filtered_objects = []

    for det in object_detections:
        if det['confidence'] < COMBINED_CONFIDENCE_THRESHOLDS['object']:
            continue

        if det['label'].strip().lower() == 'person':
            if any(compute_iou(det, human_det) >= PERSON_OVERLAP_IOU_THRESHOLD for human_det in filtered_humans):
                continue

        filtered_objects.append(det)

    return filtered_humans, filtered_objects


def finalize_detections(detections):
    for det in detections:
        det['overlay_label'] = build_overlay_label(det)
    return detections


def clamp_box(x1, y1, x2, y2, width, height):
    return (
        max(0, min(int(x1), width)),
        max(0, min(int(y1), height)),
        max(0, min(int(x2), width)),
        max(0, min(int(y2), height)),
    )


def expand_box(x1, y1, x2, y2, width, height, ratio):
    box_width = max(0, x2 - x1)
    box_height = max(0, y2 - y1)
    pad_x = box_width * ratio
    pad_y = box_height * ratio
    return clamp_box(x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y, width, height)

def preprocess_h5_face_crops(face_crops, input_size):
    width, height = input_size
    arrays = []

    for crop in face_crops:
        grayscale = crop.convert('L').resize((width, height), Image.Resampling.BILINEAR)
        arrays.append(np.asarray(grayscale, dtype=np.float32) / 255.0)

    batch = np.stack(arrays, axis=0)[:, None, :, :]
    return torch.from_numpy(batch)


def annotate_face_emotions(image_np, face_detections):
    emotion_bundle = get_optional_model_bundle('emotion')
    if emotion_bundle is None or not face_detections:
        return face_detections

    image = Image.fromarray(image_np)
    image_width, image_height = image.size
    face_crops = []
    valid_indices = []

    for idx, det in enumerate(face_detections):
        x1, y1, x2, y2 = clamp_box(det['x1'], det['y1'], det['x2'], det['y2'], image_width, image_height)
        if x2 <= x1 or y2 <= y1:
            continue
        face_crops.append(image.crop((x1, y1, x2, y2)))
        valid_indices.append(idx)

    if not face_crops:
        return face_detections

    model = emotion_bundle['model']
    labels = emotion_bundle['labels']

    if emotion_bundle.get('runtime') == 'keras_h5':
        inputs = preprocess_h5_face_crops(face_crops, emotion_bundle['input_size']).to(TORCH_DEVICE)
        with torch.inference_mode():
            logits = model(inputs)
            probabilities = torch.softmax(logits, dim=-1)
    else:
        processor = emotion_bundle['processor']
        inputs = move_to_device(processor(images=face_crops, return_tensors='pt'))
        with torch.inference_mode():
            logits = model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1)

    for probs_idx, det_idx in enumerate(valid_indices):
        probs = probabilities[probs_idx]
        top_idx = int(probs.argmax().item())
        emotion_confidence = float(probs[top_idx].item())
        emotion_label = labels[top_idx] if top_idx < len(labels) else f'emotion_{top_idx}'
        emotion_scores = {
            labels[label_idx] if label_idx < len(labels) else f'emotion_{label_idx}': float(probs[label_idx].item())
            for label_idx in range(len(probs))
        }
        face_detections[det_idx]['emotion_label'] = emotion_label
        face_detections[det_idx]['emotion_confidence'] = emotion_confidence
        face_detections[det_idx]['emotion_scores'] = emotion_scores
        face_detections[det_idx]['display_label'] = (
            f"{face_detections[det_idx]['label']} | {emotion_label} {emotion_confidence:.2f}"
        )

    return face_detections


def detect_objects(frame, mode='combined'):
    detections = []
    object_bundle = get_optional_model_bundle('object')
    human_bundle = get_optional_model_bundle('human')

    if mode in {'combined', 'object'} and object_bundle is not None:
        detections = run_detector_detection(object_bundle, frame)
        for det in detections:
            det['source_model'] = 'object'
    elif mode == 'pose' and model_is_available('pose'):
        detections = run_pose_detection(get_model_bundle('pose'), frame)
        for det in detections:
            det['label'] = 'person'
            det['source_model'] = 'pose'
    elif mode in {'human', 'action'} and human_bundle is not None:
        detections = run_detector_detection(human_bundle, frame)
        for det in detections:
            det['label'] = 'person'
            det['source_model'] = 'human'
        if mode == 'action' and model_is_available('pose'):
            pose_detections = run_pose_detection(get_model_bundle('pose'), frame)
            for det in pose_detections:
                det['label'] = 'person'
                det['source_model'] = 'pose'
            detections = merge_human_detections(detections, pose_detections)
    elif mode == 'action' and model_is_available('pose'):
        detections = run_pose_detection(get_model_bundle('pose'), frame)
        for det in detections:
            det['label'] = 'person'
            det['source_model'] = 'pose'

    return sort_detections(detections)


def run_combined_detections(frame, include_pose=True):
    object_detections = []
    object_bundle = get_optional_model_bundle('object')
    if object_bundle is not None:
        object_detections = run_detector_detection(object_bundle, frame)
        for det in object_detections:
            det['source_model'] = 'object'

    human_detections = []
    human_bundle = get_optional_model_bundle('human')
    if human_bundle is not None:
        human_detections = run_detector_detection(human_bundle, frame)
        for det in human_detections:
            det['label'] = 'person'
            det['source_model'] = 'human'

    object_person_detections = extract_humans(object_detections)
    if object_person_detections:
        for det in object_person_detections:
            det['source_model'] = det.get('source_model', 'object')
        human_detections = merge_human_detections(
            human_detections,
            object_person_detections,
            allow_unmatched_append=False,
        )

    if include_pose and model_is_available('pose'):
        pose_detections = run_pose_detection(get_model_bundle('pose'), frame)
        for det in pose_detections:
            det['label'] = 'person'
            det['source_model'] = 'pose'
        human_detections = merge_human_detections(human_detections, pose_detections)

    human_detections, object_detections = filter_combined_detections(human_detections, object_detections)
    return sort_detections(object_detections), sort_detections(human_detections)


def extract_humans(objects):
    humans = []

    for obj_det in objects:
        if str(obj_det.get('label', '')).strip().lower() not in HUMAN_CLASS_LABELS:
            continue

        human_det = dict(obj_det)
        human_det['label'] = 'person'
        humans.append(human_det)

    return sort_detections(humans)


def detect_faces(frame):
    face_bundle = get_optional_model_bundle('face')
    if face_bundle is None:
        return []

    detections = run_face_detection(face_bundle, frame)
    for det in detections:
        det['source_model'] = 'face'
    return sort_detections(detections)


def normalize_emotion_output(emotion):
    normalized = dict(emotion or {})
    dominant_emotion = normalized.get('dominant_emotion') or normalized.get('label')
    emotion_scores = normalized.get('emotion_scores')
    if emotion_scores is None:
        emotion_scores = normalized.get('scores')
    normalized['dominant_emotion'] = dominant_emotion
    normalized['label'] = dominant_emotion
    normalized['emotion_scores'] = emotion_scores
    normalized['scores'] = emotion_scores
    return normalized


def normalize_action_output(action):
    normalized = dict(action or {})
    action_label = normalized.get('action') or normalized.get('label')
    normalized['action'] = action_label
    normalized['label'] = action_label
    return normalized


def detect_emotions(frame, face_detections):
    annotated_faces = annotate_face_emotions(frame, face_detections)
    emotions = []

    for face_det in annotated_faces:
        if not face_det.get('emotion_label'):
            continue

        emotions.append({
            'face_id': face_det['id'],
            'parent_human_id': face_det.get('parent_human_id'),
            'dominant_emotion': face_det['emotion_label'],
            'label': face_det['emotion_label'],
            'confidence': face_det.get('emotion_confidence'),
            'emotion_scores': face_det.get('emotion_scores'),
        })

    return annotated_faces, emotions


def build_human_summaries(human_detections, face_detections, emotions):
    emotions_by_face_id = {emotion['face_id']: emotion for emotion in emotions}

    for human_det in human_detections:
        linked_faces = [
            face_det for face_det in face_detections
            if face_det.get('parent_human_id') == human_det['id']
        ]
        primary_face = max(
            linked_faces,
            key=lambda face_det: face_det.get('emotion_confidence', face_det.get('confidence', 0.0)),
            default=None,
        )
        linked_emotion = emotions_by_face_id.get(primary_face['id']) if primary_face else None
        human_det['summary'] = {
            'face': 'Yes' if primary_face else 'No',
            'emotion': format_entity_label(linked_emotion['label']) if linked_emotion else 'N/A',
            'action': format_entity_label(human_det.get('action_label')) if human_det.get('action_label') else 'N/A',
        }

    return human_detections


def annotate_human_actions(image_np, human_detections):
    action_bundle = get_optional_model_bundle('action')
    if action_bundle is None or not human_detections:
        return human_detections

    image = Image.fromarray(image_np)
    image_width, image_height = image.size
    human_crops = []
    valid_indices = []

    for idx, det in enumerate(human_detections):
        x1, y1, x2, y2 = expand_box(
            det['x1'],
            det['y1'],
            det['x2'],
            det['y2'],
            image_width,
            image_height,
            ACTION_CROP_EXPANSION_RATIO,
        )
        if x2 <= x1 or y2 <= y1:
            continue
        human_crops.append(image.crop((x1, y1, x2, y2)))
        valid_indices.append(idx)

    if not human_crops:
        return human_detections

    model = action_bundle['model']
    labels = action_bundle['labels']

    if action_bundle.get('runtime') == 'hf_image_classification':
        processor = action_bundle['processor']
        inputs = move_to_device(processor(images=human_crops, return_tensors='pt'))
        with torch.inference_mode():
            logits = model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1)
    else:
        batch = torch.stack([action_bundle['transform'](crop) for crop in human_crops], dim=0).to(TORCH_DEVICE)
        with torch.inference_mode():
            logits = model(batch)
            probabilities = torch.softmax(logits, dim=-1)

    for probs_idx, det_idx in enumerate(valid_indices):
        probs = probabilities[probs_idx]
        top_idx = int(probs.argmax().item())
        action_confidence = float(probs[top_idx].item())
        action_label = labels[top_idx] if top_idx < len(labels) else f'action_{top_idx}'
        action_scores = {
            labels[label_idx] if label_idx < len(labels) else f'action_{label_idx}': float(probs[label_idx].item())
            for label_idx in range(len(probs))
        }
        human_detections[det_idx]['action_label'] = action_label
        human_detections[det_idx]['action_confidence'] = action_confidence
        human_detections[det_idx]['action_scores'] = action_scores
        human_detections[det_idx]['display_label'] = (
            f"{human_detections[det_idx]['label']} | {action_label} {action_confidence:.2f}"
        )

    return human_detections


def build_frame_notes(object_detections, human_detections, face_detections, emotions, actions):
    notes = []

    if not object_detections and not human_detections and not face_detections:
        notes.append('No objects, humans, or faces detected in the frame.')

    if not face_detections:
        notes.append('No face detected; emotion analysis skipped.')
    elif not emotions:
        if not model_is_available('emotion'):
            notes.append('Emotion model unavailable; emotion outputs omitted.')
        else:
            notes.append('Faces detected, but no emotion result was produced.')

    if human_detections and not model_is_available('action'):
        notes.append('Action model unavailable; action outputs omitted.')
    elif human_detections and not actions:
        notes.append('No action detected for the current human detections.')

    low_confidence_total = (
        sum(1 for det in object_detections if is_uncertain(det.get('confidence'), 'object'))
        + sum(1 for det in human_detections if is_uncertain(det.get('confidence'), 'human'))
        + sum(1 for det in face_detections if is_uncertain(det.get('confidence'), 'face'))
    )
    if low_confidence_total:
        notes.append(f'{low_confidence_total} detection(s) flagged as uncertain due to low confidence.')

    return notes


def build_object_artifact(det, spatial_context):
    return {
        'id': det['id'],
        'label': det['label'],
        'confidence': det['confidence'],
        'bbox': as_bbox(det, spatial_context),
        'coordinates': scale_box_coordinates(det, spatial_context),
        'source_model': det.get('source_model'),
        'display_label': det.get('display_label'),
        'overlay_lines': list(det.get('overlay_lines') or ()),
        'overlay_label': build_overlay_label(det),
        'uncertain': is_uncertain(det.get('confidence'), 'object'),
        'uncertainty_reason': uncertainty_reason(det.get('confidence'), 'object'),
    }


def build_human_artifact(det, spatial_context):
    return {
        'id': det['id'],
        'label': det.get('label', 'person'),
        'confidence': det['confidence'],
        'person_index': human_label_metadata(det)['person_index'],
        'person_label': human_label_metadata(det)['person_label'],
        'bbox': as_bbox(det, spatial_context),
        'coordinates': scale_box_coordinates(det, spatial_context),
        'source_model': det.get('source_model'),
        'keypoints': scale_keypoints(det.get('keypoints'), spatial_context),
        'visible_keypoint_count': det.get('visible_keypoint_count'),
        'keypoint_count': det.get('keypoint_count'),
        'summary': det.get('summary'),
        'action': {
            'action': det.get('action_label'),
            'label': det.get('action_label'),
            'confidence': det.get('action_confidence'),
            'scores': det.get('action_scores'),
        } if det.get('action_label') else None,
        'display_label': det.get('display_label'),
        'overlay_lines': list(det.get('overlay_lines') or ()),
        'overlay_label': build_overlay_label(det),
        'uncertain': is_uncertain(det.get('confidence'), 'human'),
        'uncertainty_reason': uncertainty_reason(det.get('confidence'), 'human'),
    }


def build_face_artifact(det, spatial_context):
    return {
        'face_id': det['id'],
        'id': det['id'],
        'label': det.get('label', 'face'),
        'confidence': det['confidence'],
        'bbox': as_bbox(det, spatial_context),
        'coordinates': scale_box_coordinates(det, spatial_context),
        'parent_human_id': det.get('parent_human_id'),
        'source_model': det.get('source_model'),
        'landmarks': scale_landmarks(det.get('landmarks'), spatial_context),
        'emotion': {
            'dominant_emotion': det.get('emotion_label'),
            'label': det.get('emotion_label'),
            'confidence': det.get('emotion_confidence'),
            'emotion_scores': det.get('emotion_scores'),
            'scores': det.get('emotion_scores'),
        } if det.get('emotion_label') else None,
        'display_label': det.get('display_label'),
        'overlay_lines': list(det.get('overlay_lines') or ()),
        'overlay_label': build_overlay_label(det),
        'uncertain': is_uncertain(det.get('confidence'), 'face'),
        'uncertainty_reason': uncertainty_reason(det.get('confidence'), 'face'),
    }


def build_model_artifacts(mode, spatial_context, object_detections, human_detections, face_detections, emotions, actions):
    emotion_scores_by_face = {
        det['id']: det.get('emotion_scores')
        for det in face_detections
        if det.get('emotion_scores')
    }
    action_scores_by_human = {
        det['id']: det.get('action_scores')
        for det in human_detections
        if det.get('action_scores')
    }
    normalized_emotions = [
        normalize_emotion_output({
            **emotion,
            'emotion_scores': emotion.get('emotion_scores') or emotion_scores_by_face.get(emotion['face_id']),
        })
        for emotion in emotions
    ]
    normalized_actions = [
        normalize_action_output({
            **action,
            'scores': action.get('scores') or action_scores_by_human.get(action['human_id']),
        })
        for action in actions
    ]

    return {
        'mode': mode,
        'mode_label': DETECTION_MODES[mode]['label'],
        'required_models': list(DETECTION_MODES[mode]['models']),
        'spatial_context': dict(spatial_context),
        'objects': [
            build_object_artifact(det, spatial_context)
            for det in object_detections
        ],
        'humans': [
            build_human_artifact(det, spatial_context)
            for det in human_detections
        ],
        'faces': [
            build_face_artifact(det, spatial_context)
            for det in face_detections
        ],
        'emotions': normalized_emotions,
        'actions': normalized_actions,
        'identifications': [],
    }


def build_output(frame_meta, object_detections, human_detections, face_detections, emotions, spatial_context):
    normalized_emotions = [normalize_emotion_output(emotion) for emotion in emotions]
    actions = [
        normalize_action_output({
            'human_id': det['id'],
            'action': det['action_label'],
            'label': det['action_label'],
            'confidence': det.get('action_confidence'),
            'scores': det.get('action_scores'),
        })
        for det in human_detections
        if det.get('action_label')
    ]

    return {
        **frame_meta,
        'objects': [
            {
                'id': det['id'],
                'label': det['label'],
                'confidence': det['confidence'],
                'bbox': as_bbox(det, spatial_context),
            }
            for det in object_detections
        ],
        'humans': [
            {
                'id': det['id'],
                'confidence': det['confidence'],
                'person_index': human_label_metadata(det)['person_index'],
                'person_label': human_label_metadata(det)['person_label'],
                'bbox': as_bbox(det, spatial_context),
                'keypoints': scale_keypoints(det.get('keypoints'), spatial_context),
                'visible_keypoint_count': det.get('visible_keypoint_count'),
                'keypoint_count': det.get('keypoint_count'),
                'summary': det.get('summary', {'face': 'No', 'emotion': 'N/A'}),
            }
            for det in human_detections
        ],
        'faces': [
            {
                'face_id': det['id'],
                'id': det['id'],
                'parent_human_id': det.get('parent_human_id'),
                'confidence': det['confidence'],
                'bbox': as_bbox(det, spatial_context),
                'landmarks': scale_landmarks(det.get('landmarks'), spatial_context),
            }
            for det in face_detections
        ],
        'emotions': normalized_emotions,
        'actions': actions,
        'identifications': [],
    }


def build_display_detections(object_detections, human_detections, face_detections, spatial_context):
    display_detections = []

    for det in object_detections:
        if str(det.get('label', '')).strip().lower() in HUMAN_CLASS_LABELS:
            continue

        scaled = scale_box_coordinates(det, spatial_context)
        display_detections.append({
            **scaled,
            'id': det['id'],
            'label': det['label'],
            'confidence': det['confidence'],
            'source_model': det.get('source_model', 'object'),
            'overlay_lines': [format_overlay_text(det['label'], det['confidence'])],
            'display_label': format_overlay_text(det['label'], det['confidence']),
        })

    for det in human_detections:
        scaled = scale_box_coordinates(det, spatial_context)
        person_meta = human_label_metadata(det)
        overlay_lines = [format_human_overlay_text(det)]
        if det.get('action_label') and det.get('action_confidence') is not None:
            overlay_lines.append(format_overlay_text(det['action_label'], det['action_confidence']))
        if det.get('keypoints'):
            visible_total = det.get('visible_keypoint_count', 0)
            keypoint_total = det.get('keypoint_count', len(det.get('keypoints') or ()))
            overlay_lines.append(f'Pose {visible_total}/{keypoint_total}')

        display_detections.append({
            **scaled,
            'id': det['id'],
            'label': 'person',
            'confidence': det['confidence'],
            'person_index': person_meta['person_index'],
            'person_label': person_meta['person_label'],
            'source_model': det.get('source_model', 'human'),
            'keypoints': scale_keypoints(det.get('keypoints'), spatial_context),
            'visible_keypoint_count': det.get('visible_keypoint_count'),
            'keypoint_count': det.get('keypoint_count'),
            'overlay_lines': overlay_lines,
            'display_label': ' | '.join(overlay_lines),
        })

    for det in face_detections:
        scaled = scale_box_coordinates(det, spatial_context)
        overlay_lines = [format_overlay_text('face', det['confidence'])]
        if det.get('emotion_label') and det.get('emotion_confidence') is not None:
            overlay_lines.append(format_overlay_text(det['emotion_label'], det['emotion_confidence']))

        display_detections.append({
            **scaled,
            'id': det['id'],
            'label': 'face',
            'confidence': det['confidence'],
            'parent_human_id': det.get('parent_human_id'),
            'source_model': det.get('source_model', 'face'),
            'overlay_lines': overlay_lines,
            'display_label': ' | '.join(overlay_lines),
        })

    return finalize_detections(display_detections)


def run_detection(model_type, image_np):
    if model_type == 'face':
        model_bundle = get_optional_model_bundle(model_type)
        if model_bundle is None:
            return []
        return finalize_detections(run_face_detection(model_bundle, image_np))
    if model_type == 'pose':
        return finalize_detections(run_pose_detection(get_model_bundle(model_type), image_np))
    if model_type in {'human', 'object'}:
        model_bundle = get_optional_model_bundle(model_type)
        if model_bundle is None:
            return []
        return finalize_detections(run_detector_detection(model_bundle, image_np))
    raise ValueError(f'Unsupported model type: {model_type}')


def run_phase1_pipeline(
    mode,
    image_np,
    display_width=None,
    display_height=None,
    optimize_for_video=False,
    include_model_artifacts=False,
):
    frame_meta = next_frame_metadata()
    spatial_context = build_spatial_context(image_np, display_width=display_width, display_height=display_height)

    if mode == 'combined':
        object_detections, human_detections = run_combined_detections(
            image_np,
            include_pose=True,
        )
    elif mode in {'face', 'human_face_emotion'}:
        object_detections = []
        human_detections = detect_objects(image_np, mode='human')
    elif mode == 'face_emotion':
        object_detections = []
        human_detections = []
    else:
        object_detections = detect_objects(image_np, mode=mode)
        human_detections = extract_humans(object_detections)

    if mode not in {'combined', 'pose'} and human_detections and model_is_available('pose'):
        supporting_pose_detections = run_pose_detection(get_model_bundle('pose'), image_np)
        for det in supporting_pose_detections:
            det['label'] = 'person'
            det['source_model'] = 'pose'
        human_detections = merge_human_detections(human_detections, supporting_pose_detections)

    assign_entity_ids(object_detections, 'obj')
    assign_entity_ids(human_detections, 'human')

    face_detections = []
    if 'face' in DETECTION_MODES[mode]['models']:
        face_detections = detect_faces(image_np)
        assign_entity_ids(face_detections, 'face')
        if 'human' in DETECTION_MODES[mode]['models']:
            human_detections, face_detections = ensure_human_hierarchy_from_faces(
                human_detections,
                face_detections,
                image_np,
            )

    human_detections = filter_unconfirmed_humans(human_detections, face_detections)

    emotions = []
    if 'emotion' in DETECTION_MODES[mode]['models'] and face_detections:
        face_detections, emotions = detect_emotions(image_np, face_detections)

    if (mode == 'combined' or 'action' in DETECTION_MODES[mode]['models']) and model_is_available('action'):
        human_detections = annotate_human_actions(image_np, human_detections)

    human_detections = build_human_summaries(human_detections, face_detections, emotions)
    phase1_output = build_output(
        frame_meta,
        object_detections,
        human_detections,
        face_detections,
        emotions,
        spatial_context,
    )
    phase1_output['notes'] = build_frame_notes(
        object_detections,
        human_detections,
        face_detections,
        emotions,
        phase1_output.get('actions', []),
    )
    phase1_output['detections'] = build_display_detections(
        object_detections,
        human_detections,
        face_detections,
        spatial_context,
    )
    if include_model_artifacts:
        phase1_output['model_artifacts'] = build_model_artifacts(
            mode,
            spatial_context,
            object_detections,
            human_detections,
            face_detections,
            emotions,
            phase1_output.get('actions', []),
        )
    return phase1_output


def run_detection_mode(mode, image_np, display_width=None, display_height=None):
    return run_phase1_pipeline(
        mode,
        image_np,
        display_width=display_width,
        display_height=display_height,
    )['detections']
