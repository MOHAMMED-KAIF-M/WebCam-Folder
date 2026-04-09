# Django Project Application Summary

This document summarizes the core applications within this Computer Vision Django project. The project follows a modular structure where each application handles a specific domain of the overall workflow: computer vision operations, web interface/routing, and job tracking/media serving.

## 1. `apps.vision` (Core Computer Vision Engine)
**Purpose:** 
This application acts as the primary computation and AI logic layer. It is responsible for all machine learning models, inference handling, and computer vision pipelines (like object detection, emotion recognition, pose estimation, and face tracking).

**Key Characteristics:**
- **No Views or Database Models:** It focuses entirely on backend data processing and AI operations.
- **Services Architecture (`apps/vision/services/`):** Contains specialized modules for different AI modes, including:
  - `face.py`, `emotion.py`, `pose.py`, `object.py`, `human.py`, `action.py` (Specific inference implementations)
  - `detectors.py` and `pipelines.py` (Core structures for running sequences of steps on video/images)
  - `webcam_runtime.py` and `model_registry.py` (For orchestrating and loading models dynamically)

## 2. `apps.web` (Web Interface & Routing)
**Purpose:** 
This application represents the user-facing web layer. It handles routing, view rendering, file uploads, and forms. It serves as the bridge between the user inputs (from the browser) and the underlying computer vision workflows (`apps.vision`).

**Key Characteristics:**
- **Views and Routes (`views.py`, `urls.py`):** Exposes core endpoints, including:
  - `/` (Home/Index view)
  - `/detect` (Endpoint for uploading images/livestream data and starting jobs)
  - `/image-detection` (View to inspect results for a specific processed image/video)
- **Runtime Handling:** Calls `reference_runtime` and `home_context` to build templates for user interaction safely and interact with `apps.vision` efficiently.
- **Template Contexts:** Manages context data such as JSON payload results, base64 rendered images, and annotated assets to build dynamic web configurations.

## 3. `apps.jobs` (Job Tracking & Asset Management)
**Purpose:** 
This application is designed specifically for managing tracking, persistence, and state logic for vision processing tasks. It ensures that both quick image detection and long-running video tasks are tracked appropriately.

**Key Characteristics:**
- **Database Models (`models.py`):** Contains the `DetectionRecord` model, which records essential metadata about every AI run. Fields track `job_status`, `media_type` (image, video, live), `detection_count`, JSON payload urls, and video frames processed.
- **Status and File Serving (`views.py`):** Provides vital API endpoints tailored to state management:
  - Provides `/video_job_status/<id>` to allow the frontend to poll for asynchronous video job completions.
  - Serves generated artifacts, overlays, and manipulated media (`generated_media`, `source_video`) via backend logic so AI output is directly accessible for download/viewing.
