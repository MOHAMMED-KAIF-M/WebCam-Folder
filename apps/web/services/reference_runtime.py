from __future__ import annotations

import importlib
import threading

_runtime_module = None
_runtime_lock = threading.Lock()
_preload_started = False

def get_reference_runtime():
    global _runtime_module
    if _runtime_module is not None:
        return _runtime_module

    with _runtime_lock:
        if _runtime_module is None:
            _runtime_module = importlib.import_module("apps.vision.services.webcam_runtime")
    return _runtime_module


def peek_reference_runtime():
    return _runtime_module


def _preload_reference_runtime():
    global _preload_started
    try:
        get_reference_runtime()
    finally:
        _preload_started = False


def preload_reference_runtime_async():
    global _preload_started
    if _runtime_module is not None or _preload_started:
        return

    with _runtime_lock:
        if _runtime_module is not None or _preload_started:
            return
        _preload_started = True

    thread = threading.Thread(
        target=_preload_reference_runtime,
        name="reference-runtime-preload",
        daemon=True,
    )
    thread.start()
