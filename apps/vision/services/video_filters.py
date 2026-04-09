from __future__ import annotations

import cv2
import numpy as np


def apply_video_filter(frame_bgr: np.ndarray, filter_style: str) -> np.ndarray:
    if filter_style == "grayscale":
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    if filter_style == "edges":
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 80, 180)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    return frame_bgr
