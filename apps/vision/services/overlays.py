from __future__ import annotations

import cv2
import numpy as np

from .artifacts import Detection


def draw_detections(
    image_bgr: np.ndarray,
    detections: list[Detection],
    banner_lines: list[str] | None = None,
) -> np.ndarray:
    canvas = image_bgr.copy()

    for detection in detections:
        x1, y1, x2, y2 = detection.bbox
        color = (18, 220, 184)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        caption = f"{detection.label} {detection.confidence:.2f}"
        cv2.putText(
            canvas,
            caption,
            (x1, max(24, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    if banner_lines:
        overlay = canvas.copy()
        banner_height = 30 + (len(banner_lines) * 24)
        cv2.rectangle(overlay, (0, 0), (canvas.shape[1], banner_height), (5, 15, 29), -1)
        canvas = cv2.addWeighted(overlay, 0.82, canvas, 0.18, 0)
        for index, line in enumerate(banner_lines):
            cv2.putText(
                canvas,
                line,
                (18, 34 + (index * 24)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (233, 244, 255),
                2,
                cv2.LINE_AA,
            )

    return canvas
