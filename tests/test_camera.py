"""Test: open the webcam and show the image."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Allow running this file directly (python tests/test_camera.py) or via -m
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from camera import WebcamCapture  # noqa: E402
from settings import CAMERA_HEIGHT, CAMERA_WIDTH  # noqa: E402

WINDOW_NAME = "Webcam Test"


def main() -> int:
    print("Opening webcam...")
    cam = WebcamCapture()

    if not cam.start():
        print(f"[ERROR] {cam.error_message}")
        return 1

    print("Webcam opened successfully.")
    print("Press 'Q' or 'ESC' (or close the window) to exit cleanly.")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cam.get_frame()

            if ok and frame is not None:
                # Verify BGR -> RGB conversion works cleanly (MediaPipe needs RGB)
                _rgb_preview = WebcamCapture.bgr_to_rgb(frame)
                h, w = frame.shape[:2]

                cv2.putText(
                    frame,
                    f"Webcam OK | {w}x{h} | FPS: {cam.fps:.1f}",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 120),
                    2,
                )
                cv2.putText(
                    frame,
                    "Press Q or ESC to quit",
                    (12, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1,
                )
                display = frame
            else:
                # Fallback frame so the window stays responsive if camera stalls
                display = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
                msg = cam.error_message or "Waiting for camera frame..."
                cv2.putText(
                    display,
                    msg,
                    (24, CAMERA_HEIGHT // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 180, 255),
                    2,
                )

            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(16) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # 27 = ESC
                break

            # Allow closing cleanly via the window [X] button
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

            time.sleep(0.001)
    finally:
        print("Releasing webcam and closing windows...")
        cam.stop()
        cv2.destroyAllWindows()
        print("Webcam closed cleanly.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
