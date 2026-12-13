"""Test: detect the hands and draw the 21 points."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from camera import WebcamCapture  # noqa: E402
from hand_tracking import HandTracker  # noqa: E402
from settings import CAMERA_HEIGHT, CAMERA_WIDTH  # noqa: E402

WINDOW_NAME = "Hands Test"


def main() -> int:
    print("Initializing webcam and MediaPipe HandLandmarker...")
    cam = WebcamCapture()
    if not cam.start():
        print(f"[ERROR] {cam.error_message}")
        return 1

    tracker = HandTracker()
    print("Ready! Show one or both hands to the camera.")
    print("Press 'Q' or 'ESC' (or close the window) to exit.")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cam.get_frame()
            if ok and frame is not None:
                hands = tracker.process(frame)
                display = tracker.draw_landmarks(frame, hands)

                summary = ", ".join(h.label for h in hands) if hands else "None"
                cv2.putText(
                    display,
                    f"Hands: {len(hands)} ({summary}) | Cam FPS: {cam.fps:.1f}",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 120),
                    2,
                )
                cv2.putText(
                    display,
                    "21 landmarks per hand | Press Q or ESC to quit",
                    (12, 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                )
            else:
                display = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
                cv2.putText(
                    display,
                    cam.error_message or "Waiting for camera frame...",
                    (24, CAMERA_HEIGHT // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 180, 255),
                    2,
                )

            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(16) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

            time.sleep(0.001)
    finally:
        print("Closing HandTracker and webcam...")
        tracker.close()
        cam.stop()
        cv2.destroyAllWindows()
        print("Closed cleanly.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
