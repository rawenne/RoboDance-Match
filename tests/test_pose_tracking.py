"""Test: detect the body skeleton and the left/right lean."""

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
from pose_tracking import PoseTracker  # noqa: E402
from settings import BODY_LEAN_THRESHOLD, CAMERA_HEIGHT, CAMERA_WIDTH  # noqa: E402

WINDOW_NAME = "Pose Test"


def classify_lean(lean_score: float, threshold: float = BODY_LEAN_THRESHOLD) -> str:
    if lean_score <= -threshold:
        return "BODY LEAN LEFT"
    if lean_score >= threshold:
        return "BODY LEAN RIGHT"
    return "NEUTRAL"


def main() -> int:
    print("Initializing webcam and MediaPipe PoseLandmarker...")
    cam = WebcamCapture()
    if not cam.start():
        print(f"[ERROR] {cam.error_message}")
        return 1

    tracker = PoseTracker()
    smoothed_lean = 0.0

    print("Ready! Sit or stand so your shoulders & head are visible.")
    print("Lean LEFT and RIGHT to test body inclination. Q/ESC to quit.")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cam.get_frame()
            if ok and frame is not None:
                pose = tracker.process(frame)
                display = tracker.draw_landmarks(frame, pose)

                if pose is not None and pose.is_upper_body_visible():
                    raw_lean, angle_deg, _ = pose.lean_metrics()
                    smoothed_lean = 0.7 * smoothed_lean + 0.3 * raw_lean
                    state = classify_lean(smoothed_lean)
                    color = (
                        (0, 220, 255)
                        if state != "NEUTRAL"
                        else (0, 255, 120)
                    )
                    status_line = (
                        f"{state} | Lean: {smoothed_lean:+.2f} | "
                        f"Tilt: {angle_deg:+.1f} deg"
                    )
                else:
                    smoothed_lean *= 0.8
                    color = (0, 165, 255)
                    status_line = "Upper body not visible (step back slightly)"

                cv2.putText(
                    display,
                    status_line,
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2,
                )
                cv2.putText(
                    display,
                    f"Threshold: +/-{BODY_LEAN_THRESHOLD:.2f} | Cam FPS: {cam.fps:.1f} | Q/ESC quit",
                    (12, 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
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
        print("Closing PoseTracker and webcam...")
        tracker.close()
        cam.stop()
        cv2.destroyAllWindows()
        print("Closed cleanly.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
