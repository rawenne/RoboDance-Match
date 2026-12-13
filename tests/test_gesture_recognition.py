"""Test: go through all the moves, next move when the score is >= 85%."""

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
from gesture_recognition import (  # noqa: E402
    DANCE_MOVES,
    LEG_MOVES,
    GestureRecognizer,
    GestureState,
)
from hand_tracking import HandTracker  # noqa: E402
from pose_tracking import PoseTracker  # noqa: E402
from settings import (  # noqa: E402
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    POSE_MATCH_HOLD_FRAMES,
    POSE_MATCH_PASS_PERCENT,
)

WINDOW_NAME = "Moves Test"

MOVE_HINTS = {
    "ARMS_UP": "Raise BOTH hands/arms above your shoulders!",
    "T_POSE": "Stretch BOTH elbows/arms out horizontally!",
    "LEFT_HAND_UP": "Raise ONLY your LEFT hand up!",
    "RIGHT_HAND_UP": "Raise ONLY your RIGHT hand up!",
    "LEAN_LEFT": "Lean your upper body to the LEFT!",
    "LEAN_RIGHT": "Lean your upper body to the RIGHT!",
    "DOUBLE_PALM": "Show BOTH open palms to the camera!",
    "PINCH_SNAP": "Pinch thumb + index finger!",
    "LEFT_KNEE_UP": "Stand back & lift your LEFT knee up!",
    "RIGHT_KNEE_UP": "Stand back & lift your RIGHT knee up!",
    "WIDE_STANCE": "Stand back & spread your legs WIDE!",
}


def draw_hud(
    frame: np.ndarray,
    state: GestureState,
    target_move: str,
    move_idx: int,
    hold_progress: float,
    passed_banner: str,
    passed_age: float,
    fps: float,
) -> None:
    """Overlay target move, live 0-100% bar, leg visibility warning, and feedback."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 155), (18, 16, 36), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    match_pct = state.move_scores.get(target_move, 0.0)
    bar_color = (
        (0, 255, 130)
        if match_pct >= POSE_MATCH_PASS_PERCENT
        else ((0, 215, 255) if match_pct >= 50.0 else (70, 110, 230))
    )

    cv2.putText(
        frame,
        f"[{move_idx + 1}/{len(DANCE_MOVES)}] {target_move} : {match_pct:.0f}% (Need {POSE_MATCH_PASS_PERCENT:.0f}%+)",
        (14, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        bar_color,
        2,
    )
    cv2.putText(
        frame,
        f"FPS: {fps:.1f} | N: skip | Q/ESC: quit",
        (w - 260, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (210, 210, 220),
        1,
    )

    hint = MOVE_HINTS.get(target_move, "")
    if target_move in LEG_MOVES and not state.lower_body_visible:
        hint = "Legs not in frame! Step back so hips & knees are visible."
        hint_col = (0, 175, 255)
    else:
        hint_col = (235, 235, 245)

    cv2.putText(frame, hint, (14, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.52, hint_col, 1)

    # 0-100% Match Progress Bar + 85% pass marker
    bar_x, bar_y, bar_w, bar_h = 14, 68, w - 28, 18
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (55, 55, 75), -1)
    fill_w = int((match_pct / 100.0) * bar_w)
    if fill_w > 0:
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_color, -1)
    pass_x = bar_x + int((POSE_MATCH_PASS_PERCENT / 100.0) * bar_w)
    cv2.line(frame, (pass_x, bar_y - 2), (pass_x, bar_y + bar_h + 2), (255, 255, 255), 2)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (220, 220, 235), 1)

    detect_col = (0, 255, 140) if state.primary_label != "NEUTRAL" else (180, 180, 195)
    cv2.putText(
        frame,
        f"DETECTED: {state.primary_label} | Hold: {int(hold_progress * 100)}% | Legs Visible: {'YES' if state.lower_body_visible else 'NO'}",
        (14, 114),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        detect_col,
        2 if state.primary_label != "NEUTRAL" else 1,
    )
    cv2.putText(
        frame,
        f"L-Knee: {state.left_knee_lift:.2f} | R-Knee: {state.right_knee_lift:.2f} | Wide: {state.wide_stance_score:.2f} | Lean: {state.lean_score:+.2f}",
        (14, 138),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (200, 210, 230),
        1,
    )

    if passed_banner and passed_age < 1.2:
        cv2.putText(
            frame,
            passed_banner,
            (14, h - 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.82,
            (0, 255, 140),
            2,
        )


def main() -> int:
    print("Starting auto-advance pose + leg test...")
    cam = WebcamCapture()
    if not cam.start():
        print(f"[ERROR] {cam.error_message}")
        return 1

    hand_tracker = HandTracker()
    pose_tracker = PoseTracker()
    recognizer = GestureRecognizer()

    move_idx = 0
    hold_frames = 0
    passed_banner = ""
    passed_time = 0.0

    print("Hold each pose >= 85% to auto-advance! (N to skip, Q/ESC quit)")
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cam.get_frame()
            if ok and frame is not None:
                hands = hand_tracker.process(frame)
                pose = pose_tracker.process(frame)
                state = recognizer.update(pose, hands)

                target_move = DANCE_MOVES[move_idx]
                score = state.move_scores.get(target_move, 0.0)

                if score >= POSE_MATCH_PASS_PERCENT:
                    hold_frames += 1
                    if hold_frames >= POSE_MATCH_HOLD_FRAMES:
                        passed_banner = f"GREAT! {target_move} ({score:.0f}%)"
                        passed_time = time.perf_counter()
                        print(f"[AUTO-NEXT] {passed_banner}")
                        move_idx = (move_idx + 1) % len(DANCE_MOVES)
                        hold_frames = 0
                else:
                    hold_frames = max(0, hold_frames - 1)

                display = pose_tracker.draw_landmarks(frame, pose)
                display = hand_tracker.draw_landmarks(display, hands)
                draw_hud(
                    display,
                    state,
                    DANCE_MOVES[move_idx],
                    move_idx,
                    hold_frames / POSE_MATCH_HOLD_FRAMES,
                    passed_banner,
                    time.perf_counter() - passed_time,
                    cam.fps,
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
            if key in (ord("n"), ord("N")):
                move_idx = (move_idx + 1) % len(DANCE_MOVES)
                hold_frames = 0
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

            time.sleep(0.001)
    finally:
        print("Shutting down cleanly...")
        hand_tracker.close()
        pose_tracker.close()
        cam.stop()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
