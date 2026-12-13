"""RoboDance Match - run this file to start the game.

The webcam and MediaPipe run in a background thread, the game runs at 60 FPS.
"""

from __future__ import annotations

import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import pygame

from camera import WebcamCapture
from game import RoboDanceGame
from gesture_recognition import GestureRecognizer, GestureState
from hand_tracking import HandTracker
from pose_tracking import PoseTracker


class VisionPipeline:
    """Runs MediaPipe Hands + Pose + GestureRecognizer on a background thread."""

    def __init__(self, camera: WebcamCapture) -> None:
        self.camera = camera
        self.hand_tracker = HandTracker()
        self.pose_tracker = PoseTracker()
        self.recognizer = GestureRecognizer()

        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        self._latest_state = GestureState()
        self._latest_rgb: Optional[np.ndarray] = None
        self._pending_actions: list[str] = []
        self._status_message: str = "Initializing camera..."

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._loop,
            name="VisionPipelineThread",
            daemon=True,
        )
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            ok, frame = self.camera.get_frame()
            if not ok or frame is None:
                with self._lock:
                    self._status_message = (
                        self.camera.error_message or "Waiting for webcam frame..."
                    )
                    self._latest_rgb = None
                time.sleep(0.03)
                continue

            hands = self.hand_tracker.process(frame)
            pose = self.pose_tracker.process(frame)
            state = self.recognizer.update(pose, hands)

            annotated = self.pose_tracker.draw_landmarks(frame, pose)
            annotated = self.hand_tracker.draw_landmarks(annotated, hands)
            rgb_annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

            with self._lock:
                self._latest_state = state
                self._latest_rgb = rgb_annotated
                self._status_message = ""
                if state.triggered_actions:
                    self._pending_actions.extend(state.triggered_actions)

            # Yield slightly so Pygame main thread stays responsive
            time.sleep(0.002)

    def get_latest(self) -> Tuple[GestureState, Optional[np.ndarray], str]:
        """Return latest gesture state (including queued triggers), RGB frame, and status."""
        with self._lock:
            state = self._latest_state
            if self._pending_actions:
                # Deliver discrete triggers once to the Pygame frame that reads them
                state = GestureState(
                    upper_body_visible=state.upper_body_visible,
                    lower_body_visible=state.lower_body_visible,
                    body_lean=state.body_lean,
                    lean_score=state.lean_score,
                    left_arm_raise=state.left_arm_raise,
                    right_arm_raise=state.right_arm_raise,
                    t_pose_score=state.t_pose_score,
                    left_knee_lift=state.left_knee_lift,
                    right_knee_lift=state.right_knee_lift,
                    wide_stance_score=state.wide_stance_score,
                    open_palm=state.open_palm,
                    double_palm=state.double_palm,
                    pinch=state.pinch,
                    hands_count=state.hands_count,
                    triggered_actions=list(self._pending_actions),
                    primary_label=state.primary_label,
                    move_scores=dict(state.move_scores),
                    cooldowns=dict(state.cooldowns),
                )
                self._pending_actions.clear()
            rgb_copy = None if self._latest_rgb is None else self._latest_rgb.copy()
            status = self._status_message
        return state, rgb_copy, status

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        self.hand_tracker.close()
        self.pose_tracker.close()


def rgb_array_to_surface(rgb_frame: np.ndarray) -> pygame.Surface:
    """Convert an RGB uint8 NumPy array into a Pygame Surface."""
    h, w = rgb_frame.shape[:2]
    return pygame.image.frombuffer(rgb_frame.tobytes(), (w, h), "RGB")


def main() -> int:
    print("[RoboDance Match] Starting webcam, MediaPipe, and Pygame...")
    cam = WebcamCapture()
    cam_started = cam.start()

    vision_pipeline: Optional[VisionPipeline] = None
    if cam_started:
        vision_pipeline = VisionPipeline(cam)
        vision_pipeline.start()
        print("[RoboDance Match] Vision pipeline active. Show OPEN PALM to start!")
    else:
        print(f"[WARNING] {cam.error_message}")

    game = RoboDanceGame(webcam_mode=True)

    try:
        while game.handle_events():
            dt = game.tick()

            if vision_pipeline is not None:
                gesture_state, rgb_frame, cam_status = vision_pipeline.get_latest()
                webcam_surface = (
                    rgb_array_to_surface(rgb_frame) if rgb_frame is not None else None
                )
            else:
                gesture_state = GestureState()
                webcam_surface = None
                cam_status = cam.error_message or "Webcam unavailable."

            game.update(dt, gesture=gesture_state)
            game.render(
                gesture=gesture_state,
                webcam_surface=webcam_surface,
                camera_status=cam_status,
            )
    finally:
        print("[RoboDance Match] Shutting down cleanly...")
        if vision_pipeline is not None:
            vision_pipeline.stop()
        cam.stop()
        game.close()
        print("[RoboDance Match] Closed cleanly.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
