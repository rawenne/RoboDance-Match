"""Hand tracking with MediaPipe (21 points per hand, up to 2 hands)."""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from settings import (
    HAND_MODEL_PATH,
    HAND_MODEL_URL,
    MAX_NUM_HANDS,
    MIN_HAND_DETECTION_CONFIDENCE,
    MIN_HAND_PRESENCE_CONFIDENCE,
    MIN_HAND_TRACKING_CONFIDENCE,
    MIRROR_CAMERA,
)


@dataclass
class TrackedHand:
    """Structured data for a single detected hand."""

    label: str  # "Left" or "Right" (from the player's perspective)
    score: float
    landmarks: List[Any]  # 21 NormalizedLandmark items (x, y in [0, 1])

    @property
    def wrist(self) -> Tuple[float, float]:
        lm = self.landmarks[0]
        return (lm.x, lm.y)

    @property
    def thumb_tip(self) -> Tuple[float, float]:
        lm = self.landmarks[4]
        return (lm.x, lm.y)

    @property
    def index_tip(self) -> Tuple[float, float]:
        lm = self.landmarks[8]
        return (lm.x, lm.y)


def ensure_hand_model(model_path: Path = HAND_MODEL_PATH) -> Path:
    """Ensure the MediaPipe hand_landmarker.task model file exists locally."""
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[HandTracker] Downloading model to {model_path} ...")
    urllib.request.urlretrieve(HAND_MODEL_URL, model_path)
    return model_path


class HandTracker:
    """Real-time hand detector and 21-landmark tracker using MediaPipe Tasks."""

    def __init__(
        self,
        model_path: Path = HAND_MODEL_PATH,
        num_hands: int = MAX_NUM_HANDS,
        min_detection_confidence: float = MIN_HAND_DETECTION_CONFIDENCE,
        min_presence_confidence: float = MIN_HAND_PRESENCE_CONFIDENCE,
        min_tracking_confidence: float = MIN_HAND_TRACKING_CONFIDENCE,
        mirrored: bool = MIRROR_CAMERA,
    ) -> None:
        self.mirrored = mirrored
        resolved_model = ensure_hand_model(model_path)

        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(resolved_model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._start_time = time.perf_counter()
        self._last_timestamp_ms = 0
        self.latest_hands: List[TrackedHand] = []

    def _next_timestamp_ms(self) -> int:
        """MediaPipe VIDEO mode requires strictly increasing integer timestamps."""
        now_ms = int((time.perf_counter() - self._start_time) * 1000)
        ts = max(now_ms, self._last_timestamp_ms + 1)
        self._last_timestamp_ms = ts
        return ts

    def _normalize_handedness(self, raw_label: str) -> str:
        """Correct Left/Right labels when the input camera frame is mirrored."""
        if not self.mirrored:
            return raw_label
        if raw_label == "Left":
            return "Right"
        if raw_label == "Right":
            return "Left"
        return raw_label

    def process(self, bgr_frame: Optional[np.ndarray]) -> List[TrackedHand]:
        """Detect hands and extract 21 landmarks from a BGR OpenCV frame."""
        if bgr_frame is None or bgr_frame.size == 0:
            self.latest_hands = []
            return []

        try:
            rgb_frame = np.ascontiguousarray(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = self._landmarker.detect_for_video(
                mp_image, self._next_timestamp_ms()
            )
        except Exception:
            # Handle temporary detection glitches without crashing the game loop
            self.latest_hands = []
            return []

        tracked: List[TrackedHand] = []
        for idx, landmarks in enumerate(result.hand_landmarks):
            raw_label = "Unknown"
            score = 0.0
            if idx < len(result.handedness) and result.handedness[idx]:
                cat = result.handedness[idx][0]
                raw_label = cat.category_name or "Unknown"
                score = float(cat.score)

            tracked.append(
                TrackedHand(
                    label=self._normalize_handedness(raw_label),
                    score=score,
                    landmarks=landmarks,
                )
            )

        self.latest_hands = tracked
        return tracked

    def draw_landmarks(
        self,
        bgr_frame: np.ndarray,
        hands: Optional[List[TrackedHand]] = None,
    ) -> np.ndarray:
        """Draw the 21 hand landmarks, connections, and handedness labels."""
        annotated = bgr_frame.copy()
        target_hands = self.latest_hands if hands is None else hands
        h, w = annotated.shape[:2]

        for hand in target_hands:
            vision.drawing_utils.draw_landmarks(
                annotated,
                hand.landmarks,
                vision.HandLandmarksConnections.HAND_CONNECTIONS,
                vision.drawing_styles.get_default_hand_landmarks_style(),
                vision.drawing_styles.get_default_hand_connections_style(),
            )

            # Label the player's Left/Right hand near the wrist (landmark 0)
            wrist_x = int(hand.landmarks[0].x * w)
            wrist_y = int(hand.landmarks[0].y * h)
            label_pos = (max(10, wrist_x - 45), min(h - 15, wrist_y + 28))
            cv2.putText(
                annotated,
                f"{hand.label} ({hand.score:.2f})",
                label_pos,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

        return annotated

    def close(self) -> None:
        """Release MediaPipe HandLandmarker resources cleanly."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
