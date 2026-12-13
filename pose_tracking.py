"""Body tracking with MediaPipe (33 points). Left/right are fixed for the mirrored camera."""

from __future__ import annotations

import math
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
    MIN_POSE_DETECTION_CONFIDENCE,
    MIN_POSE_LANDMARK_VISIBILITY,
    MIN_POSE_PRESENCE_CONFIDENCE,
    MIN_POSE_TRACKING_CONFIDENCE,
    MIRROR_CAMERA,
    POSE_MODEL_PATH,
    POSE_MODEL_URL,
)


@dataclass
class TrackedPose:
    """Structured body pose landmarks from the player's perspective."""

    landmarks: List[Any]  # 33 NormalizedLandmark items
    mirrored: bool = MIRROR_CAMERA

    @property
    def nose(self) -> Any:
        return self.landmarks[0]

    @property
    def left_shoulder(self) -> Any:
        # In a mirrored image, MediaPipe's right shoulder (12) is the player's left
        return self.landmarks[12 if self.mirrored else 11]

    @property
    def right_shoulder(self) -> Any:
        return self.landmarks[11 if self.mirrored else 12]

    @property
    def left_elbow(self) -> Any:
        return self.landmarks[14 if self.mirrored else 13]

    @property
    def right_elbow(self) -> Any:
        return self.landmarks[13 if self.mirrored else 14]

    @property
    def left_wrist(self) -> Any:
        return self.landmarks[16 if self.mirrored else 15]

    @property
    def right_wrist(self) -> Any:
        return self.landmarks[15 if self.mirrored else 16]

    @property
    def left_hip(self) -> Any:
        return self.landmarks[24 if self.mirrored else 23]

    @property
    def right_hip(self) -> Any:
        return self.landmarks[23 if self.mirrored else 24]

    @property
    def left_knee(self) -> Any:
        return self.landmarks[26 if self.mirrored else 25]

    @property
    def right_knee(self) -> Any:
        return self.landmarks[25 if self.mirrored else 26]

    @property
    def left_ankle(self) -> Any:
        return self.landmarks[28 if self.mirrored else 27]

    @property
    def right_ankle(self) -> Any:
        return self.landmarks[27 if self.mirrored else 28]

    def is_upper_body_visible(
        self, min_visibility: float = MIN_POSE_LANDMARK_VISIBILITY
    ) -> bool:
        """Return True if nose and both shoulders are reliably visible."""
        if len(self.landmarks) < 17:
            return False
        for lm in (self.nose, self.left_shoulder, self.right_shoulder):
            vis = getattr(lm, "visibility", 1.0)
            if vis is not None and vis < min_visibility:
                return False
        return True

    def is_lower_body_visible(
        self, min_visibility: float = MIN_POSE_LANDMARK_VISIBILITY
    ) -> bool:
        """Return True if hips and knees are reliably visible inside the frame."""
        if len(self.landmarks) < 29:
            return False
        for lm in (self.left_hip, self.right_hip, self.left_knee, self.right_knee):
            vis = getattr(lm, "visibility", 1.0)
            if vis is not None and vis < min_visibility:
                return False
            if not (0.0 <= lm.x <= 1.0 and 0.0 <= lm.y <= 1.0):
                return False
        return True

    def shoulder_midpoint(self) -> Tuple[float, float]:
        """Normalized (x, y) midpoint between left and right shoulders."""
        ls = self.left_shoulder
        rs = self.right_shoulder
        return ((ls.x + rs.x) * 0.5, (ls.y + rs.y) * 0.5)

    def shoulder_width(self) -> float:
        """Normalized Euclidean distance between the shoulders."""
        ls = self.left_shoulder
        rs = self.right_shoulder
        return math.hypot(rs.x - ls.x, rs.y - ls.y)

    def lean_metrics(self) -> Tuple[float, float, float]:
        """Compute normalized body lean metrics.

        Returns:
            (lean_score, shoulder_tilt_deg, head_offset)
            Negative lean_score = leaning LEFT, positive = leaning RIGHT.
        """
        width = self.shoulder_width()
        if width < 1e-4:
            return (0.0, 0.0, 0.0)

        ls = self.left_shoulder
        rs = self.right_shoulder
        mid_x, _ = self.shoulder_midpoint()

        # When leaning right, right shoulder drops (rs.y > ls.y) -> positive
        vertical_tilt = (rs.y - ls.y) / width
        # When leaning right, nose shifts right of shoulder center -> positive
        head_offset = (self.nose.x - mid_x) / width

        shoulder_angle_deg = math.degrees(math.atan2(rs.y - ls.y, rs.x - ls.x))
        lean_score = 0.55 * vertical_tilt + 0.45 * head_offset
        return (lean_score, shoulder_angle_deg, head_offset)


def ensure_pose_model(model_path: Path = POSE_MODEL_PATH) -> Path:
    """Ensure the MediaPipe pose_landmarker_lite.task model file exists locally."""
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[PoseTracker] Downloading model to {model_path} ...")
    urllib.request.urlretrieve(POSE_MODEL_URL, model_path)
    return model_path


class PoseTracker:
    """Real-time 33-landmark body pose detector using MediaPipe Tasks."""

    def __init__(
        self,
        model_path: Path = POSE_MODEL_PATH,
        min_detection_confidence: float = MIN_POSE_DETECTION_CONFIDENCE,
        min_presence_confidence: float = MIN_POSE_PRESENCE_CONFIDENCE,
        min_tracking_confidence: float = MIN_POSE_TRACKING_CONFIDENCE,
        mirrored: bool = MIRROR_CAMERA,
    ) -> None:
        self.mirrored = mirrored
        resolved_model = ensure_pose_model(model_path)

        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(resolved_model)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_segmentation_masks=False,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._start_time = time.perf_counter()
        self._last_timestamp_ms = 0
        self.latest_pose: Optional[TrackedPose] = None

    def _next_timestamp_ms(self) -> int:
        now_ms = int((time.perf_counter() - self._start_time) * 1000)
        ts = max(now_ms, self._last_timestamp_ms + 1)
        self._last_timestamp_ms = ts
        return ts

    def process(self, bgr_frame: Optional[np.ndarray]) -> Optional[TrackedPose]:
        """Detect body pose landmarks from a BGR OpenCV frame."""
        if bgr_frame is None or bgr_frame.size == 0:
            self.latest_pose = None
            return None

        try:
            rgb_frame = np.ascontiguousarray(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = self._landmarker.detect_for_video(
                mp_image, self._next_timestamp_ms()
            )
        except Exception:
            self.latest_pose = None
            return None

        if not result.pose_landmarks:
            self.latest_pose = None
            return None

        self.latest_pose = TrackedPose(
            landmarks=result.pose_landmarks[0],
            mirrored=self.mirrored,
        )
        return self.latest_pose

    def draw_landmarks(
        self,
        bgr_frame: np.ndarray,
        pose: Optional[TrackedPose] = None,
    ) -> np.ndarray:
        """Draw the 33 body landmarks, skeleton, and shoulder-axis indicator."""
        annotated = bgr_frame.copy()
        target_pose = self.latest_pose if pose is None else pose
        if target_pose is None:
            return annotated

        vision.drawing_utils.draw_landmarks(
            annotated,
            target_pose.landmarks,
            vision.PoseLandmarksConnections.POSE_LANDMARKS,
            vision.drawing_styles.get_default_pose_landmarks_style(),
        )

        # Draw explicit shoulder line and nose-to-shoulder-center lean guide
        if target_pose.is_upper_body_visible():
            h, w = annotated.shape[:2]
            ls = target_pose.left_shoulder
            rs = target_pose.right_shoulder
            nose = target_pose.nose
            mid_x, mid_y = target_pose.shoulder_midpoint()

            ls_pt = (int(ls.x * w), int(ls.y * h))
            rs_pt = (int(rs.x * w), int(rs.y * h))
            mid_pt = (int(mid_x * w), int(mid_y * h))
            nose_pt = (int(nose.x * w), int(nose.y * h))

            cv2.line(annotated, ls_pt, rs_pt, (0, 255, 255), 3)
            cv2.line(annotated, mid_pt, nose_pt, (255, 200, 0), 2)
            cv2.circle(annotated, mid_pt, 6, (0, 255, 255), -1)

        return annotated

    def close(self) -> None:
        """Release MediaPipe PoseLandmarker resources cleanly."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "PoseTracker":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
