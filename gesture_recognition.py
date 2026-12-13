"""Recognizes the dance moves from the pose and hand landmarks.

Each move gets a 0-100% score using simple geometric rules.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from hand_tracking import TrackedHand
from pose_tracking import TrackedPose
from settings import (
    ARM_RAISED_RATIO,
    BODY_LEAN_THRESHOLD,
    CONFIRM_FRAMES_DOUBLE_PALM,
    CONFIRM_FRAMES_OPEN_PALM,
    CONFIRM_FRAMES_PINCH,
    COOLDOWN_OPEN_PALM_SEC,
    COOLDOWN_PINCH_SEC,
    KNEE_DOWN_MIN_DY_RATIO,
    KNEE_UP_MAX_DY_RATIO,
    LEAN_SMOOTHING_ALPHA,
    OPEN_PALM_FINGER_RATIO,
    OPEN_PALM_THUMB_RATIO,
    PINCH_DISTANCE_RATIO,
    POSE_SMOOTHING_ALPHA,
    SPIN_BACK_CONFIRM,
    SPIN_FACE_HIDDEN_VISIBILITY,
    SPIN_FACE_SEEN_VISIBILITY,
    SPIN_MIN_SHOULDER_VISIBILITY,
    SPIN_RETURN_WINDOW_SEC,
    SPIN_SMOOTHING_ALPHA,
    TPOSE_ELBOW_EXT_RATIO,
    TPOSE_MAX_VERT_RATIO,
    WIDE_STANCE_RATIO,
)

# All supported RoboDance Match target moves (upper body, hands, and legs)
DANCE_MOVES = (
    "ARMS_UP",
    "T_POSE",
    "LEFT_HAND_UP",
    "RIGHT_HAND_UP",
    "LEAN_LEFT",
    "LEAN_RIGHT",
    "DOUBLE_PALM",
    "PINCH_SNAP",
    "LEFT_KNEE_UP",
    "RIGHT_KNEE_UP",
    "WIDE_STANCE",
    "TURN_AROUND",
)

LEG_MOVES = frozenset({"LEFT_KNEE_UP", "RIGHT_KNEE_UP", "WIDE_STANCE"})


def _dist2d(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _lm_xy(lm) -> Tuple[float, float]:
    return (lm.x, lm.y)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


@dataclass
class GestureState:
    """Snapshot of body pose features, hand gestures, and dance match scores."""

    upper_body_visible: bool = False
    lower_body_visible: bool = False
    body_lean: str = "NEUTRAL"  # "LEFT", "RIGHT", or "NEUTRAL"
    lean_score: float = 0.0

    # Normalized arm & leg metrics (smoothed)
    left_arm_raise: float = 0.0
    right_arm_raise: float = 0.0
    t_pose_score: float = 0.0
    left_knee_lift: float = 0.0
    right_knee_lift: float = 0.0
    wide_stance_score: float = 0.0

    # Turn-around (spin) tracking
    back_score: float = 0.0  # 0 = facing the camera, 1 = back to the camera
    back_turned: bool = False

    # Hand gestures (confirmed)
    open_palm: bool = False
    double_palm: bool = False
    pinch: bool = False
    hands_count: int = 0

    # Discrete events fired on this frame (after confirmation + cooldown)
    triggered_actions: List[str] = field(default_factory=list)
    primary_label: str = "NEUTRAL"
    move_scores: Dict[str, float] = field(default_factory=dict)
    cooldowns: Dict[str, float] = field(default_factory=dict)


class GestureRecognizer:
    """Rule-based dance pose & hand gesture classifier with smoothing and cooldowns."""

    def __init__(self) -> None:
        self._smoothed_lean: float = 0.0
        self._smoothed_left_raise: float = 0.0
        self._smoothed_right_raise: float = 0.0
        self._smoothed_tpose: float = 0.0
        self._smoothed_left_knee: float = 0.0
        self._smoothed_right_knee: float = 0.0
        self._smoothed_wide_stance: float = 0.0
        self._smoothed_back: float = 0.0
        self._last_back_time: float = -999.0

        self._confirm_counts: Dict[str, int] = {
            "OPEN_PALM": 0,
            "DOUBLE_PALM": 0,
            "PINCH": 0,
        }
        self._last_trigger_times: Dict[str, float] = {
            "OPEN_PALM": -999.0,
            "PINCH": -999.0,
        }
        self._cooldown_durations: Dict[str, float] = {
            "OPEN_PALM": COOLDOWN_OPEN_PALM_SEC,
            "PINCH": COOLDOWN_PINCH_SEC,
        }

    def reset(self) -> None:
        """Reset smoothing buffers and confirmation counters."""
        self._smoothed_lean = 0.0
        self._smoothed_left_raise = 0.0
        self._smoothed_right_raise = 0.0
        self._smoothed_tpose = 0.0
        self._smoothed_left_knee = 0.0
        self._smoothed_right_knee = 0.0
        self._smoothed_wide_stance = 0.0
        self._smoothed_back = 0.0
        self._last_back_time = -999.0
        for key in self._confirm_counts:
            self._confirm_counts[key] = 0

    @staticmethod
    def _find_hand(hands: List[TrackedHand], label: str) -> Optional[TrackedHand]:
        for hand in hands:
            if hand.label == label:
                return hand
        return None

    @staticmethod
    def _palm_scale(hand: TrackedHand) -> float:
        return _dist2d(_lm_xy(hand.landmarks[0]), _lm_xy(hand.landmarks[9]))

    def _is_pinch(self, hand: TrackedHand) -> bool:
        """Detect thumb tip (4) + index tip (8) pinch normalized by palm size."""
        scale = self._palm_scale(hand)
        if scale < 1e-4:
            return False
        pinch_dist = _dist2d(hand.thumb_tip, hand.index_tip)
        return (pinch_dist / scale) <= PINCH_DISTANCE_RATIO

    def _is_open_palm(self, hand: TrackedHand) -> bool:
        """Detect all 4 fingers + thumb extended while not pinching."""
        scale = self._palm_scale(hand)
        if scale < 1e-4 or self._is_pinch(hand):
            return False

        wrist = _lm_xy(hand.landmarks[0])
        for pip_idx, tip_idx in ((6, 8), (10, 12), (14, 16), (18, 20)):
            pip_dist = _dist2d(wrist, _lm_xy(hand.landmarks[pip_idx]))
            tip_dist = _dist2d(wrist, _lm_xy(hand.landmarks[tip_idx]))
            if pip_dist < 1e-4 or (tip_dist / pip_dist) < OPEN_PALM_FINGER_RATIO:
                return False

        thumb_spread = _dist2d(hand.thumb_tip, _lm_xy(hand.landmarks[5]))
        return (thumb_spread / scale) >= OPEN_PALM_THUMB_RATIO

    def _compute_pose_metrics(
        self, pose: Optional[TrackedPose], hands: List[TrackedHand]
    ) -> Tuple[bool, bool, str, float]:
        """Update smoothed upper-body and lower-body pose metrics."""
        if pose is None or not pose.is_upper_body_visible():
            self._smoothed_lean *= 0.85
            self._smoothed_left_raise *= 0.85
            self._smoothed_right_raise *= 0.85
            self._smoothed_tpose *= 0.85
            self._smoothed_left_knee *= 0.85
            self._smoothed_right_knee *= 0.85
            self._smoothed_wide_stance *= 0.85
            return False, False, "NEUTRAL", self._smoothed_lean

        raw_lean, _, _ = pose.lean_metrics()
        width = max(pose.shoulder_width(), 1e-4)
        ls, rs = pose.left_shoulder, pose.right_shoulder
        le, re = pose.left_elbow, pose.right_elbow
        lw, rw = pose.left_wrist, pose.right_wrist

        raw_left_raise = (ls.y - lw.y) / width
        raw_right_raise = (rs.y - rw.y) / width

        left_hand = self._find_hand(hands, "Left")
        right_hand = self._find_hand(hands, "Right")
        if left_hand is not None:
            raw_left_raise = max(raw_left_raise, (ls.y - left_hand.wrist[1]) / width)
        if right_hand is not None:
            raw_right_raise = max(raw_right_raise, (rs.y - right_hand.wrist[1]) / width)

        left_out = (ls.x - le.x) / width
        right_out = (re.x - rs.x) / width
        left_level = 1.0 - _clamp01(abs(le.y - ls.y) / (width * TPOSE_MAX_VERT_RATIO))
        right_level = 1.0 - _clamp01(abs(re.y - rs.y) / (width * TPOSE_MAX_VERT_RATIO))
        not_raised_high = 1.0 - _clamp01(
            (max(raw_left_raise, raw_right_raise) - 0.30) / 0.35
        )
        raw_tpose = (
            min(
                _clamp01(left_out / TPOSE_ELBOW_EXT_RATIO),
                _clamp01(right_out / TPOSE_ELBOW_EXT_RATIO),
                left_level,
                right_level,
            )
            * not_raised_high
        )

        a_lean = LEAN_SMOOTHING_ALPHA
        a_pose = POSE_SMOOTHING_ALPHA
        self._smoothed_lean = (1.0 - a_lean) * self._smoothed_lean + a_lean * raw_lean
        self._smoothed_left_raise = (
            (1.0 - a_pose) * self._smoothed_left_raise + a_pose * raw_left_raise
        )
        self._smoothed_right_raise = (
            (1.0 - a_pose) * self._smoothed_right_raise + a_pose * raw_right_raise
        )
        self._smoothed_tpose = (1.0 - a_pose) * self._smoothed_tpose + a_pose * raw_tpose

        # Lower-body leg metrics (when hips & knees are inside the webcam frame)
        lower_ok = pose.is_lower_body_visible()
        if lower_ok:
            lh, rh = pose.left_hip, pose.right_hip
            lk, rk = pose.left_knee, pose.right_knee
            la, ra = pose.left_ankle, pose.right_ankle

            l_dy = (lk.y - lh.y) / width
            r_dy = (rk.y - rh.y) / width
            span = max(KNEE_DOWN_MIN_DY_RATIO - KNEE_UP_MAX_DY_RATIO, 1e-4)

            raw_l_knee = _clamp01((KNEE_DOWN_MIN_DY_RATIO - l_dy) / span)
            raw_r_knee = _clamp01((KNEE_DOWN_MIN_DY_RATIO - r_dy) / span)

            knee_spread = abs(rk.x - lk.x) / width
            la_vis = getattr(la, "visibility", 1.0)
            ra_vis = getattr(ra, "visibility", 1.0)
            ankles_visible = (
                (la_vis is None or la_vis >= 0.4)
                and (ra_vis is None or ra_vis >= 0.4)
                and 0.0 <= la.x <= 1.0
                and 0.0 <= ra.x <= 1.0
            )
            if ankles_visible:
                spread = abs(ra.x - la.x) / width
                base_spread = 0.90
            else:
                spread = knee_spread
                base_spread = 1.05

            # True wide stance requires both legs grounded (neither knee lifted)
            both_legs_grounded = _clamp01(1.0 - max(raw_l_knee, raw_r_knee) * 1.4)
            raw_wide = (
                _clamp01((spread - base_spread) / max(WIDE_STANCE_RATIO - base_spread, 1e-4))
                * both_legs_grounded
            )
        else:
            raw_l_knee = 0.0
            raw_r_knee = 0.0
            raw_wide = 0.0

        self._smoothed_left_knee = (
            (1.0 - a_pose) * self._smoothed_left_knee + a_pose * raw_l_knee
        )
        self._smoothed_right_knee = (
            (1.0 - a_pose) * self._smoothed_right_knee + a_pose * raw_r_knee
        )
        self._smoothed_wide_stance = (
            (1.0 - a_pose) * self._smoothed_wide_stance + a_pose * raw_wide
        )

        if self._smoothed_lean <= -BODY_LEAN_THRESHOLD:
            lean_label = "LEFT"
        elif self._smoothed_lean >= BODY_LEAN_THRESHOLD:
            lean_label = "RIGHT"
        else:
            lean_label = "NEUTRAL"

        return True, lower_ok, lean_label, self._smoothed_lean

    @staticmethod
    def _visibility(lm) -> float:
        vis = getattr(lm, "visibility", 1.0)
        return 1.0 if vis is None else float(vis)

    def _update_back_score(self, pose: Optional[TrackedPose], now: float) -> None:
        """Track how much the player's back faces the camera (0..1, smoothed).

        Two cues, whichever is stronger:
        - the face (nose + eyes) fades while the shoulders are still tracked;
        - the player's left/right shoulders swap sides in the mirrored image.
        """
        if pose is None or len(pose.landmarks) < 13:
            self._smoothed_back *= 0.85
            return

        ls, rs = pose.left_shoulder, pose.right_shoulder
        if min(self._visibility(ls), self._visibility(rs)) < SPIN_MIN_SHOULDER_VISIBILITY:
            self._smoothed_back *= 0.85
            return

        face_vis = max(self._visibility(pose.landmarks[i]) for i in (0, 2, 5))
        face_span = max(SPIN_FACE_SEEN_VISIBILITY - SPIN_FACE_HIDDEN_VISIBILITY, 1e-4)
        face_hidden = _clamp01((SPIN_FACE_SEEN_VISIBILITY - face_vis) / face_span)

        # Facing the camera (mirrored): left shoulder is on the left of the image
        shoulders_swapped = _clamp01((ls.x - rs.x) / 0.04)

        raw_back = max(face_hidden, shoulders_swapped)
        a = SPIN_SMOOTHING_ALPHA
        self._smoothed_back = (1.0 - a) * self._smoothed_back + a * raw_back
        if self._smoothed_back >= SPIN_BACK_CONFIRM:
            self._last_back_time = now

    def _turn_around_score(self, upper_ok: bool, now: float) -> float:
        """0-50% while turning away, 50% with the back shown, 100% once facing again."""
        back = self._smoothed_back
        if now - self._last_back_time > SPIN_RETURN_WINDOW_SEC:
            # Step 1: turn your back to the camera
            return round(_clamp01(back / SPIN_BACK_CONFIRM) * 50.0, 1)

        # Step 2: face the camera again
        facing_again = _clamp01((SPIN_BACK_CONFIRM - back) / (SPIN_BACK_CONFIRM - 0.30))
        if not upper_ok:
            facing_again = min(facing_again, 0.6)
        return round(50.0 + facing_again * 50.0, 1)

    def _update_confirm(self, name: str, active: bool, required: int) -> bool:
        self._confirm_counts[name] = self._confirm_counts[name] + 1 if active else 0
        return self._confirm_counts[name] >= required

    def _check_cooldown_trigger(
        self, name: str, confirmed: bool, now: float
    ) -> Tuple[bool, float]:
        cooldown = self._cooldown_durations[name]
        remaining = max(0.0, cooldown - (now - self._last_trigger_times[name]))
        if confirmed and remaining <= 0.0:
            self._last_trigger_times[name] = now
            return True, cooldown
        return False, remaining

    def _compute_move_scores(
        self,
        open_palms_count: int,
        pinch_active: bool,
    ) -> Dict[str, float]:
        """Score every upper-body, hand, and leg dance move on a 0..100% scale."""
        l_up = _clamp01(self._smoothed_left_raise / ARM_RAISED_RATIO)
        r_up = _clamp01(self._smoothed_right_raise / ARM_RAISED_RATIO)
        l_down = _clamp01(1.0 - max(0.0, self._smoothed_left_raise) / ARM_RAISED_RATIO)
        r_down = _clamp01(1.0 - max(0.0, self._smoothed_right_raise) / ARM_RAISED_RATIO)

        l_knee_only = min(
            self._smoothed_left_knee,
            _clamp01(1.0 - self._smoothed_right_knee * 0.8),
        )
        r_knee_only = min(
            self._smoothed_right_knee,
            _clamp01(1.0 - self._smoothed_left_knee * 0.8),
        )

        return {
            "ARMS_UP": round(min(l_up, r_up) * 100.0, 1),
            "T_POSE": round(self._smoothed_tpose * 100.0, 1),
            "LEFT_HAND_UP": round(min(l_up, r_down) * 100.0, 1),
            "RIGHT_HAND_UP": round(min(r_up, l_down) * 100.0, 1),
            "LEAN_LEFT": round(
                _clamp01((-self._smoothed_lean) / BODY_LEAN_THRESHOLD) * 100.0, 1
            ),
            "LEAN_RIGHT": round(
                _clamp01(self._smoothed_lean / BODY_LEAN_THRESHOLD) * 100.0, 1
            ),
            "DOUBLE_PALM": (
                100.0
                if open_palms_count >= 2
                else (50.0 if open_palms_count == 1 else 0.0)
            ),
            "PINCH_SNAP": 100.0 if pinch_active else 0.0,
            "LEFT_KNEE_UP": round(l_knee_only * 100.0, 1),
            "RIGHT_KNEE_UP": round(r_knee_only * 100.0, 1),
            "WIDE_STANCE": round(self._smoothed_wide_stance * 100.0, 1),
        }

    def update(
        self,
        pose: Optional[TrackedPose],
        hands: List[TrackedHand],
        now: Optional[float] = None,
    ) -> GestureState:
        """Evaluate body dance poses, leg moves, and hand gestures."""
        current_time = time.perf_counter() if now is None else now

        upper_ok, lower_ok, body_lean, lean_score = self._compute_pose_metrics(
            pose, hands
        )
        self._update_back_score(pose, current_time)
        back_turned = self._smoothed_back >= SPIN_BACK_CONFIRM

        open_palm_hands = [h for h in hands if self._is_open_palm(h)]
        raw_open_palm = len(open_palm_hands) >= 1
        raw_double_palm = len(open_palm_hands) >= 2
        raw_pinch = any(self._is_pinch(h) for h in hands)

        open_palm = self._update_confirm(
            "OPEN_PALM", raw_open_palm, CONFIRM_FRAMES_OPEN_PALM
        )
        double_palm = self._update_confirm(
            "DOUBLE_PALM", raw_double_palm, CONFIRM_FRAMES_DOUBLE_PALM
        )
        pinch = self._update_confirm("PINCH", raw_pinch, CONFIRM_FRAMES_PINCH)

        trig_palm, cd_palm = self._check_cooldown_trigger(
            "OPEN_PALM", open_palm, current_time
        )
        trig_pinch, cd_pinch = self._check_cooldown_trigger(
            "PINCH", pinch, current_time
        )

        triggered: List[str] = []
        if trig_palm:
            triggered.append("OPEN_PALM")
        if trig_pinch:
            triggered.append("PINCH")

        move_scores = self._compute_move_scores(
            open_palms_count=len(open_palm_hands),
            pinch_active=pinch,
        )
        move_scores["TURN_AROUND"] = self._turn_around_score(upper_ok, current_time)

        if back_turned:
            primary_label = "BACK TURNED"
        elif move_scores["TURN_AROUND"] >= 85.0:
            primary_label = "TURNED AROUND!"
        elif double_palm:
            primary_label = "DOUBLE PALM"
        elif move_scores["LEFT_KNEE_UP"] >= 80.0:
            primary_label = "LEFT KNEE UP"
        elif move_scores["RIGHT_KNEE_UP"] >= 80.0:
            primary_label = "RIGHT KNEE UP"
        elif move_scores["WIDE_STANCE"] >= 80.0:
            primary_label = "WIDE STANCE"
        elif move_scores["ARMS_UP"] >= 80.0:
            primary_label = "ARMS UP"
        elif move_scores["T_POSE"] >= 75.0:
            primary_label = "T-POSE"
        elif move_scores["LEFT_HAND_UP"] >= 80.0:
            primary_label = "LEFT HAND UP"
        elif move_scores["RIGHT_HAND_UP"] >= 80.0:
            primary_label = "RIGHT HAND UP"
        elif body_lean == "LEFT":
            primary_label = "LEAN LEFT"
        elif body_lean == "RIGHT":
            primary_label = "LEAN RIGHT"
        elif pinch:
            primary_label = "PINCH SNAP"
        elif open_palm:
            primary_label = "OPEN PALM"
        else:
            primary_label = "NEUTRAL"

        return GestureState(
            upper_body_visible=upper_ok,
            lower_body_visible=lower_ok,
            body_lean=body_lean,
            lean_score=lean_score,
            left_arm_raise=self._smoothed_left_raise,
            right_arm_raise=self._smoothed_right_raise,
            t_pose_score=self._smoothed_tpose,
            left_knee_lift=self._smoothed_left_knee,
            right_knee_lift=self._smoothed_right_knee,
            wide_stance_score=self._smoothed_wide_stance,
            back_score=self._smoothed_back,
            back_turned=back_turned,
            open_palm=open_palm,
            double_palm=double_palm,
            pinch=pinch,
            hands_count=len(hands),
            triggered_actions=triggered,
            primary_label=primary_label,
            move_scores=move_scores,
            cooldowns={"OPEN_PALM": cd_palm, "PINCH": cd_pinch},
        )
