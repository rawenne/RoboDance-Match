"""The 4 levels and the random move sequences."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class LevelConfig:
    """Configuration for one difficulty stage of RoboDance Match."""

    number: int
    name: str
    subtitle: str
    time_per_move: float
    pass_threshold: float
    hold_seconds: float
    move_count: int
    move_pool: Tuple[str, ...]
    requires_full_body: bool = False
    featured_move: str = ""  # Move that must appear at least featured_count times
    featured_count: int = 0


LEVELS: Tuple[LevelConfig, ...] = (
    LevelConfig(
        number=1,
        name="Level 1: Warm-Up Groove",
        subtitle="Upper-body basics & slow tempo (Seated or Standing)",
        time_per_move=8.0,
        pass_threshold=80.0,
        hold_seconds=0.25,
        move_count=6,
        move_pool=(
            "ARMS_UP",
            "T_POSE",
            "LEAN_LEFT",
            "LEAN_RIGHT",
            "LEFT_HAND_UP",
            "RIGHT_HAND_UP",
        ),
        requires_full_body=False,
    ),
    LevelConfig(
        number=2,
        name="Level 2: Cyber Funk",
        subtitle="Faster tempo + Hand precision (Open Palms & Pinch Snap!)",
        time_per_move=6.0,
        pass_threshold=85.0,
        hold_seconds=0.25,
        move_count=8,
        move_pool=(
            "ARMS_UP",
            "T_POSE",
            "LEFT_HAND_UP",
            "RIGHT_HAND_UP",
            "LEAN_LEFT",
            "LEAN_RIGHT",
            "DOUBLE_PALM",
            "PINCH_SNAP",
        ),
        requires_full_body=False,
    ),
    LevelConfig(
        number=3,
        name="Level 3: Full-Body Mega Mix",
        subtitle="Step back! Fast full-body routine with Leg Moves!",
        time_per_move=5.5,
        pass_threshold=85.0,
        hold_seconds=0.20,
        move_count=9,
        move_pool=(
            "ARMS_UP",
            "T_POSE",
            "DOUBLE_PALM",
            "PINCH_SNAP",
            "LEAN_LEFT",
            "LEAN_RIGHT",
            "LEFT_KNEE_UP",
            "RIGHT_KNEE_UP",
            "WIDE_STANCE",
        ),
        requires_full_body=True,
    ),
    LevelConfig(
        number=4,
        name="Level 4: Spin Master",
        subtitle="Turn your back to the camera, then spin back to face it!",
        time_per_move=7.0,
        pass_threshold=85.0,
        hold_seconds=0.20,
        move_count=10,
        move_pool=(
            "TURN_AROUND",
            "ARMS_UP",
            "T_POSE",
            "DOUBLE_PALM",
            "LEAN_LEFT",
            "LEAN_RIGHT",
            "LEFT_KNEE_UP",
            "RIGHT_KNEE_UP",
            "WIDE_STANCE",
        ),
        requires_full_body=True,
        featured_move="TURN_AROUND",
        featured_count=3,
    ),
)

MOVE_DISPLAY_INFO = {
    "ARMS_UP": ("ARMS UP!", "Raise BOTH arms high!"),
    "T_POSE": ("T-POSE!", "Stretch BOTH arms out wide!"),
    "LEFT_HAND_UP": ("LEFT HAND UP!", "Raise ONLY your LEFT arm!"),
    "RIGHT_HAND_UP": ("RIGHT HAND UP!", "Raise ONLY your RIGHT arm!"),
    "LEAN_LEFT": ("LEAN LEFT!", "Tilt your upper body LEFT!"),
    "LEAN_RIGHT": ("LEAN RIGHT!", "Tilt your upper body RIGHT!"),
    "DOUBLE_PALM": ("DOUBLE PALM!", "Show BOTH open hands!"),
    "PINCH_SNAP": ("PINCH SNAP!", "Pinch thumb + index finger!"),
    "LEFT_KNEE_UP": ("LEFT KNEE UP!", "Lift your LEFT knee high!"),
    "RIGHT_KNEE_UP": ("RIGHT KNEE UP!", "Lift your RIGHT knee high!"),
    "WIDE_STANCE": ("WIDE STANCE!", "Spread both legs WIDE!"),
    "TURN_AROUND": ("TURN AROUND!", "Show your BACK, then face the camera again!"),
}


def build_level_sequence(level: LevelConfig) -> List[str]:
    """Build a varied dance sequence without immediate identical repeats."""
    pool = list(level.move_pool)
    sequence: List[str] = []

    # Ensure every move in the pool appears at least once when possible
    shuffled = pool[:]
    random.shuffle(shuffled)
    for move in shuffled:
        if len(sequence) < level.move_count:
            sequence.append(move)

    while len(sequence) < level.move_count:
        candidates = [m for m in pool if not sequence or m != sequence[-1]]
        sequence.append(random.choice(candidates))

    if level.featured_move:
        _feature_move(sequence, level.featured_move, level.featured_count)

    return sequence


def _feature_move(sequence: List[str], move: str, count: int) -> None:
    """Swap moves in place until `move` appears `count` times, never back-to-back."""
    slots = list(range(len(sequence)))
    random.shuffle(slots)
    for i in slots:
        if sequence.count(move) >= count:
            return
        if sequence[i] == move:
            continue
        prev_ok = i == 0 or sequence[i - 1] != move
        next_ok = i == len(sequence) - 1 or sequence[i + 1] != move
        if prev_ok and next_ok:
            sequence[i] = move
