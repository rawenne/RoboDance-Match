"""Score, combo and lives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from settings import NEON_GREEN, NEON_RED, NEON_YELLOW, STARTING_LIVES


@dataclass
class FloatingPopup:
    text: str
    color: Tuple[int, int, int]
    x: float
    y: float
    timer: float = 1.1


class ScoreManager:
    """Tracks score, combo multiplier, remaining lives, and accuracy stats."""

    def __init__(self, starting_lives: int = STARTING_LIVES) -> None:
        self.starting_lives = starting_lives
        self.score: int = 0
        self.combo: int = 0
        self.max_combo: int = 0
        self.lives: int = starting_lives
        self.perfect_count: int = 0
        self.good_count: int = 0
        self.miss_count: int = 0
        self.popups: List[FloatingPopup] = []

    def reset(self) -> None:
        self.score = 0
        self.combo = 0
        self.max_combo = 0
        self.lives = self.starting_lives
        self.perfect_count = 0
        self.good_count = 0
        self.miss_count = 0
        self.popups.clear()

    def register_perfect(self, popup_x: float, popup_y: float) -> int:
        self.combo += 1
        self.max_combo = max(self.max_combo, self.combo)
        self.perfect_count += 1
        multiplier = min(4, 1 + (self.combo - 1) // 3)
        points = 150 * multiplier
        self.score += points
        label = f"PERFECT! +{points}" if multiplier == 1 else f"PERFECT x{multiplier}! +{points}"
        self.popups.append(FloatingPopup(label, NEON_GREEN, popup_x, popup_y))
        return points

    def register_good(self, popup_x: float, popup_y: float) -> int:
        self.combo += 1
        self.max_combo = max(self.max_combo, self.combo)
        self.good_count += 1
        points = 80
        self.score += points
        self.popups.append(FloatingPopup(f"GOOD! +{points}", NEON_YELLOW, popup_x, popup_y))
        return points

    def register_miss(self, popup_x: float, popup_y: float) -> None:
        self.combo = 0
        self.miss_count += 1
        self.lives = max(0, self.lives - 1)
        self.popups.append(FloatingPopup("MISS! -1 LIFE", NEON_RED, popup_x, popup_y))

    @property
    def is_game_over(self) -> bool:
        return self.lives <= 0

    @property
    def accuracy_percent(self) -> float:
        total = self.perfect_count + self.good_count + self.miss_count
        if total == 0:
            return 100.0
        weighted = self.perfect_count + 0.65 * self.good_count
        return round((weighted / total) * 100.0, 1)

    def update(self, dt: float) -> None:
        alive: List[FloatingPopup] = []
        for pop in self.popups:
            pop.timer -= dt
            if pop.timer > 0:
                pop.y -= 42.0 * dt
                alive.append(pop)
        self.popups = alive
