"""The robot dancer drawing and the particle effects."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import pygame

from settings import NEON_CYAN, NEON_GREEN, NEON_PINK, NEON_YELLOW, TEXT_WHITE

# Joint target dictionary: angles in degrees (0 = pointing straight down,
# negative = swung outward to left, positive = swung outward to right) + lean/knee offsets
PoseTargets = Dict[str, float]

MOVE_POSE_TARGETS: Dict[str, PoseTargets] = {
    "NEUTRAL": {
        "lean": 0.0,
        "l_shoulder": -18.0,
        "l_elbow": -10.0,
        "r_shoulder": 18.0,
        "r_elbow": 10.0,
        "l_hip": -6.0,
        "l_knee": 0.0,
        "r_hip": 6.0,
        "r_knee": 0.0,
        "hand_fx": 0.0,
    },
    "ARMS_UP": {
        "lean": 0.0,
        "l_shoulder": -155.0,
        "l_elbow": 15.0,
        "r_shoulder": 155.0,
        "r_elbow": -15.0,
        "l_hip": -8.0,
        "l_knee": 0.0,
        "r_hip": 8.0,
        "r_knee": 0.0,
        "hand_fx": 0.0,
    },
    "T_POSE": {
        "lean": 0.0,
        "l_shoulder": -92.0,
        "l_elbow": 0.0,
        "r_shoulder": 92.0,
        "r_elbow": 0.0,
        "l_hip": -8.0,
        "l_knee": 0.0,
        "r_hip": 8.0,
        "r_knee": 0.0,
        "hand_fx": 0.0,
    },
    "LEFT_HAND_UP": {
        "lean": -6.0,
        "l_shoulder": -155.0,
        "l_elbow": 18.0,
        "r_shoulder": 22.0,
        "r_elbow": 10.0,
        "l_hip": -6.0,
        "l_knee": 0.0,
        "r_hip": 8.0,
        "r_knee": 0.0,
        "hand_fx": 0.0,
    },
    "RIGHT_HAND_UP": {
        "lean": 6.0,
        "l_shoulder": -22.0,
        "l_elbow": -10.0,
        "r_shoulder": 155.0,
        "r_elbow": -18.0,
        "l_hip": -8.0,
        "l_knee": 0.0,
        "r_hip": 6.0,
        "r_knee": 0.0,
        "hand_fx": 0.0,
    },
    "LEAN_LEFT": {
        "lean": -26.0,
        "l_shoulder": -55.0,
        "l_elbow": -25.0,
        "r_shoulder": 45.0,
        "r_elbow": 20.0,
        "l_hip": -14.0,
        "l_knee": 12.0,
        "r_hip": 16.0,
        "r_knee": 0.0,
        "hand_fx": 0.0,
    },
    "LEAN_RIGHT": {
        "lean": 26.0,
        "l_shoulder": -45.0,
        "l_elbow": -20.0,
        "r_shoulder": 55.0,
        "r_elbow": 25.0,
        "l_hip": -16.0,
        "l_knee": 0.0,
        "r_hip": 14.0,
        "r_knee": -12.0,
        "hand_fx": 0.0,
    },
    "DOUBLE_PALM": {
        "lean": 0.0,
        "l_shoulder": -75.0,
        "l_elbow": -65.0,
        "r_shoulder": 75.0,
        "r_elbow": 65.0,
        "l_hip": -8.0,
        "l_knee": 0.0,
        "r_hip": 8.0,
        "r_knee": 0.0,
        "hand_fx": 1.0,  # Glowing open-palm rings
    },
    "PINCH_SNAP": {
        "lean": 8.0,
        "l_shoulder": -30.0,
        "l_elbow": -20.0,
        "r_shoulder": 68.0,
        "r_elbow": 65.0,
        "l_hip": -8.0,
        "l_knee": 0.0,
        "r_hip": 8.0,
        "r_knee": 0.0,
        "hand_fx": 2.0,  # Finger-snap spark
    },
    "LEFT_KNEE_UP": {
        "lean": 5.0,
        "l_shoulder": -45.0,
        "l_elbow": -25.0,
        "r_shoulder": 45.0,
        "r_elbow": 25.0,
        "l_hip": -68.0,
        "l_knee": 85.0,
        "r_hip": 4.0,
        "r_knee": 0.0,
        "hand_fx": 0.0,
    },
    "RIGHT_KNEE_UP": {
        "lean": -5.0,
        "l_shoulder": -45.0,
        "l_elbow": -25.0,
        "r_shoulder": 45.0,
        "r_elbow": 25.0,
        "l_hip": -4.0,
        "l_knee": 0.0,
        "r_hip": 68.0,
        "r_knee": -85.0,
        "hand_fx": 0.0,
    },
    "WIDE_STANCE": {
        "lean": 0.0,
        "l_shoulder": -118.0,
        "l_elbow": -10.0,
        "r_shoulder": 118.0,
        "r_elbow": 10.0,
        "l_hip": -36.0,
        "l_knee": 12.0,
        "r_hip": 36.0,
        "r_knee": -12.0,
        "hand_fx": 0.0,
    },
    "TURN_AROUND": {
        "lean": 0.0,
        "l_shoulder": -70.0,
        "l_elbow": -35.0,
        "r_shoulder": 70.0,
        "r_elbow": 35.0,
        "l_hip": -8.0,
        "l_knee": 0.0,
        "r_hip": 8.0,
        "r_knee": 0.0,
        "hand_fx": 0.0,
    },
}

SPIN_SPEED_RAD = 2.6  # Robot spin speed for the TURN_AROUND move


@dataclass
class SparkParticle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    color: Tuple[int, int, int]
    radius: float


class ParticleSystem:
    """Simple neon burst particles when the player hits a dance pose."""

    def __init__(self) -> None:
        self.particles: List[SparkParticle] = []

    def emit_burst(
        self, x: float, y: float, color: Tuple[int, int, int], count: int = 24
    ) -> None:
        for _ in range(count):
            angle = random.uniform(0, math.tau)
            speed = random.uniform(80.0, 280.0)
            life = random.uniform(0.4, 0.9)
            self.particles.append(
                SparkParticle(
                    x=x,
                    y=y,
                    vx=math.cos(angle) * speed,
                    vy=math.sin(angle) * speed - 40.0,
                    life=life,
                    max_life=life,
                    color=color,
                    radius=random.uniform(3.0, 6.5),
                )
            )

    def update(self, dt: float) -> None:
        alive: List[SparkParticle] = []
        for p in self.particles:
            p.life -= dt
            if p.life > 0:
                p.x += p.vx * dt
                p.y += p.vy * dt
                p.vy += 220.0 * dt
                alive.append(p)
        self.particles = alive

    def draw(self, surface: pygame.Surface) -> None:
        for p in self.particles:
            ratio = max(0.0, p.life / p.max_life)
            r = max(1, int(p.radius * ratio))
            pygame.draw.circle(surface, p.color, (int(p.x), int(p.y)), r)


def _endpoint(
    origin: Tuple[float, float], angle_deg: float, length: float
) -> Tuple[float, float]:
    """Compute joint endpoint where 0 deg is straight down."""
    rad = math.radians(angle_deg)
    return (origin[0] + math.sin(rad) * length, origin[1] + math.cos(rad) * length)


class RobotDancer:
    """Articulated 2D robot character with smooth pose interpolation & beat bounce."""

    def __init__(self, center_x: float, floor_y: float, scale: float = 1.0) -> None:
        self.center_x = center_x
        self.floor_y = floor_y
        self.scale = scale
        self.target_move = "NEUTRAL"
        self.current: Dict[str, float] = dict(MOVE_POSE_TARGETS["NEUTRAL"])
        self._time = 0.0
        self.glow_timer = 0.0
        self.glow_color = NEON_CYAN

    def set_pose(self, move_name: str) -> None:
        self.target_move = move_name if move_name in MOVE_POSE_TARGETS else "NEUTRAL"

    def trigger_glow(self, color: Tuple[int, int, int], duration: float = 0.55) -> None:
        self.glow_color = color
        self.glow_timer = duration

    def update(self, dt: float, bpm: float = 115.0) -> None:
        self._time += dt
        if self.glow_timer > 0:
            self.glow_timer = max(0.0, self.glow_timer - dt)

        target = MOVE_POSE_TARGETS.get(self.target_move, MOVE_POSE_TARGETS["NEUTRAL"])
        lerp_speed = min(1.0, dt * 9.5)
        for key, target_val in target.items():
            self.current[key] += (target_val - self.current[key]) * lerp_speed

    def draw(self, surface: pygame.Surface, match_pct: float = 0.0) -> None:
        self._draw_floor(surface)
        if self.target_move == "TURN_AROUND":
            self._draw_spinning(surface, match_pct)
        else:
            self._draw_body(surface, match_pct)

    def _draw_floor(self, surface: pygame.Surface) -> None:
        """Dance floor shadow + neon ring."""
        s = self.scale
        shadow_rect = pygame.Rect(0, 0, int(170 * s), int(34 * s))
        shadow_rect.center = (int(self.center_x), int(self.floor_y))
        pygame.draw.ellipse(surface, (18, 30, 62), shadow_rect)
        ring_col = self.glow_color if self.glow_timer > 0 else NEON_CYAN
        pygame.draw.ellipse(surface, ring_col, shadow_rect, 2)

    def _draw_spinning(self, surface: pygame.Surface, match_pct: float) -> None:
        """Render the robot turning on itself (horizontal squash + back view)."""
        s = self.scale
        facing = math.cos(self._time * SPIN_SPEED_RAD)
        w, h = int(420 * s), int(400 * s)
        floor_offset = int(40 * s)

        layer = pygame.Surface((w, h), pygame.SRCALPHA)
        real_x, real_y = self.center_x, self.floor_y
        self.center_x, self.floor_y = w / 2, h - floor_offset
        try:
            self._draw_body(layer, match_pct, facing_back=facing < 0)
        finally:
            self.center_x, self.floor_y = real_x, real_y

        squashed_w = max(4, int(w * max(0.12, abs(facing))))
        squashed = pygame.transform.smoothscale(layer, (squashed_w, h))
        surface.blit(
            squashed,
            (int(real_x - squashed_w / 2), int(real_y - (h - floor_offset))),
        )
        self._draw_spin_arrows(surface)

    def _draw_spin_arrows(self, surface: pygame.Surface) -> None:
        """Rotating circular arrows around the robot's feet."""
        s = self.scale
        cx, cy = self.center_x, self.floor_y - 14 * s
        rx, ry = 115 * s, 17 * s
        base = self._time * SPIN_SPEED_RAD
        for k in range(2):
            start = base + k * math.pi
            pts = [
                (cx + math.cos(start + i * 0.12) * rx, cy + math.sin(start + i * 0.12) * ry)
                for i in range(14)
            ]
            pygame.draw.lines(surface, NEON_YELLOW, False, pts, 3)
            tip = pts[-1]
            ang = start + 13 * 0.12
            tangent = (-math.sin(ang) * rx, math.cos(ang) * ry)
            norm = math.hypot(*tangent) or 1.0
            tx, ty = tangent[0] / norm, tangent[1] / norm
            head = [
                (tip[0] + tx * 12 * s, tip[1] + ty * 12 * s),
                (tip[0] - ty * 8 * s, tip[1] + tx * 8 * s),
                (tip[0] + ty * 8 * s, tip[1] - tx * 8 * s),
            ]
            pygame.draw.polygon(surface, NEON_YELLOW, head)

    def _draw_body(
        self, surface: pygame.Surface, match_pct: float, facing_back: bool = False
    ) -> None:
        s = self.scale
        beat_bounce = abs(math.sin(self._time * 5.2)) * 7.0 * s
        lean_deg = self.current["lean"]

        # Pelvis anchor
        hip_center = (self.center_x, self.floor_y - 122 * s + beat_bounce * 0.5)
        torso_len = 86 * s
        shoulder_center = _endpoint(hip_center, 180.0 + lean_deg, torso_len)

        # Neck & Head
        head_center = _endpoint(shoulder_center, 180.0 + lean_deg * 0.85, 36 * s)
        accent = self.glow_color if self.glow_timer > 0 else (
            NEON_GREEN if match_pct >= 85.0 else NEON_CYAN
        )

        # Legs (Left & Right)
        l_hip_pt = (hip_center[0] - 20 * s, hip_center[1])
        r_hip_pt = (hip_center[0] + 20 * s, hip_center[1])

        l_knee_pt = _endpoint(l_hip_pt, self.current["l_hip"], 54 * s)
        l_foot_pt = _endpoint(
            l_knee_pt, self.current["l_hip"] + self.current["l_knee"], 54 * s
        )
        r_knee_pt = _endpoint(r_hip_pt, self.current["r_hip"], 54 * s)
        r_foot_pt = _endpoint(
            r_knee_pt, self.current["r_hip"] + self.current["r_knee"], 54 * s
        )

        self._draw_limb(surface, l_hip_pt, l_knee_pt, l_foot_pt, s, accent, is_leg=True)
        self._draw_limb(surface, r_hip_pt, r_knee_pt, r_foot_pt, s, accent, is_leg=True)

        # Torso polygon (rotates cleanly with body lean)
        rad = math.radians(lean_deg)
        cos_a, sin_a = math.cos(rad), math.sin(rad)

        def rot_offset(dx: float, dy: float) -> Tuple[int, int]:
            rx = dx * cos_a - dy * sin_a
            ry = dx * sin_a + dy * cos_a
            return (int(hip_center[0] + rx), int(hip_center[1] + ry))

        torso_poly = [
            rot_offset(-34 * s, -torso_len),
            rot_offset(34 * s, -torso_len),
            rot_offset(24 * s, 4 * s),
            rot_offset(-24 * s, 4 * s),
        ]
        pygame.draw.polygon(surface, (46, 58, 96), torso_poly)
        pygame.draw.polygon(surface, accent, torso_poly, 3)

        if facing_back:
            # Back panel: cooling vents instead of the glowing chest core
            for i in range(3):
                y = -torso_len * (0.75 - i * 0.18)
                pygame.draw.line(
                    surface, accent, rot_offset(-16 * s, y), rot_offset(16 * s, y), 3
                )
        else:
            # Glowing chest core equalizer
            core_pt = rot_offset(0, -torso_len * 0.55)
            core_r = int((13 + 3 * math.sin(self._time * 8.0)) * s)
            pygame.draw.circle(surface, NEON_PINK, core_pt, core_r)
            pygame.draw.circle(surface, TEXT_WHITE, core_pt, max(3, core_r // 2))

        # Shoulders & Arms
        l_sh_pt = rot_offset(-38 * s, -torso_len + 10 * s)
        r_sh_pt = rot_offset(38 * s, -torso_len + 10 * s)

        l_elbow_pt = _endpoint(l_sh_pt, self.current["l_shoulder"] + lean_deg * 0.4, 52 * s)
        l_hand_pt = _endpoint(
            l_elbow_pt,
            self.current["l_shoulder"] + self.current["l_elbow"] + lean_deg * 0.4,
            48 * s,
        )
        r_elbow_pt = _endpoint(r_sh_pt, self.current["r_shoulder"] + lean_deg * 0.4, 52 * s)
        r_hand_pt = _endpoint(
            r_elbow_pt,
            self.current["r_shoulder"] + self.current["r_elbow"] + lean_deg * 0.4,
            48 * s,
        )

        self._draw_limb(surface, l_sh_pt, l_elbow_pt, l_hand_pt, s, accent, is_leg=False)
        self._draw_limb(surface, r_sh_pt, r_elbow_pt, r_hand_pt, s, accent, is_leg=False)

        # Hand gesture visual cues (Open Palm rings or Pinch Snap sparks)
        if self.target_move == "DOUBLE_PALM":
            for hand_pt in (l_hand_pt, r_hand_pt):
                self._draw_open_palm_cue(surface, hand_pt, s)
        elif self.target_move == "PINCH_SNAP":
            self._draw_pinch_cue(surface, r_hand_pt, s)

        # Robot Head + Antenna + Visor Eyes
        hx, hy = int(head_center[0]), int(head_center[1] - 12 * s)
        head_rect = pygame.Rect(0, 0, int(68 * s), int(52 * s))
        head_rect.center = (hx, hy)
        pygame.draw.line(
            surface, accent, (hx, head_rect.top), (hx, head_rect.top - int(18 * s)), 3
        )
        pygame.draw.circle(
            surface, NEON_YELLOW, (hx, head_rect.top - int(20 * s)), int(6 * s)
        )
        pygame.draw.rect(surface, (52, 66, 108), head_rect, border_radius=12)
        pygame.draw.rect(surface, accent, head_rect, 3, border_radius=12)

        if facing_back:
            # Back of the head: no visor, just a speaker grille
            for dx in (-12, 0, 12):
                pygame.draw.circle(surface, accent, (hx + int(dx * s), hy), int(3 * s))
            return

        visor_rect = pygame.Rect(0, 0, int(50 * s), int(20 * s))
        visor_rect.center = (hx, hy)
        pygame.draw.rect(surface, (16, 22, 42), visor_rect, border_radius=6)
        eye_col = NEON_GREEN if match_pct >= 85.0 else NEON_CYAN
        pygame.draw.circle(surface, eye_col, (hx - int(12 * s), hy), int(5 * s))
        pygame.draw.circle(surface, eye_col, (hx + int(12 * s), hy), int(5 * s))

    def _draw_limb(
        self,
        surface: pygame.Surface,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        p3: Tuple[float, float],
        s: float,
        accent: Tuple[int, int, int],
        is_leg: bool,
    ) -> None:
        w = int((13 if is_leg else 10) * s)
        pygame.draw.line(surface, (70, 86, 130), p1, p2, w)
        pygame.draw.line(surface, (90, 108, 158), p2, p3, max(4, w - 2))
        pygame.draw.circle(surface, accent, (int(p1[0]), int(p1[1])), int(6 * s))
        pygame.draw.circle(surface, TEXT_WHITE, (int(p2[0]), int(p2[1])), int(5 * s))
        end_r = int((10 if is_leg else 9) * s)
        pygame.draw.circle(surface, NEON_PINK, (int(p3[0]), int(p3[1])), end_r)
        pygame.draw.circle(surface, TEXT_WHITE, (int(p3[0]), int(p3[1])), end_r, 2)

    def _draw_open_palm_cue(
        self, surface: pygame.Surface, pt: Tuple[float, float], s: float
    ) -> None:
        pulse = int((16 + 4 * math.sin(self._time * 8.0)) * s)
        pygame.draw.circle(surface, NEON_YELLOW, (int(pt[0]), int(pt[1])), pulse, 2)
        for angle in (-55, -25, 0, 25, 55):
            rad = math.radians(angle)
            tip = (
                int(pt[0] + math.sin(rad) * 20 * s),
                int(pt[1] - math.cos(rad) * 20 * s),
            )
            pygame.draw.line(surface, NEON_YELLOW, (int(pt[0]), int(pt[1])), tip, 2)

    def _draw_pinch_cue(
        self, surface: pygame.Surface, pt: Tuple[float, float], s: float
    ) -> None:
        cx, cy = int(pt[0]), int(pt[1])
        for angle in range(0, 360, 45):
            rad = math.radians(angle + self._time * 90.0)
            p_in = (int(cx + math.cos(rad) * 10 * s), int(cy + math.sin(rad) * 10 * s))
            p_out = (int(cx + math.cos(rad) * 22 * s), int(cy + math.sin(rad) * 22 * s))
            pygame.draw.line(surface, NEON_YELLOW, p_in, p_out, 2)
