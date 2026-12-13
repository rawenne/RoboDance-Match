"""Game loop, screens and HUD (Pygame)."""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

import pygame

from audio import SoundEffects
from gesture_recognition import GestureState
from levels import LEVELS, MOVE_DISPLAY_INFO, LevelConfig, build_level_sequence
from player import ParticleSystem, RobotDancer
from score import ScoreManager
from settings import (
    BG_DARK,
    BG_PANEL,
    GAME_FPS,
    GAME_TITLE,
    GOOD_MATCH_PERCENT,
    NEON_CYAN,
    NEON_GREEN,
    NEON_ORANGE,
    NEON_PINK,
    NEON_RED,
    NEON_YELLOW,
    TEXT_MUTED,
    TEXT_WHITE,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
)


HOME_MUSIC_BPM = 104  # Level N plays at 104 + 8*N BPM


class RoboDanceGame:
    """Main Pygame state machine for Home, Playing, Level Intro, Victory, and Game Over."""

    def __init__(self, webcam_mode: bool = False) -> None:
        pygame.mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=512)
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption(GAME_TITLE)
        self.clock = pygame.time.Clock()
        self.webcam_mode = webcam_mode

        self.font_title = pygame.font.SysFont("segoeui", 54, bold=True)
        self.font_h1 = pygame.font.SysFont("segoeui", 36, bold=True)
        self.font_h2 = pygame.font.SysFont("segoeui", 26, bold=True)
        self.font_body = pygame.font.SysFont("segoeui", 20)
        self.font_small = pygame.font.SysFont("segoeui", 16)

        self.sfx = SoundEffects()
        self.sfx.play_music(HOME_MUSIC_BPM)
        self._spin_cue_key: Tuple[int, int] = (-1, -1)
        self.score_mgr = ScoreManager()
        self.particles = ParticleSystem()

        self.robot = RobotDancer(center_x=340, floor_y=555, scale=1.18)
        self.home_robot = RobotDancer(center_x=895, floor_y=595, scale=0.98)

        self.state = "HOME"  # HOME, LEVEL_INTRO, PLAYING, VICTORY, GAME_OVER
        self.level_index = 0
        self.sequence: List[str] = []
        self.move_index = 0
        self.move_timer = 0.0
        self.hold_timer = 0.0
        self.intro_timer = 0.0
        self.bg_time = 0.0

        # Background ambient stars
        self.stars = [
            (random.randint(0, WINDOW_WIDTH), random.randint(0, 420), random.uniform(0.5, 2.2))
            for _ in range(70)
        ]

        # Keyboard test mode (no webcam)
        self._kb_match_override: Optional[float] = None
        self._kb_start_pressed = False

    @property
    def current_level(self) -> LevelConfig:
        return LEVELS[self.level_index]

    @property
    def current_move(self) -> str:
        if not self.sequence or self.move_index >= len(self.sequence):
            return "NEUTRAL"
        return self.sequence[self.move_index]

    def start_new_game(self) -> None:
        self.score_mgr.reset()
        self.level_index = 0
        self._begin_level(0)

    def _begin_level(self, idx: int) -> None:
        self.level_index = idx
        lvl = self.current_level
        self.sequence = build_level_sequence(lvl)
        self.move_index = 0
        self.move_timer = lvl.time_per_move
        self.hold_timer = 0.0
        self.intro_timer = 2.6
        self.state = "LEVEL_INTRO"
        self.robot.set_pose("NEUTRAL")
        self.sfx.play("level")
        self.sfx.play_music(HOME_MUSIC_BPM + 8 * lvl.number)  # faster every level

    def _advance_move(self) -> None:
        self.move_index += 1
        self.hold_timer = 0.0
        if self.move_index >= len(self.sequence):
            if self.level_index + 1 < len(LEVELS):
                self._begin_level(self.level_index + 1)
            else:
                self.state = "VICTORY"
                self.sfx.play("level")
                self.particles.emit_burst(340, 280, NEON_YELLOW, count=45)
        else:
            lvl = self.current_level
            self.move_timer = lvl.time_per_move
            self.robot.set_pose(self.current_move)

    def handle_events(self) -> bool:
        """Process Pygame window & keyboard events. Return False to quit."""
        self._kb_match_override = None
        self._kb_start_pressed = False

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                if event.key == pygame.K_s:
                    self.sfx.toggle_mute()
                    continue
                if event.key in (pygame.K_RETURN, pygame.K_SPACE):
                    if self.state in ("HOME", "VICTORY", "GAME_OVER"):
                        self._kb_start_pressed = True
                    elif self.state == "PLAYING" and not self.webcam_mode:
                        self._kb_match_override = 96.0
                elif not self.webcam_mode and self.state == "PLAYING":
                    if event.key == pygame.K_g:
                        self._kb_match_override = 72.0
                        self.move_timer = 0.0
                    elif event.key == pygame.K_m:
                        self._kb_match_override = 10.0
                        self.move_timer = 0.0
                    elif event.key == pygame.K_1:
                        self._begin_level(0)
                    elif event.key == pygame.K_2:
                        self._begin_level(1)
                    elif event.key == pygame.K_3:
                        self._begin_level(2)
                    elif event.key == pygame.K_4:
                        self._begin_level(3)

        return True

    def update(self, dt: float, gesture: Optional[GestureState] = None) -> None:
        """Advance game timers, robot animations, and gesture scoring."""
        self.bg_time += dt
        self.particles.update(dt)
        self.score_mgr.update(dt)

        open_palm_triggered = (
            gesture is not None and "OPEN_PALM" in gesture.triggered_actions
        )

        if self.state == "HOME":
            demo_moves = ("ARMS_UP", "T_POSE", "LEAN_LEFT", "LEAN_RIGHT", "DOUBLE_PALM")
            demo_idx = int(self.bg_time / 1.8) % len(demo_moves)
            self.home_robot.set_pose(demo_moves[demo_idx])
            self.home_robot.update(dt)
            if open_palm_triggered or self._kb_start_pressed:
                self.start_new_game()
            return

        if self.state in ("VICTORY", "GAME_OVER"):
            self.robot.set_pose("ARMS_UP" if self.state == "VICTORY" else "LEAN_LEFT")
            self.robot.update(dt)
            if open_palm_triggered or self._kb_start_pressed:
                self.start_new_game()
            return

        if self.state == "LEVEL_INTRO":
            self.intro_timer -= dt
            self.robot.update(dt)
            if self.intro_timer <= 0:
                self.state = "PLAYING"
                self.robot.set_pose(self.current_move)
            return

        # PLAYING state
        lvl = self.current_level
        target = self.current_move
        self.robot.set_pose(target)
        self.robot.update(dt)

        if self._kb_match_override is not None:
            match_pct = self._kb_match_override
        elif gesture is not None:
            match_pct = gesture.move_scores.get(target, 0.0)
        else:
            match_pct = 0.0

        # Auto-advance when held >= pass_threshold
        if match_pct >= lvl.pass_threshold:
            step = dt if self._kb_match_override is None else lvl.hold_seconds
            self.hold_timer += step
            if self.hold_timer >= lvl.hold_seconds:
                self.score_mgr.register_perfect(340, 220)
                self.robot.trigger_glow(NEON_GREEN)
                self.particles.emit_burst(340, 320, NEON_GREEN, count=26)
                self.sfx.play("perfect")
                self._advance_move()
                return
        else:
            self.hold_timer = max(0.0, self.hold_timer - dt * 1.5)

        # Whoosh once per TURN_AROUND move when the player's back is detected
        move_key = (self.level_index, self.move_index)
        if target == "TURN_AROUND" and match_pct >= 45.0 and self._spin_cue_key != move_key:
            self._spin_cue_key = move_key
            self.sfx.play("spin")

        prev_timer = self.move_timer
        self.move_timer -= dt
        # Countdown ticks on the last 3 seconds
        if 0.0 < self.move_timer and math.ceil(self.move_timer) < math.ceil(prev_timer) and math.ceil(self.move_timer) <= 3:
            self.sfx.play("tick")
        if self.move_timer <= 0:
            if match_pct >= GOOD_MATCH_PERCENT:
                self.score_mgr.register_good(340, 220)
                self.robot.trigger_glow(NEON_YELLOW)
                self.particles.emit_burst(340, 320, NEON_YELLOW, count=16)
                self.sfx.play("good")
            else:
                self.score_mgr.register_miss(340, 220)
                self.robot.trigger_glow(NEON_RED)
                self.sfx.play("miss")
                if self.score_mgr.is_game_over:
                    self.state = "GAME_OVER"
                    self.sfx.stop_music()
                    self.sfx.play("game_over")
                    return
            self._advance_move()

    def render(
        self,
        gesture: Optional[GestureState] = None,
        webcam_surface: Optional[pygame.Surface] = None,
        camera_status: str = "",
    ) -> None:
        """Draw the active screen and flip the Pygame display."""
        self._draw_background()

        if self.state == "HOME":
            self._draw_home(gesture, webcam_surface, camera_status)
        elif self.state == "LEVEL_INTRO":
            self._draw_playing(gesture, webcam_surface, camera_status)
            self._draw_level_intro_overlay()
        elif self.state == "PLAYING":
            self._draw_playing(gesture, webcam_surface, camera_status)
        elif self.state == "VICTORY":
            self._draw_end_screen(victory=True, gesture=gesture)
        elif self.state == "GAME_OVER":
            self._draw_end_screen(victory=False, gesture=gesture)

        self.particles.draw(self.screen)
        sound_label = "SOUND: OFF  [S]" if self.sfx.muted else "SOUND: ON  [S]"
        sound_surf = self.font_small.render(sound_label, True, TEXT_MUTED)
        self.screen.blit(
            sound_surf,
            sound_surf.get_rect(bottomright=(WINDOW_WIDTH - 14, WINDOW_HEIGHT - 8)),
        )
        pygame.display.flip()

    def _draw_background(self) -> None:
        self.screen.fill(BG_DARK)

        # Twinkling stars
        for sx, sy, sr in self.stars:
            glow = int(130 + 90 * math.sin(self.bg_time * 2.0 + sx))
            pygame.draw.circle(self.screen, (glow, glow, 255), (sx, sy), int(sr))

        # Perspective neon dance floor grid
        horizon_y = 485
        pygame.draw.line(self.screen, NEON_PINK, (0, horizon_y), (WINDOW_WIDTH, horizon_y), 2)
        for i in range(-8, 9):
            top_x = WINDOW_WIDTH // 2 + i * 75
            bot_x = WINDOW_WIDTH // 2 + i * 195
            pygame.draw.line(self.screen, (42, 46, 92), (top_x, horizon_y), (bot_x, WINDOW_HEIGHT), 1)
        for row in range(1, 6):
            y = horizon_y + int((row / 5.0) ** 1.5 * (WINDOW_HEIGHT - horizon_y))
            pygame.draw.line(self.screen, (42, 46, 92), (0, y), (WINDOW_WIDTH, y), 1)

    def _draw_home(
        self,
        gesture: Optional[GestureState],
        webcam_surface: Optional[pygame.Surface],
        camera_status: str,
    ) -> None:
        title = self.font_title.render("ROBODANCE MATCH", True, NEON_CYAN)
        self.screen.blit(title, (56, 48))
        sub = self.font_body.render(
            "Mirror the Robot's upper-body, hand, and leg moves via webcam!",
            True,
            TEXT_WHITE,
        )
        self.screen.blit(sub, (58, 114))

        # Instructions card
        card = pygame.Rect(56, 165, 610, 325)
        pygame.draw.rect(self.screen, BG_PANEL, card, border_radius=16)
        pygame.draw.rect(self.screen, NEON_CYAN, card, 2, border_radius=16)

        lines = [
            ("HOW TO PLAY", NEON_YELLOW, self.font_h2),
            ("1. Watch the Robot Dancer and copy its pose before time runs out.", TEXT_WHITE, self.font_body),
            ("2. Hold >= 85% match briefly to score PERFECT! and auto-advance.", TEXT_WHITE, self.font_body),
            ("3. Complete 4 Levels (Leg Moves at Level 3, Spins at Level 4!).", TEXT_WHITE, self.font_body),
            ("", TEXT_WHITE, self.font_small),
            ("GESTURE CONTROLS (MediaPipe Hands + Pose)", NEON_PINK, self.font_h2),
            ("• Open Palm: Start / Play Again", TEXT_MUTED, self.font_body),
            ("• Body Lean, Arms Up, T-Pose, Single Arm, Knee Up, Wide Stance", TEXT_MUTED, self.font_body),
            ("• Double Palm, Pinch Snap & Turn Around (Level 4)", TEXT_MUTED, self.font_body),
        ]
        y = card.y + 20
        for txt, col, font in lines:
            if txt:
                surf = font.render(txt, True, col)
                self.screen.blit(surf, (card.x + 22, y))
            y += 32

        # Start button
        pulse = 0.5 + 0.5 * math.sin(self.bg_time * 4.5)
        btn_col = (
            int(25 + 30 * pulse),
            int(175 + 60 * pulse),
            int(120 + 40 * pulse),
        )
        start_rect = pygame.Rect(56, 520, 610, 76)
        pygame.draw.rect(self.screen, (20, 50, 52), start_rect, border_radius=14)
        pygame.draw.rect(self.screen, btn_col, start_rect, 3, border_radius=14)

        prompt_txt = (
            "SHOW OPEN PALM TO START!"
            if self.webcam_mode
            else "PRESS SPACE / ENTER TO START (Preview Mode)"
        )
        btn_surf = self.font_h2.render(prompt_txt, True, NEON_GREEN)
        self.screen.blit(btn_surf, btn_surf.get_rect(center=start_rect.center))

        if gesture is not None:
            g_surf = self.font_small.render(
                f"Detected right now: {gesture.primary_label}", True, NEON_YELLOW
            )
            self.screen.blit(g_surf, (62, 610))
        elif camera_status:
            c_surf = self.font_small.render(camera_status, True, NEON_ORANGE)
            self.screen.blit(c_surf, (62, 610))

        self.home_robot.draw(self.screen, match_pct=90.0)
        if webcam_surface is not None:
            pip_rect = pygame.Rect(735, 40, 320, 220)
            scaled = pygame.transform.smoothscale(webcam_surface, pip_rect.size)
            self.screen.blit(scaled, pip_rect)
            pygame.draw.rect(self.screen, NEON_CYAN, pip_rect, 2, border_radius=8)

    def _draw_playing(
        self,
        gesture: Optional[GestureState],
        webcam_surface: Optional[pygame.Surface],
        camera_status: str,
    ) -> None:
        lvl = self.current_level
        target = self.current_move

        if self._kb_match_override is not None:
            match_pct = self._kb_match_override
        elif gesture is not None:
            match_pct = gesture.move_scores.get(target, 0.0)
        else:
            match_pct = 0.0

        # Top HUD Bar
        top_bar = pygame.Rect(24, 16, WINDOW_WIDTH - 48, 66)
        pygame.draw.rect(self.screen, BG_PANEL, top_bar, border_radius=12)
        pygame.draw.rect(self.screen, NEON_CYAN, top_bar, 2, border_radius=12)

        lvl_txt = self.font_h2.render(
            f"{lvl.name}   •   Move {min(self.move_index + 1, len(self.sequence))}/{len(self.sequence)}",
            True,
            NEON_CYAN,
        )
        self.screen.blit(lvl_txt, (44, 32))

        score_txt = self.font_h2.render(
            f"SCORE: {self.score_mgr.score}   |   COMBO: x{self.score_mgr.combo}",
            True,
            NEON_YELLOW,
        )
        self.screen.blit(score_txt, (560, 32))

        # Lives indicators (5 batteries/hearts)
        for i in range(self.score_mgr.starting_lives):
            col = NEON_PINK if i < self.score_mgr.lives else (55, 58, 82)
            pygame.draw.circle(self.screen, col, (955 + i * 26, 49), 9)

        # Target Move Banner above Robot
        move_title, move_desc = MOVE_DISPLAY_INFO.get(target, (target, ""))
        m_title_surf = self.font_h1.render(move_title, True, NEON_YELLOW)
        self.screen.blit(m_title_surf, m_title_surf.get_rect(center=(340, 128)))
        m_desc_surf = self.font_body.render(move_desc, True, TEXT_WHITE)
        self.screen.blit(m_desc_surf, m_desc_surf.get_rect(center=(340, 166)))

        # Draw animated Robot Dancer
        self.robot.draw(self.screen, match_pct=match_pct)

        # Floating Perfect/Good/Miss popups
        for pop in self.score_mgr.popups:
            p_surf = self.font_h1.render(pop.text, True, pop.color)
            self.screen.blit(p_surf, p_surf.get_rect(center=(int(pop.x), int(pop.y))))

        # Match % Meter & Timer under Robot
        self._draw_progress_bar(
            x=90,
            y=585,
            w=500,
            h=26,
            ratio=match_pct / 100.0,
            label=f"POSE MATCH: {match_pct:.0f}% (Hold {lvl.pass_threshold:.0f}%+)",
            fill_col=NEON_GREEN if match_pct >= lvl.pass_threshold else NEON_CYAN,
            marker_ratio=lvl.pass_threshold / 100.0,
        )
        time_ratio = max(0.0, self.move_timer / max(lvl.time_per_move, 0.1))
        self._draw_progress_bar(
            x=90,
            y=632,
            w=500,
            h=16,
            ratio=time_ratio,
            label=f"TIME LEFT: {max(0.0, self.move_timer):.1f}s",
            fill_col=NEON_PINK if time_ratio > 0.3 else NEON_RED,
        )

        # Right Side Panel: Webcam Feed + Detected Gesture Feedback
        panel = pygame.Rect(655, 102, 435, 560)
        pygame.draw.rect(self.screen, BG_PANEL, panel, border_radius=16)
        pygame.draw.rect(self.screen, NEON_PINK, panel, 2, border_radius=16)

        cam_box = pygame.Rect(panel.x + 18, panel.y + 18, 399, 290)
        if webcam_surface is not None:
            scaled = pygame.transform.smoothscale(webcam_surface, cam_box.size)
            self.screen.blit(scaled, cam_box)
        else:
            pygame.draw.rect(self.screen, (16, 18, 34), cam_box, border_radius=10)
            msg = (
                camera_status
                or "KEYBOARD TEST MODE"
            )
            msg_surf = self.font_body.render(msg, True, NEON_YELLOW)
            self.screen.blit(msg_surf, msg_surf.get_rect(center=cam_box.center))
            if not self.webcam_mode:
                hint_surf = self.font_small.render(
                    "SPACE = Match 96% | G = Good | M = Miss | 1-4 = Level",
                    True,
                    TEXT_MUTED,
                )
                self.screen.blit(
                    hint_surf,
                    hint_surf.get_rect(center=(cam_box.centerx, cam_box.centery + 34)),
                )
        pygame.draw.rect(self.screen, NEON_CYAN, cam_box, 2, border_radius=10)

        # Detected gesture & stats inside right panel
        det_label = gesture.primary_label if gesture is not None else "KEYBOARD TEST"
        det_col = NEON_GREEN if det_label != "NEUTRAL" else TEXT_MUTED
        self.screen.blit(
            self.font_small.render("DETECTED GESTURE / POSE:", True, TEXT_MUTED),
            (panel.x + 22, cam_box.bottom + 18),
        )
        self.screen.blit(
            self.font_h2.render(det_label, True, det_col),
            (panel.x + 22, cam_box.bottom + 42),
        )

        if lvl.requires_full_body and gesture is not None and not gesture.lower_body_visible:
            warn = self.font_body.render(
                "Step back: legs need to be visible!", True, NEON_ORANGE
            )
            self.screen.blit(warn, (panel.x + 22, cam_box.bottom + 84))

        stats_y = cam_box.bottom + 124
        for stat_line, col in (
            (f"Perfect Moves: {self.score_mgr.perfect_count}", NEON_GREEN),
            (f"Good Moves:    {self.score_mgr.good_count}", NEON_YELLOW),
            (f"Missed Moves:  {self.score_mgr.miss_count}", NEON_RED),
            (f"Accuracy:      {self.score_mgr.accuracy_percent:.1f}%", NEON_CYAN),
        ):
            self.screen.blit(
                self.font_body.render(stat_line, True, col),
                (panel.x + 22, stats_y),
            )
            stats_y += 28

    def _draw_progress_bar(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        ratio: float,
        label: str,
        fill_col: Tuple[int, int, int],
        marker_ratio: Optional[float] = None,
    ) -> None:
        clamped = max(0.0, min(1.0, ratio))
        lbl = self.font_small.render(label, True, TEXT_WHITE)
        self.screen.blit(lbl, (x, y - 22))
        pygame.draw.rect(self.screen, (36, 40, 68), (x, y, w, h), border_radius=6)
        if clamped > 0:
            pygame.draw.rect(
                self.screen, fill_col, (x, y, max(6, int(w * clamped)), h), border_radius=6
            )
        if marker_ratio is not None:
            mx = x + int(w * marker_ratio)
            pygame.draw.line(self.screen, TEXT_WHITE, (mx, y - 3), (mx, y + h + 3), 2)
        pygame.draw.rect(self.screen, (160, 175, 210), (x, y, w, h), 1, border_radius=6)

    def _draw_level_intro_overlay(self) -> None:
        overlay = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        overlay.fill((10, 12, 24, 185))
        self.screen.blit(overlay, (0, 0))

        lvl = self.current_level
        box = pygame.Rect(0, 0, 740, 210)
        box.center = (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2)
        pygame.draw.rect(self.screen, BG_PANEL, box, border_radius=18)
        pygame.draw.rect(self.screen, NEON_CYAN, box, 3, border_radius=18)

        t1 = self.font_title.render(lvl.name, True, NEON_YELLOW)
        t2 = self.font_body.render(lvl.subtitle, True, TEXT_WHITE)
        t3 = self.font_h2.render("GET READY!", True, NEON_GREEN)
        self.screen.blit(t1, t1.get_rect(center=(box.centerx, box.y + 62)))
        self.screen.blit(t2, t2.get_rect(center=(box.centerx, box.y + 118)))
        self.screen.blit(t3, t3.get_rect(center=(box.centerx, box.y + 166)))

    def _draw_end_screen(
        self, victory: bool, gesture: Optional[GestureState]
    ) -> None:
        title_txt = "VICTORY! DANCE CHAMPION!" if victory else "GAME OVER"
        title_col = NEON_GREEN if victory else NEON_RED

        t_surf = self.font_title.render(title_txt, True, title_col)
        self.screen.blit(t_surf, t_surf.get_rect(center=(WINDOW_WIDTH // 2, 105)))

        card = pygame.Rect(0, 0, 620, 310)
        card.center = (WINDOW_WIDTH // 2, 330)
        pygame.draw.rect(self.screen, BG_PANEL, card, border_radius=18)
        pygame.draw.rect(self.screen, title_col, card, 3, border_radius=18)

        summary = [
            (f"Final Score:  {self.score_mgr.score}", NEON_YELLOW, self.font_h1),
            (f"Level Reached: {self.current_level.number} / {len(LEVELS)}", TEXT_WHITE, self.font_h2),
            (f"Accuracy:      {self.score_mgr.accuracy_percent:.1f}%", NEON_CYAN, self.font_h2),
            (f"Max Combo:     x{self.score_mgr.max_combo}", NEON_PINK, self.font_h2),
            (
                f"Perfect: {self.score_mgr.perfect_count}   |   Good: {self.score_mgr.good_count}   |   Miss: {self.score_mgr.miss_count}",
                TEXT_MUTED,
                self.font_body,
            ),
        ]
        y = card.y + 38
        for txt, col, font in summary:
            s = font.render(txt, True, col)
            self.screen.blit(s, s.get_rect(center=(card.centerx, y)))
            y += 52

        restart_txt = (
            "SHOW OPEN PALM TO PLAY AGAIN!"
            if self.webcam_mode
            else "PRESS SPACE / ENTER TO PLAY AGAIN (ESC TO QUIT)"
        )
        r_surf = self.font_h2.render(restart_txt, True, NEON_GREEN)
        self.screen.blit(r_surf, r_surf.get_rect(center=(WINDOW_WIDTH // 2, 555)))

        if gesture is not None:
            g_surf = self.font_small.render(
                f"Detected: {gesture.primary_label}", True, NEON_YELLOW
            )
            self.screen.blit(g_surf, g_surf.get_rect(center=(WINDOW_WIDTH // 2, 595)))

    def tick(self) -> float:
        return self.clock.tick(GAME_FPS) / 1000.0

    def close(self) -> None:
        pygame.quit()
