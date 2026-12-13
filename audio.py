"""Sound effects and background music, generated with NumPy (no audio files)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import pygame

# A-minor synthwave loop: Am - F - C - G (one chord per bar, 4 bars)
_PROGRESSION = ((45, (0, 3, 7, 12)), (41, (0, 4, 7, 12)), (48, (0, 4, 7, 12)), (43, (0, 4, 7, 12)))
_ARP_PATTERN = (0, 1, 2, 3, 2, 1, 2, 3, 0, 2, 1, 3, 2, 3, 1, 2)

MUSIC_VOLUME = 0.32
SFX_VOLUME = 0.9


def _midi_hz(note: float) -> float:
    return 440.0 * 2.0 ** ((note - 69) / 12.0)


class SoundEffects:
    """Arcade chimes + per-level background music, all generated in code."""

    def __init__(self) -> None:
        self.enabled = False
        self.muted = False
        self.sr = 44100
        self.channels = 2
        self._sounds: Dict[str, pygame.mixer.Sound] = {}
        self._music_cache: Dict[int, pygame.mixer.Sound] = {}
        self._music_channel: Optional[pygame.mixer.Channel] = None
        self._music_bpm: Optional[int] = None
        self._rng = np.random.default_rng(7)

        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
            self.sr, _, self.channels = pygame.mixer.get_init()
            pygame.mixer.set_num_channels(16)
            pygame.mixer.set_reserved(1)
            self._music_channel = pygame.mixer.Channel(0)

            self._sounds["perfect"] = self._tones([523.25, 659.25, 783.99], 0.08)
            self._sounds["good"] = self._tones([440.0, 554.37], 0.08)
            self._sounds["miss"] = self._tones([220.0, 165.0], 0.11, wave="square")
            self._sounds["level"] = self._tones([523.25, 659.25, 783.99, 1046.5], 0.09)
            self._sounds["tick"] = self._tones([1318.5], 0.05, amp=0.22)
            self._sounds["spin"] = self._whoosh(0.42)
            self._sounds["game_over"] = self._tones(
                [392.0, 329.63, 261.63, 196.0], 0.17, wave="triangle", amp=0.34
            )
            for snd in self._sounds.values():
                snd.set_volume(SFX_VOLUME)
            self.enabled = True
        except Exception as exc:  # No audio device: the game still runs silently
            print(f"[Audio] Sound disabled: {exc}")
            self.enabled = False

    # ------------------------------------------------------------------ public API
    def play(self, name: str) -> None:
        if self.enabled and not self.muted and name in self._sounds:
            self._sounds[name].play()

    def play_music(self, bpm: int) -> None:
        """Start (or switch to) the looping background track at the given tempo."""
        if not self.enabled or self._music_channel is None:
            return
        if self._music_bpm == bpm and self._music_channel.get_busy():
            return
        if bpm not in self._music_cache:
            self._music_cache[bpm] = self._to_sound(self._build_music(bpm))
        self._music_bpm = bpm
        self._music_channel.play(self._music_cache[bpm], loops=-1, fade_ms=500)
        self._music_channel.set_volume(0.0 if self.muted else MUSIC_VOLUME)

    def stop_music(self, fade_ms: int = 700) -> None:
        if self.enabled and self._music_channel is not None:
            self._music_channel.fadeout(fade_ms)
            self._music_bpm = None

    def toggle_mute(self) -> bool:
        """Mute/unmute everything. Returns True when sound is now ON."""
        self.muted = not self.muted
        if self.enabled and self._music_channel is not None:
            self._music_channel.set_volume(0.0 if self.muted else MUSIC_VOLUME)
        return not self.muted

    # ------------------------------------------------------------------ synthesis
    def _to_sound(self, mono: np.ndarray) -> pygame.mixer.Sound:
        pcm = (np.clip(mono, -1.0, 1.0) * 32767).astype(np.int16)
        if self.channels > 1:
            pcm = np.repeat(pcm[:, None], self.channels, axis=1)
        return pygame.sndarray.make_sound(np.ascontiguousarray(pcm))

    def _osc(self, freq: float, t: np.ndarray, wave: str) -> np.ndarray:
        phase = 2.0 * math.pi * freq * t
        if wave == "square":
            return np.tanh(3.0 * np.sin(phase))
        if wave == "triangle":
            return (2.0 / math.pi) * np.arcsin(np.sin(phase))
        return np.sin(phase)

    def _tones(
        self, freqs: List[float], note_sec: float, wave: str = "sine", amp: float = 0.28
    ) -> pygame.mixer.Sound:
        t = np.arange(int(self.sr * note_sec)) / self.sr
        env = np.exp(-5.0 * t / note_sec)
        chunks = [amp * self._osc(f, t, wave) * env for f in freqs]
        return self._to_sound(np.concatenate(chunks))

    def _whoosh(self, dur: float) -> pygame.mixer.Sound:
        """Rising sweep + air noise, played when the player shows their back."""
        t = np.arange(int(self.sr * dur)) / self.sr
        freq = 260.0 + 900.0 * (t / dur) ** 1.6
        phase = 2.0 * math.pi * np.cumsum(freq) / self.sr
        noise = self._rng.uniform(-1.0, 1.0, t.size)
        env = np.sin(math.pi * t / dur) ** 1.5
        return self._to_sound((0.22 * np.sin(phase) + 0.10 * noise) * env)

    def _build_music(self, bpm: int) -> np.ndarray:
        """4-bar seamless loop: kick, clap, hi-hats, bass, arpeggio and pad."""
        sr = self.sr
        step = 60.0 / bpm / 4.0  # one 16th note
        n = int(round(64 * step * sr))
        out = np.zeros(n, dtype=np.float64)

        def place(sig: np.ndarray, start_sec: float) -> None:
            i = int(start_sec * sr) % n
            first = min(sig.size, n - i)
            out[i:i + first] += sig[:first]
            if first < sig.size:  # wrap the tail to the loop start (seamless loop)
                out[:sig.size - first] += sig[first:]

        def times(sec: float) -> np.ndarray:
            return np.arange(int(sec * sr)) / sr

        # Drums
        tk = times(0.22)
        kick = np.sin(2 * math.pi * np.cumsum(45 + 105 * np.exp(-tk * 30)) / sr)
        kick *= np.exp(-tk * 14) * 0.9
        ts = times(0.16)
        clap = (0.55 * self._rng.uniform(-1, 1, ts.size) + 0.35 * np.sin(2 * math.pi * 190 * ts))
        clap *= np.exp(-ts * 28) * 0.42
        th = times(0.05)
        hat = np.diff(self._rng.uniform(-1, 1, th.size + 1)) * np.exp(-th * 90)

        for s in range(64):
            t0 = s * step
            if s % 4 == 0:
                place(kick, t0)
            if s % 8 == 4:
                place(clap, t0)
            if s % 4 == 2:
                place(hat * 0.16, t0)
            elif s % 2 == 1:
                place(hat * 0.06, t0)

        # Bass (8th notes, octave bounce) + arpeggio (16ths) + soft pad
        for bar, (root, chord) in enumerate(_PROGRESSION):
            bar_start = bar * 16 * step

            tp = times(16 * step)
            pad_env = np.minimum(1.0, tp / 0.4) * np.minimum(1.0, (tp[-1] - tp) / 0.3 + 1e-3)
            pad = sum(np.sin(2 * math.pi * _midi_hz(root + 24 + iv) * tp) for iv in chord[:3])
            place(pad * pad_env * 0.035, bar_start)

            tb = times(step * 1.8)
            for eighth in range(8):
                note = root + (12 if eighth % 2 else 0)
                bass = self._osc(_midi_hz(note), tb, "square") * np.exp(-tb * 7) * 0.30
                place(bass, bar_start + eighth * 2 * step)

            ta = times(step * 0.95)
            for i in range(16):
                note = root + 24 + chord[_ARP_PATTERN[i]]
                arp = self._osc(_midi_hz(note), ta, "triangle") * np.exp(-ta * 16) * 0.13
                place(arp, bar_start + i * step)

        peak = float(np.max(np.abs(out))) or 1.0
        return out / peak * 0.85
