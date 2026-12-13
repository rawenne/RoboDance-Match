"""Webcam capture with OpenCV, running in its own thread."""

from __future__ import annotations

import platform
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from settings import (
    CAMERA_FPS,
    CAMERA_FRAME_TIMEOUT_SEC,
    CAMERA_HEIGHT,
    CAMERA_INDEX,
    CAMERA_WIDTH,
    MIRROR_CAMERA,
)


class WebcamCapture:
    """Non-blocking OpenCV webcam reader running in a background thread."""

    def __init__(
        self,
        camera_index: int = CAMERA_INDEX,
        width: int = CAMERA_WIDTH,
        height: int = CAMERA_HEIGHT,
        target_fps: int = CAMERA_FPS,
        mirror: bool = MIRROR_CAMERA,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self.mirror = mirror

        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._running = False

        self._latest_frame: Optional[np.ndarray] = None
        self._last_frame_time: float = 0.0
        self._fps: float = 0.0
        self._consecutive_failures: int = 0
        self._error_message: str = ""

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        """Try opening the webcam across backends and verify a frame can be read."""
        backends = (
            [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY]
            if platform.system() == "Windows"
            else [cv2.CAP_ANY]
        )

        for backend in backends:
            cap = cv2.VideoCapture(self.camera_index, backend)
            if not cap.isOpened():
                cap.release()
                continue

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.target_fps)

            # Verify the camera actually streams frames (guards against busy/IR devices)
            for _ in range(5):
                ok, frame = cap.read()
                if ok and frame is not None:
                    return cap
                time.sleep(0.05)

            cap.release()

        return None

    def start(self) -> bool:
        """Open the webcam and start the background capture thread."""
        if self._running:
            return True

        cap = self._open_capture()
        if cap is None:
            self._error_message = (
                f"Could not stream from webcam index {self.camera_index}. "
                "Close any app using the camera (Windows Camera, Zoom, Discord, browser) "
                "and check your laptop's camera key/shutter."
            )
            return False

        self._cap = cap
        self._running = True
        self._error_message = ""
        self._consecutive_failures = 0

        self._thread = threading.Thread(
            target=self._capture_loop,
            name="WebcamCaptureThread",
            daemon=True,
        )
        self._thread.start()
        return True

    def _capture_loop(self) -> None:
        """Continuously grab frames without blocking the caller."""
        prev_time = time.perf_counter()

        while self._running and self._cap is not None:
            ok, frame = self._cap.read()
            now = time.perf_counter()

            if not ok or frame is None:
                with self._lock:
                    self._consecutive_failures += 1
                    self._error_message = "Temporary webcam read failure."
                # Brief pause avoids burning 100% CPU while waiting for the driver
                time.sleep(0.03)
                continue

            if self.mirror:
                frame = cv2.flip(frame, 1)

            dt = now - prev_time
            prev_time = now
            instant_fps = 1.0 / dt if dt > 0 else 0.0

            with self._lock:
                self._latest_frame = frame
                self._last_frame_time = now
                self._consecutive_failures = 0
                self._error_message = ""
                # Exponential moving average keeps the displayed FPS readable
                self._fps = (
                    instant_fps
                    if self._fps == 0.0
                    else (0.9 * self._fps + 0.1 * instant_fps)
                )

    def get_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Return (is_fresh, bgr_frame_copy) without blocking."""
        with self._lock:
            if self._latest_frame is None:
                return False, None

            age = time.perf_counter() - self._last_frame_time
            if age > CAMERA_FRAME_TIMEOUT_SEC:
                return False, None

            return True, self._latest_frame.copy()

    @property
    def fps(self) -> float:
        """Current smoothed capture frame rate."""
        with self._lock:
            return self._fps

    @property
    def error_message(self) -> str:
        """Most recent non-fatal webcam status or error message."""
        with self._lock:
            return self._error_message

    @property
    def is_running(self) -> bool:
        """Whether the capture thread is active."""
        return self._running

    @staticmethod
    def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
        """Convert an OpenCV BGR frame to RGB for MediaPipe processing."""
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def stop(self) -> None:
        """Stop the capture thread and release the webcam cleanly."""
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

        if self._cap is not None:
            self._cap.release()
            self._cap = None

        with self._lock:
            self._latest_frame = None

    def __enter__(self) -> "WebcamCapture":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
