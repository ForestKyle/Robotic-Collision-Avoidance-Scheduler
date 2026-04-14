"""
Headless camera module for TUI mode.

Provides camera frame capture without Qt/GUI dependencies.
Uses picamera2 directly with a background capture thread.
"""

import threading
import time
from typing import Optional, Tuple

import numpy as np


class HeadlessCamera:
    """
    Qt-free camera module for headless/TUI operation.

    Features:
    - Background thread for continuous frame capture
    - Configurable resolution and frame rate
    - Thread-safe frame buffer with timestamp
    - Sleep/wake methods for power saving
    """

    def __init__(
        self,
        width: int = 320,
        height: int = 240,
        target_fps: float = 10.0
    ):
        """
        Initialize headless camera.

        Args:
            width: Frame width in pixels
            height: Frame height in pixels
            target_fps: Target frame rate for capture
        """
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self.frame_interval = 1.0 / target_fps

        self._picam = None
        self._running = False
        self._sleeping = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # Frame buffer
        self._frame: Optional[np.ndarray] = None
        self._frame_timestamp: float = 0.0
        self._frame_count: int = 0

    def start(self) -> bool:
        """
        Start camera capture.

        Returns:
            True if started successfully, False otherwise
        """
        if self._running:
            return True

        try:
            from picamera2 import Picamera2

            self._picam = Picamera2()
            config = self._picam.create_preview_configuration(
                main={"size": (self.width, self.height), "format": "RGB888"}
            )
            self._picam.configure(config)
            self._picam.start()

            self._running = True
            self._sleeping = False
            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()

            return True

        except Exception as e:
            print(f"Failed to start camera: {e}")
            self._picam = None
            return False

    def _capture_loop(self):
        """Background thread for frame capture."""
        while self._running:
            if self._sleeping:
                time.sleep(0.1)
                continue

            try:
                start_time = time.time()

                # Capture frame
                frame = self._picam.capture_array()

                # Store in buffer with lock
                with self._lock:
                    self._frame = frame
                    self._frame_timestamp = time.time()
                    self._frame_count += 1

                # Maintain target frame rate
                elapsed = time.time() - start_time
                sleep_time = self.frame_interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

            except Exception:
                time.sleep(0.1)

    def get_frame(self) -> Tuple[Optional[np.ndarray], float]:
        """
        Get the latest captured frame.

        Returns:
            Tuple of (frame, timestamp) or (None, 0.0) if no frame
        """
        with self._lock:
            if self._frame is not None:
                return self._frame.copy(), self._frame_timestamp
            return None, 0.0

    def get_frame_no_copy(self) -> Tuple[Optional[np.ndarray], float]:
        """
        Get frame without copying (faster but not thread-safe for modification).

        Returns:
            Tuple of (frame, timestamp) or (None, 0.0) if no frame
        """
        with self._lock:
            return self._frame, self._frame_timestamp

    @property
    def frame_count(self) -> int:
        """Get total number of frames captured."""
        return self._frame_count

    @property
    def is_running(self) -> bool:
        """Check if camera is running."""
        return self._running and not self._sleeping

    @property
    def is_sleeping(self) -> bool:
        """Check if camera is in sleep mode."""
        return self._sleeping

    def sleep(self):
        """
        Put camera into low-power sleep mode.

        Stops frame capture but keeps camera initialized for fast wake.
        """
        if self._sleeping or not self._running:
            return

        self._sleeping = True
        if self._picam:
            try:
                self._picam.stop()
            except Exception:
                pass

    def wake(self):
        """
        Wake camera from sleep mode.

        Resumes frame capture.
        """
        if not self._sleeping or not self._running:
            return

        if self._picam:
            try:
                self._picam.start()
            except Exception:
                pass

        self._sleeping = False

    def set_resolution(self, width: int, height: int):
        """
        Change camera resolution.

        Note: Requires restart to take effect.

        Args:
            width: New frame width
            height: New frame height
        """
        self.width = width
        self.height = height

    def set_fps(self, fps: float):
        """
        Change target frame rate.

        Args:
            fps: New target frame rate
        """
        self.target_fps = fps
        self.frame_interval = 1.0 / fps

    def stop(self):
        """Stop camera capture and release resources."""
        self._running = False

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)

        if self._picam:
            try:
                self._picam.stop()
                self._picam.close()
            except Exception:
                pass
            self._picam = None

        with self._lock:
            self._frame = None
            self._frame_timestamp = 0.0

    def __del__(self):
        """Cleanup on deletion."""
        self.stop()


class MockCamera(HeadlessCamera):
    """
    Mock camera for testing without hardware.

    Generates synthetic frames with random noise.
    """

    def start(self) -> bool:
        """Start mock camera."""
        if self._running:
            return True

        self._running = True
        self._sleeping = False
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

        return True

    def _capture_loop(self):
        """Generate mock frames."""
        while self._running:
            if self._sleeping:
                time.sleep(0.1)
                continue

            try:
                start_time = time.time()

                # Generate random noise frame
                frame = np.random.randint(
                    0, 256,
                    (self.height, self.width, 3),
                    dtype=np.uint8
                )

                # Add a colored rectangle to make it visually interesting
                cx, cy = self.width // 2, self.height // 2
                frame[cy-20:cy+20, cx-20:cx+20] = [0, 255, 0]  # Green square

                with self._lock:
                    self._frame = frame
                    self._frame_timestamp = time.time()
                    self._frame_count += 1

                elapsed = time.time() - start_time
                sleep_time = self.frame_interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

            except Exception:
                time.sleep(0.1)

    def sleep(self):
        """Mock sleep."""
        self._sleeping = True

    def wake(self):
        """Mock wake."""
        self._sleeping = False
