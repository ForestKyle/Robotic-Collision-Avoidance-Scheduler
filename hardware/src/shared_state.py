"""
Shared state for inter-task communication in real-time system.

Provides thread-safe storage for vision detections, sensor data, and other
shared information between scheduler tasks.
"""

import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import numpy as np
from enum import Enum


class VisionStatus(Enum):
    """Status of vision processing task."""
    IDLE = "idle"
    PROCESSING = "processing"
    SUCCESS = "success"
    FAILED = "failed"
    NO_FRAME = "no_frame"


@dataclass
class VisionResult:
    """
    Container for vision processing results.

    Attributes:
        timestamp: Time when vision processing completed (seconds since epoch)
        object_detections: List of detected objects from ObjectDetector
        aruco_markers: List of detected ArUco markers
        depth_estimates: Dictionary mapping detection index to depth estimate
        processing_time_ms: Total processing time in milliseconds
        status: Status of vision processing
        frame_width: Width of processed frame
        frame_height: Height of processed frame
        consecutive_failures: Number of consecutive processing failures
        depth_map: Full-frame depth heatmap for visualization (RGB numpy array)
        collision_predictions: List of CollisionPrediction with threat levels and TTC
    """
    timestamp: float = 0.0
    object_detections: List[Any] = field(default_factory=list)
    aruco_markers: List[Any] = field(default_factory=list)
    depth_estimates: Dict[int, Any] = field(default_factory=dict)
    processing_time_ms: float = 0.0
    status: VisionStatus = VisionStatus.IDLE
    frame_width: int = 640
    frame_height: int = 480
    consecutive_failures: int = 0
    # Depth map heatmap for visualization (RGB image, same size as frame)
    depth_map: Optional[np.ndarray] = None
    # Collision predictions with threat levels and TTC
    collision_predictions: List[Any] = field(default_factory=list)

    def has_detections(self) -> bool:
        """Check if any objects or markers were detected."""
        return len(self.object_detections) > 0 or len(self.aruco_markers) > 0

    def get_closest_object(self) -> Optional[Any]:
        """Get closest detected object based on depth estimate."""
        if not self.object_detections:
            return None

        # Find object with minimum distance
        closest = None
        min_distance = float('inf')

        for idx, detection in enumerate(self.object_detections):
            if idx in self.depth_estimates:
                depth = self.depth_estimates[idx]
                if hasattr(depth, 'distance_m') and depth.distance_m < min_distance:
                    min_distance = depth.distance_m
                    closest = (detection, depth)

        return closest

    def get_closest_marker(self) -> Optional[Any]:
        """Get closest ArUco marker."""
        if not self.aruco_markers:
            return None

        # Markers are already sorted by distance in detector
        return self.aruco_markers[0]


@dataclass
class PerformanceStats:
    """Performance statistics for vision task."""
    total_frames: int = 0
    successful_frames: int = 0
    failed_frames: int = 0
    deadline_misses: int = 0
    consecutive_deadline_misses: int = 0
    avg_processing_time_ms: float = 0.0
    max_processing_time_ms: float = 0.0
    min_processing_time_ms: float = float('inf')
    last_update: float = 0.0

    def update(self, processing_time_ms: float, success: bool, deadline_miss: bool):
        """Update performance statistics."""
        self.total_frames += 1
        self.last_update = time.time()

        if success:
            self.successful_frames += 1
        else:
            self.failed_frames += 1

        if deadline_miss:
            self.deadline_misses += 1
            self.consecutive_deadline_misses += 1
        else:
            self.consecutive_deadline_misses = 0

        # Update timing stats
        n = self.total_frames
        self.avg_processing_time_ms = (
            (self.avg_processing_time_ms * (n - 1) + processing_time_ms) / n
        )
        self.max_processing_time_ms = max(self.max_processing_time_ms, processing_time_ms)
        self.min_processing_time_ms = min(self.min_processing_time_ms, processing_time_ms)

    def get_success_rate(self) -> float:
        """Get success rate as percentage."""
        if self.total_frames == 0:
            return 0.0
        return (self.successful_frames / self.total_frames) * 100

    def get_deadline_miss_rate(self) -> float:
        """Get deadline miss rate as percentage."""
        if self.total_frames == 0:
            return 0.0
        return (self.deadline_misses / self.total_frames) * 100


@dataclass
class PowerMetrics:
    """
    Power and performance metrics for monitoring.

    Tracks system resource usage and power-related statistics
    for display in TUI and optimization tuning.
    """
    cpu_usage_percent: float = 0.0
    frame_rate_actual: float = 0.0
    avg_frame_process_ms: float = 0.0
    led_brightness: int = 0
    motor_duty_cycle: float = 0.0
    camera_active: bool = True
    runtime_seconds: float = 0.0
    power_profile: str = "balanced"

    # Timestamps for calculation
    _start_time: float = field(default_factory=time.time)
    _last_frame_time: float = 0.0
    _frame_times: List[float] = field(default_factory=list)

    def update_frame_rate(self, processing_time_ms: float):
        """Update frame rate calculation with new frame timing."""
        now = time.time()
        if self._last_frame_time > 0:
            interval = now - self._last_frame_time
            self._frame_times.append(interval)
            # Keep last 10 samples for averaging
            if len(self._frame_times) > 10:
                self._frame_times.pop(0)
            # Calculate average FPS
            if self._frame_times:
                avg_interval = sum(self._frame_times) / len(self._frame_times)
                self.frame_rate_actual = 1.0 / avg_interval if avg_interval > 0 else 0.0
        self._last_frame_time = now
        self.avg_frame_process_ms = processing_time_ms
        self.runtime_seconds = now - self._start_time

    def estimate_battery_life_hours(
        self, battery_mah: int = 2000, voltage: float = 7.4
    ) -> float:
        """
        Estimate remaining battery life based on current power draw.

        This is a rough estimate based on typical component power consumption.

        Args:
            battery_mah: Battery capacity in mAh
            voltage: Battery voltage

        Returns:
            Estimated hours of runtime remaining
        """
        # Rough power estimates (mW)
        base_power = 500  # Pi idle
        cpu_power = self.cpu_usage_percent * 20  # ~2W at 100%
        camera_power = 250 if self.camera_active else 0
        led_power = (self.led_brightness / 255) * 100  # ~100mW at full
        motor_power = self.motor_duty_cycle * 500  # ~500mW at full

        total_power_mw = base_power + cpu_power + camera_power + led_power + motor_power

        if total_power_mw <= 0:
            return float('inf')

        battery_wh = (battery_mah / 1000) * voltage
        return battery_wh / (total_power_mw / 1000)


class SharedState:
    """
    Thread-safe shared state for real-time system.

    Provides storage and synchronization for:
    - Vision processing results
    - Performance statistics
    - Task coordination flags

    All methods are thread-safe and can be called from multiple scheduler tasks.
    """

    def __init__(self):
        """Initialize shared state."""
        self._lock = threading.Lock()

        # Vision data
        self._vision_result = VisionResult()
        self._vision_stats = PerformanceStats()

        # Power metrics
        self._power_metrics = PowerMetrics()

        # Latest camera frame (for vision processing)
        self._latest_frame = None
        self._frame_timestamp = 0.0

        # System flags
        self._vision_enabled = True
        self._emergency_stop = False

    # Vision result methods

    def update_vision_result(self, result: VisionResult):
        """
        Update vision processing result.

        Args:
            result: New vision result
        """
        with self._lock:
            self._vision_result = result

    def get_vision_result(self) -> VisionResult:
        """
        Get latest vision processing result.

        Returns:
            Copy of latest vision result
        """
        with self._lock:
            # Return a shallow copy to prevent external modification
            return VisionResult(
                timestamp=self._vision_result.timestamp,
                object_detections=self._vision_result.object_detections.copy(),
                aruco_markers=self._vision_result.aruco_markers.copy(),
                depth_estimates=self._vision_result.depth_estimates.copy(),
                processing_time_ms=self._vision_result.processing_time_ms,
                status=self._vision_result.status,
                frame_width=self._vision_result.frame_width,
                frame_height=self._vision_result.frame_height,
                consecutive_failures=self._vision_result.consecutive_failures
            )

    def get_vision_age_ms(self) -> float:
        """
        Get age of vision data in milliseconds.

        Returns:
            Time since last vision update in milliseconds
        """
        with self._lock:
            if self._vision_result.timestamp == 0.0:
                return float('inf')
            return (time.time() - self._vision_result.timestamp) * 1000

    # Camera frame methods

    def update_frame(self, frame, timestamp: Optional[float] = None):
        """
        Update latest camera frame.

        Args:
            frame: Camera frame (numpy array)
            timestamp: Optional timestamp (defaults to current time)
        """
        with self._lock:
            self._latest_frame = frame
            self._frame_timestamp = timestamp if timestamp is not None else time.time()

    def get_latest_frame(self):
        """
        Get latest camera frame.

        Returns:
            Tuple of (frame, timestamp) or (None, 0.0) if no frame available
        """
        with self._lock:
            return self._latest_frame, self._frame_timestamp

    # Performance statistics methods

    def update_vision_stats(self, processing_time_ms: float, success: bool,
                           deadline_miss: bool):
        """
        Update vision task performance statistics.

        Args:
            processing_time_ms: Processing time in milliseconds
            success: Whether processing succeeded
            deadline_miss: Whether deadline was missed
        """
        with self._lock:
            self._vision_stats.update(processing_time_ms, success, deadline_miss)

    def get_vision_stats(self) -> PerformanceStats:
        """
        Get vision task performance statistics.

        Returns:
            Copy of performance statistics
        """
        with self._lock:
            # Create a copy
            stats = PerformanceStats()
            stats.total_frames = self._vision_stats.total_frames
            stats.successful_frames = self._vision_stats.successful_frames
            stats.failed_frames = self._vision_stats.failed_frames
            stats.deadline_misses = self._vision_stats.deadline_misses
            stats.consecutive_deadline_misses = self._vision_stats.consecutive_deadline_misses
            stats.avg_processing_time_ms = self._vision_stats.avg_processing_time_ms
            stats.max_processing_time_ms = self._vision_stats.max_processing_time_ms
            stats.min_processing_time_ms = self._vision_stats.min_processing_time_ms
            stats.last_update = self._vision_stats.last_update
            return stats

    def reset_vision_stats(self):
        """Reset vision performance statistics."""
        with self._lock:
            self._vision_stats = PerformanceStats()

    # System flag methods

    def set_vision_enabled(self, enabled: bool):
        """
        Enable or disable vision processing.

        Args:
            enabled: True to enable, False to disable
        """
        with self._lock:
            self._vision_enabled = enabled

    def is_vision_enabled(self) -> bool:
        """
        Check if vision processing is enabled.

        Returns:
            True if enabled, False otherwise
        """
        with self._lock:
            return self._vision_enabled

    def set_emergency_stop(self, stop: bool):
        """
        Set emergency stop flag.

        Args:
            stop: True to trigger emergency stop
        """
        with self._lock:
            self._emergency_stop = stop

    def is_emergency_stop(self) -> bool:
        """
        Check if emergency stop is active.

        Returns:
            True if emergency stop active
        """
        with self._lock:
            return self._emergency_stop

    # Power metrics methods

    def update_power_metrics(
        self,
        cpu_usage: float = None,
        led_brightness: int = None,
        motor_duty_cycle: float = None,
        camera_active: bool = None,
        power_profile: str = None,
        processing_time_ms: float = None
    ):
        """
        Update power metrics.

        Args:
            cpu_usage: CPU usage percentage (0-100)
            led_brightness: LED brightness (0-255)
            motor_duty_cycle: Motor duty cycle (0-1)
            camera_active: Whether camera is active
            power_profile: Current power profile name
            processing_time_ms: Frame processing time for FPS calculation
        """
        with self._lock:
            if cpu_usage is not None:
                self._power_metrics.cpu_usage_percent = cpu_usage
            if led_brightness is not None:
                self._power_metrics.led_brightness = led_brightness
            if motor_duty_cycle is not None:
                self._power_metrics.motor_duty_cycle = motor_duty_cycle
            if camera_active is not None:
                self._power_metrics.camera_active = camera_active
            if power_profile is not None:
                self._power_metrics.power_profile = power_profile
            if processing_time_ms is not None:
                self._power_metrics.update_frame_rate(processing_time_ms)

    def get_power_metrics(self) -> PowerMetrics:
        """
        Get current power metrics.

        Returns:
            Copy of power metrics
        """
        with self._lock:
            return PowerMetrics(
                cpu_usage_percent=self._power_metrics.cpu_usage_percent,
                frame_rate_actual=self._power_metrics.frame_rate_actual,
                avg_frame_process_ms=self._power_metrics.avg_frame_process_ms,
                led_brightness=self._power_metrics.led_brightness,
                motor_duty_cycle=self._power_metrics.motor_duty_cycle,
                camera_active=self._power_metrics.camera_active,
                runtime_seconds=self._power_metrics.runtime_seconds,
                power_profile=self._power_metrics.power_profile,
            )

    def reset(self):
        """Reset all shared state to initial values."""
        with self._lock:
            self._vision_result = VisionResult()
            self._vision_stats = PerformanceStats()
            self._power_metrics = PowerMetrics()
            self._latest_frame = None
            self._frame_timestamp = 0.0
            self._vision_enabled = True
            self._emergency_stop = False


# Global shared state instance
_shared_state = None


def get_shared_state() -> SharedState:
    """
    Get global shared state instance (singleton).

    Returns:
        SharedState instance
    """
    global _shared_state
    if _shared_state is None:
        _shared_state = SharedState()
    return _shared_state


def reset_shared_state():
    """Reset global shared state (useful for testing)."""
    global _shared_state
    if _shared_state is not None:
        _shared_state.reset()
