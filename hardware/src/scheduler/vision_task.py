"""
Vision perception task for RMS scheduler.

Provides real-time vision processing task that:
- Acquires camera frames
- Detects objects using ObjectDetector
- Detects ArUco markers
- Estimates depth for detected objects
- Stores results in shared state
- Tracks performance and deadline misses
"""

import time
import threading
from typing import Optional, Callable
from dataclasses import dataclass
import logging

from vision.obstacle_detector import ObstacleDetector, Detection, PerformanceMetrics
from vision.aruco_detector import ArUcoDetector
from vision.depth_estimator import DepthEstimator
from vision.depth_map import FrameDepthEstimator
from vision.collision_predictor import CollisionPredictor
from shared_state import SharedState, VisionResult, VisionStatus

# Configure logging - WARNING level for power optimization
logger = logging.getLogger(__name__)
logger.setLevel(logging.WARNING)


@dataclass
class VisionTaskConfig:
    """
    Configuration for vision perception task.

    Attributes:
        period_ms: Task period in milliseconds (default: 200ms = 5Hz for power saving)
        wcet_ms: Worst-case execution time in milliseconds (default: 80ms)
        deadline_ms: Task deadline in milliseconds (defaults to period)
        object_detector_model: Path to object detection model
        object_detector_labels: Path to object detection labels
        object_confidence_threshold: Minimum confidence for object detection (0-1)
        aruco_marker_size_cm: Physical size of ArUco markers in cm
        aruco_enable_pose: Enable 3D pose estimation for ArUco markers
        depth_focal_length: Camera focal length for depth estimation
        depth_image_width: Image width for depth estimation
        depth_image_height: Image height for depth estimation
        resolution_width: Camera resolution width (default: 320 for power saving)
        resolution_height: Camera resolution height (default: 240 for power saving)
        adaptive_framerate: Enable adaptive frame rate based on navigation state
        idle_period_ms: Period when idle/reached (lower power)
        active_period_ms: Period when navigating/searching (higher responsiveness)
        enable_object_detection: Enable object detection
        enable_aruco_detection: Enable ArUco marker detection
        enable_depth_estimation: Enable depth estimation
        max_consecutive_failures: Max consecutive failures before triggering watchdog
    """
    period_ms: float = 200.0  # 5Hz default for power saving (was 100ms)
    wcet_ms: float = 80.0
    deadline_ms: Optional[float] = None
    object_detector_model: str = "models/ssd_mobilenet_v1.tflite"
    object_detector_labels: str = "models/coco_labels.txt"
    object_confidence_threshold: float = 0.5
    aruco_marker_size_cm: float = 10.0
    aruco_enable_pose: bool = True
    depth_focal_length: float = 615.0
    depth_image_width: int = 640
    depth_image_height: int = 480
    # Power optimization: lower resolution by default
    resolution_width: int = 320
    resolution_height: int = 240
    # Adaptive frame rate for power optimization
    adaptive_framerate: bool = True
    idle_period_ms: float = 500.0    # 2Hz when idle
    active_period_ms: float = 143.0  # 7Hz when active
    enable_object_detection: bool = True
    enable_aruco_detection: bool = True
    enable_depth_estimation: bool = True
    max_consecutive_failures: int = 3
    # New WOW features
    enable_depth_map: bool = True         # Full-frame depth heatmap visualization
    enable_collision_prediction: bool = True  # TTC and threat level calculation
    depth_map_alpha: float = 0.35         # Heatmap overlay transparency (0-1)
    robot_max_speed_mps: float = 0.3      # Max robot speed for TTC calculation

    def __post_init__(self):
        if self.deadline_ms is None:
            self.deadline_ms = self.period_ms


class VisionPerceptionTask:
    """
    Vision perception task for RMS scheduler.

    This task performs real-time vision processing with the following pipeline:
    1. Acquire latest camera frame from shared state
    2. Detect objects using ObjectDetector (if enabled)
    3. Detect ArUco markers (if enabled)
    4. Estimate depth for detected objects (if enabled)
    5. Store results in shared state
    6. Track performance metrics and deadline misses

    The task is designed to meet real-time constraints:
    - Target WCET: 80ms (for 100ms period = 80% utilization)
    - Graceful degradation on frame acquisition failure
    - Deadline miss tracking for watchdog integration
    - Thread-safe operation

    Example:
        >>> config = VisionTaskConfig(period_ms=100, wcet_ms=80)
        >>> task = VisionPerceptionTask(config, shared_state, get_frame_fn)
        >>> # Add to scheduler
        >>> scheduler.add_task("Vision", 100, 80, task.execute)
    """

    def __init__(
        self,
        config: VisionTaskConfig,
        shared_state: SharedState,
        get_frame_callback: Callable[[], Optional[any]],
        watchdog_callback: Optional[Callable[[], None]] = None
    ):
        """
        Initialize vision perception task.

        Args:
            config: Task configuration
            shared_state: Shared state for storing results
            get_frame_callback: Callback to get latest camera frame
            watchdog_callback: Optional callback to trigger on consecutive failures
        """
        self.config = config
        self.shared_state = shared_state
        self.get_frame_callback = get_frame_callback
        self.watchdog_callback = watchdog_callback

        # Thread safety
        self._lock = threading.Lock()

        # Initialize vision components
        self._init_vision_components()

        # Performance tracking
        self.consecutive_failures = 0
        self.consecutive_deadline_misses = 0
        self.total_executions = 0
        self.last_execution_time = 0.0

        # ArUco detection tracking for metrics
        self._frames_with_markers: int = 0

    def _init_vision_components(self):
        """Initialize vision processing components."""
        logger.info(f"[VISION] Initializing vision components...")

        # Obstacle detector (fast contour-based detection)
        if self.config.enable_object_detection:
            try:
                logger.debug(f"[VISION] Loading ObstacleDetector (contour-based)")
                self.object_detector = ObstacleDetector(
                    min_contour_area=500,   # Filter small noise
                    max_contour_area=100000, # Filter huge blobs
                )
                logger.info(f"[VISION] ObstacleDetector initialized successfully")
            except Exception as e:
                logger.error(f"[VISION] Failed to initialize ObstacleDetector: {e}", exc_info=True)
                self.object_detector = None
                self.config.enable_object_detection = False
        else:
            logger.debug(f"[VISION] Object detection disabled")
            self.object_detector = None

        # ArUco detector
        if self.config.enable_aruco_detection:
            try:
                logger.debug(f"[VISION] Loading ArUcoDetector: marker_size={self.config.aruco_marker_size_cm}cm, "
                           f"enable_pose={self.config.aruco_enable_pose}")
                self.aruco_detector = ArUcoDetector(
                    marker_size_cm=self.config.aruco_marker_size_cm,
                    enable_pose=self.config.aruco_enable_pose
                )
                logger.info(f"[VISION] ArUcoDetector initialized successfully")
            except Exception as e:
                logger.error(f"[VISION] Failed to initialize ArUcoDetector: {e}", exc_info=True)
                self.aruco_detector = None
                self.config.enable_aruco_detection = False
        else:
            logger.debug(f"[VISION] ArUco detection disabled")
            self.aruco_detector = None

        # Depth estimation uses fast size-based calculation (no ML model)
        # Distance is estimated from contour size + position in frame
        if self.config.enable_depth_estimation:
            logger.info(f"[VISION] Using fast size-based depth estimation (no ML)")
        else:
            logger.debug(f"[VISION] Depth estimation disabled")

        # Full-frame depth map for visualization
        if self.config.enable_depth_map:
            try:
                logger.debug(f"[VISION] Initializing FrameDepthEstimator")
                self.frame_depth_estimator = FrameDepthEstimator(
                    grid_width=8,
                    grid_height=6,
                    edge_weight=0.4,
                    position_weight=0.6
                )
                logger.info(f"[VISION] FrameDepthEstimator initialized (8x6 grid)")
            except Exception as e:
                logger.error(f"[VISION] Failed to initialize FrameDepthEstimator: {e}")
                self.frame_depth_estimator = None
                self.config.enable_depth_map = False
        else:
            self.frame_depth_estimator = None
            logger.debug(f"[VISION] Depth map visualization disabled")

        # Collision predictor for TTC and threat levels
        if self.config.enable_collision_prediction:
            try:
                logger.debug(f"[VISION] Initializing CollisionPredictor")
                self.collision_predictor = CollisionPredictor(
                    robot_max_speed_mps=self.config.robot_max_speed_mps
                )
                logger.info(f"[VISION] CollisionPredictor initialized (max_speed={self.config.robot_max_speed_mps}m/s)")
            except Exception as e:
                logger.error(f"[VISION] Failed to initialize CollisionPredictor: {e}")
                self.collision_predictor = None
                self.config.enable_collision_prediction = False
        else:
            self.collision_predictor = None
            logger.debug(f"[VISION] Collision prediction disabled")

        # Motor speed tracking for collision prediction
        self._motor_left = 0
        self._motor_right = 0

        logger.info(f"[VISION] Vision component initialization complete: "
                   f"object_detection={self.config.enable_object_detection}, "
                   f"aruco_detection={self.config.enable_aruco_detection}, "
                   f"depth_estimation={self.config.enable_depth_estimation}, "
                   f"depth_map={self.config.enable_depth_map}, "
                   f"collision_prediction={self.config.enable_collision_prediction}")

    def execute(self):
        """
        Execute vision perception task (called by scheduler).

        This is the main entry point called by the RMS scheduler at each period.
        Performs complete vision pipeline and updates shared state.
        """
        start_time = time.time()
        self.total_executions += 1

        logger.debug(f"[VISION] ===== Execution #{self.total_executions} started =====")

        # Check if vision is enabled
        if not self.shared_state.is_vision_enabled():
            logger.debug(f"[VISION] Vision processing disabled, skipping execution")
            return

        # Initialize result
        result = VisionResult(
            timestamp=start_time,
            status=VisionStatus.PROCESSING
        )

        try:
            # Step 1: Acquire camera frame
            logger.debug(f"[VISION] Step 1: Acquiring camera frame...")
            frame_start = time.time()
            # Check for directly injected frame first (from vision worker thread)
            frame = getattr(self, '_queued_frame', None)
            if frame is None:
                frame = self.get_frame_callback()
            frame_time = (time.time() - frame_start) * 1000

            if frame is None or frame.size == 0:
                # No frame available - graceful degradation
                logger.warning(f"[VISION] FRAME ACQUISITION FAILED: No frame available (frame is None or empty)")
                result.status = VisionStatus.NO_FRAME
                result.consecutive_failures = self.consecutive_failures + 1
                self._handle_failure(result, start_time)
                return

            result.frame_height, result.frame_width = frame.shape[:2]
            frame_format = "GRAY" if len(frame.shape) == 2 else f"RGB/BGR ({frame.shape[2]} channels)"
            logger.debug(f"[VISION] Frame acquired successfully: size={result.frame_width}x{result.frame_height}, "
                       f"format={frame_format}, acquisition_time={frame_time:.2f}ms")

            # Step 2: Object detection
            if self.config.enable_object_detection and self.object_detector is not None:
                try:
                    logger.debug(f"[VISION] Step 2: Running object detection...")
                    obj_start = time.time()
                    detections, metrics = self.object_detector.detect(frame)
                    obj_time = (time.time() - obj_start) * 1000
                    result.object_detections = detections

                    # Log detection results
                    logger.debug(f"[VISION] Object detection complete: {len(detections)} objects detected, "
                               f"time={obj_time:.2f}ms")
                    if detections:
                        for i, det in enumerate(detections):
                            logger.debug(f"[VISION]   Object {i+1}: class='{det.class_name}', "
                                       f"confidence={det.confidence:.3f}, bbox={det.bbox}")
                except Exception as e:
                    logger.error(f"[VISION] Object detection error: {e}", exc_info=True)
                    result.object_detections = []
            else:
                logger.debug(f"[VISION] Step 2: Object detection skipped (disabled)")

            # Step 3: ArUco marker detection
            if self.config.enable_aruco_detection and self.aruco_detector is not None:
                try:
                    logger.debug(f"[VISION] Step 3: Running ArUco marker detection...")
                    aruco_start = time.time()
                    markers = self.aruco_detector.detect(frame)
                    aruco_time = (time.time() - aruco_start) * 1000
                    result.aruco_markers = markers

                    logger.debug(f"[VISION] ArUco detection complete: {len(markers)} markers detected, "
                               f"time={aruco_time:.2f}ms")
                    if markers:
                        # Track frames with markers for metrics
                        self._frames_with_markers += 1
                        for marker in markers:
                            logger.debug(f"[VISION]   Marker ID {marker.marker_id}: corners={marker.corners}")
                except Exception as e:
                    logger.error(f"[VISION] ArUco detection error: {e}", exc_info=True)
                    result.aruco_markers = []
            else:
                logger.debug(f"[VISION] Step 3: ArUco detection skipped (disabled)")

            # Step 4: Fast size-based depth estimation (no ML model)
            if self.config.enable_depth_estimation and len(result.object_detections) > 0:
                try:
                    from vision.depth_estimator import DepthEstimate, DepthMethod
                    frame_height = frame.shape[0]

                    for idx, detection in enumerate(result.object_detections):
                        # Use obstacle detector's fast size-based distance
                        if self.object_detector is not None:
                            depth_m = self.object_detector.estimate_distance(
                                detection.bbox, frame_height
                            )
                        else:
                            depth_m = 1.0  # Default 1m

                        result.depth_estimates[idx] = DepthEstimate(
                            distance_m=depth_m,
                            confidence=0.6,
                            method=DepthMethod.SIZE_BASED,
                            warnings=[],
                            computation_time_ms=0.0
                        )
                except Exception as e:
                    logger.error(f"[VISION] Depth estimation error: {e}")

            # Step 5: Full-frame depth map generation (for visualization)
            if self.config.enable_depth_map and self.frame_depth_estimator is not None:
                try:
                    logger.debug(f"[VISION] Step 5: Generating full-frame depth map...")
                    depth_map_start = time.time()
                    depth_map_result = self.frame_depth_estimator.estimate_frame_depth(frame)
                    depth_map_time = (time.time() - depth_map_start) * 1000
                    result.depth_map = depth_map_result.depth_image
                    logger.debug(f"[VISION] Depth map generated: time={depth_map_time:.2f}ms")
                except Exception as e:
                    logger.error(f"[VISION] Depth map generation error: {e}")
                    result.depth_map = None
            else:
                logger.debug(f"[VISION] Step 5: Depth map generation skipped (disabled)")

            # Step 6: Collision prediction (TTC and threat levels)
            if self.config.enable_collision_prediction and self.collision_predictor is not None:
                try:
                    if len(result.object_detections) > 0:
                        logger.debug(f"[VISION] Step 6: Computing collision predictions...")
                        collision_start = time.time()
                        predictions = self.collision_predictor.predict(
                            detections=result.object_detections,
                            depth_estimates=result.depth_estimates,
                            motor_left=self._motor_left,
                            motor_right=self._motor_right,
                            frame_width=result.frame_width
                        )
                        collision_time = (time.time() - collision_start) * 1000
                        result.collision_predictions = predictions
                        logger.debug(f"[VISION] Collision predictions computed: "
                                   f"{len(predictions)} objects, time={collision_time:.2f}ms")
                    else:
                        result.collision_predictions = []
                        logger.debug(f"[VISION] Step 6: No detections for collision prediction")
                except Exception as e:
                    logger.error(f"[VISION] Collision prediction error: {e}")
                    result.collision_predictions = []
            else:
                logger.debug(f"[VISION] Step 6: Collision prediction skipped (disabled)")

            # Success
            result.status = VisionStatus.SUCCESS
            self.consecutive_failures = 0
            result.consecutive_failures = 0
            logger.debug(f"[VISION] Vision pipeline completed successfully")

        except Exception as e:
            # Unexpected error
            logger.error(f"[VISION] CRITICAL ERROR in vision task: {e}", exc_info=True)
            result.status = VisionStatus.FAILED
            result.consecutive_failures = self.consecutive_failures + 1
            self._handle_failure(result, start_time)
            return

        # Calculate processing time
        end_time = time.time()
        processing_time_ms = (end_time - start_time) * 1000
        result.processing_time_ms = processing_time_ms
        self.last_execution_time = processing_time_ms

        # Check for deadline miss
        deadline_miss = processing_time_ms > self.config.deadline_ms
        time_remaining = self.config.deadline_ms - processing_time_ms

        logger.debug(f"[VISION] Processing time: {processing_time_ms:.2f}ms "
                   f"(deadline={self.config.deadline_ms}ms, remaining={time_remaining:.2f}ms)")

        if deadline_miss:
            self.consecutive_deadline_misses += 1
            miss_amount = processing_time_ms - self.config.deadline_ms
            logger.warning(f"[VISION] DEADLINE MISS #{self.consecutive_deadline_misses}: "
                         f"Exceeded deadline by {miss_amount:.2f}ms "
                         f"({processing_time_ms:.2f}ms > {self.config.deadline_ms}ms)")
        else:
            if self.consecutive_deadline_misses > 0:
                logger.info(f"[VISION] Deadline met after {self.consecutive_deadline_misses} consecutive misses")
            self.consecutive_deadline_misses = 0

        # Get performance statistics
        stats = self.shared_state.get_vision_stats()
        logger.debug(f"[VISION] Performance stats: min={stats.min_processing_time_ms:.2f}ms, "
                   f"avg={stats.avg_processing_time_ms:.2f}ms, max={stats.max_processing_time_ms:.2f}ms")

        # Update shared state
        logger.debug(f"[VISION] Updating shared state with vision results...")
        self.shared_state.update_vision_result(result)
        self.shared_state.update_vision_stats(
            processing_time_ms,
            result.status == VisionStatus.SUCCESS,
            deadline_miss
        )
        logger.debug(f"[VISION] Shared state updated: status={result.status}, "
                   f"objects={len(result.object_detections)}, markers={len(result.aruco_markers)}")

        # Check for watchdog trigger condition
        if self.consecutive_deadline_misses >= self.config.max_consecutive_failures:
            logger.error(f"[VISION] WATCHDOG TRIGGER: {self.consecutive_deadline_misses} consecutive deadline misses "
                       f"(threshold={self.config.max_consecutive_failures})")
            self._trigger_watchdog("Consecutive deadline misses")

        logger.debug(f"[VISION] ===== Execution #{self.total_executions} complete =====")

    def _handle_failure(self, result: VisionResult, start_time: float):
        """
        Handle task execution failure.

        Args:
            result: Vision result with failure status
            start_time: Task start time
        """
        self.consecutive_failures += 1

        # Calculate processing time (even though we failed)
        processing_time_ms = (time.time() - start_time) * 1000
        result.processing_time_ms = processing_time_ms

        logger.warning(f"[VISION] FAILURE #{self.consecutive_failures}: status={result.status}, "
                     f"processing_time={processing_time_ms:.2f}ms")

        # Update shared state
        logger.debug(f"[VISION] Updating shared state with failure information...")
        self.shared_state.update_vision_result(result)
        self.shared_state.update_vision_stats(
            processing_time_ms,
            success=False,
            deadline_miss=False  # Failure, not deadline miss
        )

        # Check for watchdog trigger
        if self.consecutive_failures >= self.config.max_consecutive_failures:
            logger.error(f"[VISION] WATCHDOG TRIGGER: {self.consecutive_failures} consecutive failures "
                       f"(threshold={self.config.max_consecutive_failures})")
            self._trigger_watchdog("Consecutive vision failures")

    def _trigger_watchdog(self, reason: str):
        """
        Trigger watchdog callback.

        Args:
            reason: Reason for watchdog trigger
        """
        logger.critical(f"[VISION] ========== TRIGGERING WATCHDOG ==========")
        logger.critical(f"[VISION] Reason: {reason}")
        logger.critical(f"[VISION] Consecutive failures: {self.consecutive_failures}")
        logger.critical(f"[VISION] Consecutive deadline misses: {self.consecutive_deadline_misses}")
        logger.critical(f"[VISION] Total executions: {self.total_executions}")

        if self.watchdog_callback is not None:
            try:
                logger.debug(f"[VISION] Invoking watchdog callback...")
                self.watchdog_callback()
                logger.debug(f"[VISION] Watchdog callback completed")
            except Exception as e:
                logger.error(f"[VISION] Watchdog callback error: {e}", exc_info=True)
        else:
            logger.warning(f"[VISION] No watchdog callback registered!")

        # Reset counters after triggering
        logger.debug(f"[VISION] Resetting failure counters after watchdog trigger")
        self.consecutive_failures = 0
        self.consecutive_deadline_misses = 0

    def get_performance_summary(self) -> dict:
        """
        Get performance summary for vision task.

        Returns:
            Dictionary with performance metrics
        """
        stats = self.shared_state.get_vision_stats()

        with self._lock:
            return {
                'total_executions': self.total_executions,
                'consecutive_failures': self.consecutive_failures,
                'consecutive_deadline_misses': self.consecutive_deadline_misses,
                'last_execution_time_ms': self.last_execution_time,
                'avg_processing_time_ms': stats.avg_processing_time_ms,
                'max_processing_time_ms': stats.max_processing_time_ms,
                'min_processing_time_ms': stats.min_processing_time_ms,
                'success_rate': stats.get_success_rate(),
                'deadline_miss_rate': stats.get_deadline_miss_rate(),
                'config': {
                    'period_ms': self.config.period_ms,
                    'wcet_ms': self.config.wcet_ms,
                    'deadline_ms': self.config.deadline_ms,
                    'object_detection': self.config.enable_object_detection,
                    'aruco_detection': self.config.enable_aruco_detection,
                    'depth_estimation': self.config.enable_depth_estimation,
                }
            }

    def reset(self):
        """Reset task state and statistics."""
        with self._lock:
            self.consecutive_failures = 0
            self.consecutive_deadline_misses = 0
            self.total_executions = 0
            self.last_execution_time = 0.0

        # Reset shared state vision stats
        self.shared_state.reset_vision_stats()

    def enable_vision(self, enabled: bool):
        """
        Enable or disable vision processing.

        Args:
            enabled: True to enable, False to disable
        """
        self.shared_state.set_vision_enabled(enabled)

    def is_healthy(self) -> bool:
        """
        Check if vision task is healthy.

        Returns:
            True if task is operating normally, False if issues detected
        """
        with self._lock:
            # Check for consecutive failures
            if self.consecutive_failures >= self.config.max_consecutive_failures:
                return False

            # Check for consecutive deadline misses
            if self.consecutive_deadline_misses >= self.config.max_consecutive_failures:
                return False

            # Check if any executions have occurred
            if self.total_executions > 0:
                # Check if last execution was reasonable
                if self.last_execution_time > self.config.deadline_ms * 1.5:
                    return False

            return True

    def update_motor_speeds(self, motor_left: int, motor_right: int):
        """
        Update motor speeds for collision prediction TTC calculation.

        This should be called whenever motor speeds change to ensure
        accurate time-to-collision estimates.

        Args:
            motor_left: Left motor duty cycle (-100 to 100)
            motor_right: Right motor duty cycle (-100 to 100)
        """
        self._motor_left = motor_left
        self._motor_right = motor_right

    def get_frames_with_markers(self) -> int:
        """
        Get count of frames where ArUco markers were detected.

        Returns:
            Number of frames that contained ArUco markers.
        """
        return self._frames_with_markers

    def __repr__(self) -> str:
        """String representation of vision task."""
        return (
            f"VisionPerceptionTask(period={self.config.period_ms}ms, "
            f"wcet={self.config.wcet_ms}ms, "
            f"executions={self.total_executions}, "
            f"healthy={self.is_healthy()})"
        )
