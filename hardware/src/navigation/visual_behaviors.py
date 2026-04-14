"""
Vision-based behavior implementations for the robot behavior tree.

This module provides behaviors that integrate computer vision capabilities
with the existing behavior tree framework. Each behavior uses vision modules
(ObstacleDetector, DepthEstimator, ArUcoDetector) to enable intelligent
navigation and obstacle avoidance.
"""

import time
import threading
import logging
from typing import Optional, Tuple, List
from navigation.behavior_tree import BehaviorNode, BehaviorStatus
from vision.obstacle_detector import ObstacleDetector, Detection
from vision.depth_estimator import DepthEstimator, DepthEstimate
from vision.aruco_detector import ArUcoDetector, MarkerDetection
import numpy as np

# Set up logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


class VisualObstacleAvoidanceBehavior(BehaviorNode):
    """
    Vision-based obstacle avoidance behavior.

    Uses ObstacleDetector to detect obstacles in camera view and DepthEstimator
    to measure distance. Fuses vision data with IR sensors for reliability.

    Behavior:
    - Detects obstacles using object detection and depth estimation
    - Considers objects within 1.5m and confidence > 0.7 as obstacles
    - Fuses with IR sensor data for redundancy
    - If obstacle detected: backs up, turns away, returns SUCCESS
    - Otherwise returns FAILURE to allow next behavior

    States:
    - check: Monitor for obstacles
    - backing: Reversing away from obstacle
    - turning: Rotating away from obstacle direction
    """

    # Detection thresholds
    OBSTACLE_DISTANCE_M = 1.5
    OBSTACLE_CONFIDENCE = 0.7

    # Timing parameters (seconds)
    BACKUP_DURATION = 0.5
    TURN_DURATION = 0.4

    # Motor speeds (75%)
    BACKUP_SPEED = 37
    TURN_SPEED = 52

    # Classes to consider as obstacles
    OBSTACLE_CLASSES = {
        'person', 'chair', 'couch', 'table', 'dining table', 'desk', 'bed',
        'bench', 'car', 'bicycle', 'motorcycle', 'bottle', 'potted plant',
        'vase', 'backpack', 'suitcase', 'refrigerator', 'sink', 'toilet',
        'tv', 'laptop', 'monitor', 'dog', 'cat', 'stop sign', 'fire hydrant'
    }

    def __init__(
        self,
        robot,
        object_detector: ObstacleDetector,
        depth_estimator: DepthEstimator,
        get_frame_fn,
        get_ir_fn
    ):
        """
        Initialize visual obstacle avoidance behavior.

        Args:
            robot: Robot controller instance with motor control methods
            object_detector: ObstacleDetector instance for detecting obstacles
            depth_estimator: DepthEstimator for measuring distances
            get_frame_fn: Function that returns current camera frame (BGR numpy array)
            get_ir_fn: Function that returns (left_ir, right_ir) IR sensor readings
        """
        super().__init__("VisualObstacleAvoidance")
        self.robot = robot
        self.object_detector = object_detector
        self.depth_estimator = depth_estimator
        self.get_frame = get_frame_fn
        self.get_ir = get_ir_fn

        # State tracking
        self.state = "check"  # States: check, backing, turning
        self.state_start_time = 0.0
        self.turn_direction = 1  # 1 for right, -1 for left

        # Thread safety for vision processing
        self._lock = threading.Lock()

        # Last detected obstacle info (for debugging)
        self.last_obstacle: Optional[Detection] = None
        self.last_distance: Optional[float] = None

    def tick(self) -> BehaviorStatus:
        """Execute visual obstacle avoidance."""
        current_time = time.time()

        if self.state == "check":
            # Check IR sensors first (fast, reliable at close range)
            left_ir, right_ir = self.get_ir()
            ir_obstacle = left_ir or right_ir
            logger.debug(f"[{self.name}] IR sensors: left={left_ir}, right={right_ir}, obstacle={ir_obstacle}")

            # Check vision-based obstacles
            vision_obstacle, obstacle_direction = self._detect_vision_obstacles()
            logger.debug(f"[{self.name}] Vision obstacle: detected={vision_obstacle}, direction={'right' if obstacle_direction > 0 else 'left'}")

            # Trigger avoidance if either sensor detects obstacle
            if ir_obstacle or vision_obstacle:
                # Determine turn direction
                if ir_obstacle:
                    # IR sensors take priority (very close obstacle)
                    if left_ir and right_ir:
                        # Both sensors - turn randomly
                        self.turn_direction = 1 if time.time() % 2 < 1 else -1
                        logger.info(f"[{self.name}] Both IR sensors triggered, turning {'right' if self.turn_direction > 0 else 'left'} (random)")
                    elif left_ir:
                        self.turn_direction = 1  # Turn right
                        logger.info(f"[{self.name}] Left IR triggered, turning right to avoid")
                    else:
                        self.turn_direction = -1  # Turn left
                        logger.info(f"[{self.name}] Right IR triggered, turning left to avoid")
                else:
                    # Vision-based direction
                    self.turn_direction = obstacle_direction
                    logger.info(f"[{self.name}] Vision obstacle detected, turning {'right' if obstacle_direction > 0 else 'left'}")
                    if self.last_obstacle:
                        logger.info(f"[{self.name}] Obstacle details: class={self.last_obstacle.class_name}, distance={self.last_distance:.2f}m, confidence={self.last_obstacle.confidence:.2f}")

                # Start backing up
                logger.info(f"[{self.name}] STATE TRANSITION: check -> backing")
                self.state = "backing"
                self.state_start_time = current_time
                self.robot.set_speed(-self.BACKUP_SPEED, -self.BACKUP_SPEED)
                logger.debug(f"[{self.name}] Motor speeds: left={-self.BACKUP_SPEED}, right={-self.BACKUP_SPEED}")
                self.status = BehaviorStatus.RUNNING
            else:
                # No obstacles detected
                logger.debug(f"[{self.name}] No obstacles detected, returning FAILURE")
                self.status = BehaviorStatus.FAILURE

        elif self.state == "backing":
            elapsed = current_time - self.state_start_time
            logger.debug(f"[{self.name}] Backing up: elapsed={elapsed:.2f}s / {self.BACKUP_DURATION}s")
            # Back up for specified duration
            if elapsed > self.BACKUP_DURATION:
                # Transition to turning
                logger.info(f"[{self.name}] STATE TRANSITION: backing -> turning")
                self.state = "turning"
                self.state_start_time = current_time
                # Turn in place
                turn_left = self.TURN_SPEED * self.turn_direction
                turn_right = -self.TURN_SPEED * self.turn_direction
                self.robot.set_speed(turn_left, turn_right)
                logger.debug(f"[{self.name}] Motor speeds: left={turn_left}, right={turn_right}")
            self.status = BehaviorStatus.RUNNING

        elif self.state == "turning":
            elapsed = current_time - self.state_start_time
            logger.debug(f"[{self.name}] Turning: elapsed={elapsed:.2f}s / {self.TURN_DURATION}s")
            # Turn for specified duration
            if elapsed > self.TURN_DURATION:
                # Avoidance complete
                logger.info(f"[{self.name}] STATE TRANSITION: turning -> check (avoidance complete)")
                logger.info(f"[{self.name}] Returning SUCCESS")
                self.state = "check"
                self.status = BehaviorStatus.SUCCESS
            else:
                self.status = BehaviorStatus.RUNNING

        return self.status

    def _detect_vision_obstacles(self) -> Tuple[bool, int]:
        """
        Detect obstacles using vision.

        Returns:
            Tuple of (obstacle_detected, turn_direction)
            - obstacle_detected: True if obstacle within threshold
            - turn_direction: 1 for right, -1 for left
        """
        try:
            # Get current camera frame
            frame = self.get_frame()
            if frame is None:
                logger.debug(f"[{self.name}] No camera frame available")
                return False, 1

            # Detect objects in frame
            detections, _ = self.object_detector.detect(frame, return_metrics=False)
            logger.debug(f"[{self.name}] Vision detections: {len(detections)} objects found")

            # Filter for obstacle classes with sufficient confidence
            obstacle_detections = [
                d for d in detections
                if d.class_name in self.OBSTACLE_CLASSES and
                   d.confidence >= self.OBSTACLE_CONFIDENCE
            ]
            logger.debug(f"[{self.name}] Filtered obstacles: {len(obstacle_detections)} (conf >= {self.OBSTACLE_CONFIDENCE})")

            if not obstacle_detections:
                return False, 1

            # Estimate depth for each obstacle
            closest_distance = float('inf')
            closest_detection = None

            for detection in obstacle_detections:
                depth_result = self.depth_estimator.estimate_depth(
                    bbox=detection.bbox,
                    class_name=detection.class_name,
                    detection_confidence=detection.confidence,
                    frame=frame
                )
                logger.debug(f"[{self.name}] Depth estimate: {detection.class_name} at {depth_result.distance_m:.2f}m (conf={depth_result.confidence:.2f})")

                # Check if obstacle is within danger zone
                if depth_result.distance_m < self.OBSTACLE_DISTANCE_M:
                    logger.debug(f"[{self.name}] Obstacle within danger zone ({depth_result.distance_m:.2f}m < {self.OBSTACLE_DISTANCE_M}m)")
                    if depth_result.distance_m < closest_distance:
                        closest_distance = depth_result.distance_m
                        closest_detection = detection

            if closest_detection is None:
                logger.debug(f"[{self.name}] No obstacles within danger zone")
                return False, 1

            # Store for debugging
            with self._lock:
                self.last_obstacle = closest_detection
                self.last_distance = closest_distance

            # Determine turn direction based on obstacle position
            frame_center_x = frame.shape[1] / 2
            obstacle_center_x = (closest_detection.bbox[0] + closest_detection.bbox[2]) / 2

            # If obstacle is on left side of frame, turn right (positive)
            # If obstacle is on right side, turn left (negative)
            turn_direction = 1 if obstacle_center_x < frame_center_x else -1

            logger.info(f"[{self.name}] Closest obstacle: {closest_detection.class_name} at {closest_distance:.2f}m, "
                       f"position={obstacle_center_x:.0f}px (center={frame_center_x:.0f}px), "
                       f"turn_direction={'right' if turn_direction > 0 else 'left'}")

            return True, turn_direction

        except Exception as e:
            # On error, return safe default
            logger.error(f"[{self.name}] Vision obstacle detection error: {e}", exc_info=True)
            return False, 1

    def reset(self):
        """Reset to initial state."""
        super().reset()
        self.state = "check"
        with self._lock:
            self.last_obstacle = None
            self.last_distance = None

    def get_debug_info(self) -> dict:
        """Get debug information about last detection."""
        with self._lock:
            return {
                'state': self.state,
                'last_obstacle': str(self.last_obstacle) if self.last_obstacle else None,
                'last_distance_m': self.last_distance,
                'turn_direction': 'right' if self.turn_direction > 0 else 'left'
            }


class WaypointNavigationBehavior(BehaviorNode):
    """
    ArUco marker-based waypoint navigation behavior.

    Uses ArUcoDetector to find and navigate toward ArUco markers. Approaches
    the closest detected marker and stops when reaching the waypoint.

    Behavior:
    - Detects ArUco markers in camera view
    - Navigates toward closest marker
    - Turns to center marker in frame
    - Stops when within 30cm of marker (reached waypoint)
    - Returns RUNNING while navigating
    - Returns SUCCESS when waypoint reached
    - Returns FAILURE if no markers visible

    States:
    - searching: Looking for markers
    - approaching: Moving toward marker
    - centering: Turning to align with marker
    - reached: Waypoint achieved
    """

    # Navigation thresholds
    WAYPOINT_REACHED_DISTANCE_CM = 30.0
    MARKER_CENTER_TOLERANCE_PIXELS = 50  # How centered marker must be

    # Motor speeds (75%)
    APPROACH_SPEED = 30
    TURN_SPEED = 26
    FINE_APPROACH_SPEED = 19  # Slower speed when close

    # Distance threshold for slower approach
    SLOW_APPROACH_DISTANCE_CM = 60.0

    def __init__(
        self,
        robot,
        aruco_detector: ArUcoDetector,
        get_frame_fn
    ):
        """
        Initialize waypoint navigation behavior.

        Args:
            robot: Robot controller instance with motor control methods
            aruco_detector: ArUcoDetector instance for finding markers
            get_frame_fn: Function that returns current camera frame (BGR numpy array)
        """
        super().__init__("WaypointNavigation")
        self.robot = robot
        self.aruco_detector = aruco_detector
        self.get_frame = get_frame_fn

        # State tracking
        self.state = "searching"  # States: searching, approaching, centering, reached
        self.target_marker: Optional[MarkerDetection] = None
        self.frame_width = 640  # Default, will be updated from frame

        # Thread safety
        self._lock = threading.Lock()

        # Statistics
        self.markers_found_count = 0
        self.waypoints_reached_count = 0

    def tick(self) -> BehaviorStatus:
        """Execute waypoint navigation."""
        try:
            # Get current camera frame
            frame = self.get_frame()
            if frame is None:
                logger.debug(f"[{self.name}] No camera frame available")
                self.status = BehaviorStatus.FAILURE
                return self.status

            # Update frame dimensions
            self.frame_width = frame.shape[1]
            frame_center_x = self.frame_width / 2

            # Detect ArUco markers
            markers = self.aruco_detector.detect(frame)
            logger.debug(f"[{self.name}] Detected {len(markers)} ArUco markers")

            if not markers:
                # No markers visible - stop and return failure
                logger.info(f"[{self.name}] No markers visible, stopping robot")
                self.robot.stop()
                if self.state != "searching":
                    logger.info(f"[{self.name}] STATE TRANSITION: {self.state} -> searching")
                self.state = "searching"
                with self._lock:
                    self.target_marker = None
                self.status = BehaviorStatus.FAILURE
                return self.status

            # Get closest marker
            target = markers[0]  # Already sorted by distance
            logger.debug(f"[{self.name}] Target marker: ID={target.marker_id}, distance={target.distance_estimate:.1f}cm, center=({target.center[0]:.0f}, {target.center[1]:.0f})")

            with self._lock:
                self.target_marker = target
                if self.state == "searching":
                    self.markers_found_count += 1
                    logger.info(f"[{self.name}] Marker found! Total markers found: {self.markers_found_count}")

            # Check if waypoint reached
            if target.distance_estimate <= self.WAYPOINT_REACHED_DISTANCE_CM:
                logger.info(f"[{self.name}] WAYPOINT REACHED! Distance={target.distance_estimate:.1f}cm <= {self.WAYPOINT_REACHED_DISTANCE_CM}cm")
                self.robot.stop()
                if self.state != "reached":
                    logger.info(f"[{self.name}] STATE TRANSITION: {self.state} -> reached")
                self.state = "reached"
                with self._lock:
                    self.waypoints_reached_count += 1
                    logger.info(f"[{self.name}] Total waypoints reached: {self.waypoints_reached_count}")
                self.status = BehaviorStatus.SUCCESS
                return self.status

            # Calculate marker position in frame
            marker_center_x = target.center[0]
            center_error = marker_center_x - frame_center_x
            logger.debug(f"[{self.name}] Center error: {center_error:.1f}px (marker at {marker_center_x:.0f}, center at {frame_center_x:.0f})")

            # Determine if marker is centered
            is_centered = abs(center_error) < self.MARKER_CENTER_TOLERANCE_PIXELS

            if is_centered:
                # Marker is centered - move forward
                if self.state != "approaching":
                    logger.info(f"[{self.name}] STATE TRANSITION: {self.state} -> approaching")
                self.state = "approaching"

                # Use slower speed when close to marker
                if target.distance_estimate < self.SLOW_APPROACH_DISTANCE_CM:
                    speed = self.FINE_APPROACH_SPEED
                    logger.debug(f"[{self.name}] Close to marker ({target.distance_estimate:.1f}cm), using slow speed={speed}")
                else:
                    speed = self.APPROACH_SPEED
                    logger.debug(f"[{self.name}] Approaching at speed={speed}")

                self.robot.set_speed(speed, speed)
            else:
                # Marker is not centered - turn to center it
                if self.state != "centering":
                    logger.info(f"[{self.name}] STATE TRANSITION: {self.state} -> centering")
                self.state = "centering"

                # Proportional turning - stronger turn for larger errors
                turn_strength = min(abs(center_error) / 100.0, 1.0)
                turn_speed = int(self.TURN_SPEED * turn_strength)

                if center_error > 0:
                    # Marker is to the right - turn right
                    logger.debug(f"[{self.name}] Marker right of center, turning right (strength={turn_strength:.2f}, speed={turn_speed})")
                    self.robot.set_speed(turn_speed, -turn_speed)
                else:
                    # Marker is to the left - turn left
                    logger.debug(f"[{self.name}] Marker left of center, turning left (strength={turn_strength:.2f}, speed={turn_speed})")
                    self.robot.set_speed(-turn_speed, turn_speed)

            self.status = BehaviorStatus.RUNNING
            return self.status

        except Exception as e:
            logger.error(f"[{self.name}] Waypoint navigation error: {e}", exc_info=True)
            self.robot.stop()
            self.status = BehaviorStatus.FAILURE
            return self.status

    def reset(self):
        """Reset to initial state."""
        super().reset()
        self.state = "searching"
        with self._lock:
            self.target_marker = None

    def get_debug_info(self) -> dict:
        """Get debug information about navigation state."""
        with self._lock:
            return {
                'state': self.state,
                'target_marker_id': self.target_marker.marker_id if self.target_marker else None,
                'target_distance_cm': self.target_marker.distance_estimate if self.target_marker else None,
                'markers_found_count': self.markers_found_count,
                'waypoints_reached_count': self.waypoints_reached_count
            }


class VisualWallFollowingBehavior(BehaviorNode):
    """
    Vision-based wall following behavior.

    Uses ObstacleDetector to detect walls/large surfaces and DepthEstimator to
    maintain constant distance from wall. Follows wall on one side (left or right).

    Behavior:
    - Detects large vertical surfaces (walls) using object detection
    - Maintains ~50cm distance from wall using depth estimation
    - Adjusts steering to keep parallel to wall
    - Returns RUNNING while following wall
    - Returns FAILURE if no wall detected

    States:
    - detecting: Searching for wall
    - following: Actively following wall
    - adjusting: Correcting distance to wall
    """

    # Wall following parameters
    TARGET_WALL_DISTANCE_CM = 50.0
    DISTANCE_TOLERANCE_CM = 10.0
    MIN_WALL_DETECTIONS = 3  # Require multiple detections to confirm wall

    # Motor speeds (75%)
    BASE_SPEED = 30
    MAX_CORRECTION = 15  # Maximum speed adjustment for steering

    # Detection parameters
    MIN_WALL_HEIGHT_PIXELS = 100  # Minimum height to consider as wall
    MIN_WALL_WIDTH_PIXELS = 50
    WALL_CONFIDENCE_THRESHOLD = 0.5

    # Classes that might represent walls/large surfaces
    WALL_CLASSES = {'wall', 'door', 'refrigerator', 'bookcase', 'cabinet', 'tv'}

    def __init__(
        self,
        robot,
        object_detector: ObstacleDetector,
        depth_estimator: DepthEstimator,
        get_frame_fn,
        follow_side: str = "left"
    ):
        """
        Initialize visual wall following behavior.

        Args:
            robot: Robot controller instance with motor control methods
            object_detector: ObstacleDetector instance for detecting walls
            depth_estimator: DepthEstimator for measuring wall distance
            get_frame_fn: Function that returns current camera frame (BGR numpy array)
            follow_side: Which side to follow wall on ("left" or "right")
        """
        super().__init__("VisualWallFollowing")
        self.robot = robot
        self.object_detector = object_detector
        self.depth_estimator = depth_estimator
        self.get_frame = get_frame_fn
        self.follow_side = follow_side.lower()

        # State tracking
        self.state = "detecting"  # States: detecting, following, adjusting
        self.wall_detection_count = 0
        self.current_wall_distance_cm: Optional[float] = None

        # Thread safety
        self._lock = threading.Lock()

        # History for smoothing
        self.distance_history: List[float] = []
        self.max_history_size = 5

    def tick(self) -> BehaviorStatus:
        """Execute visual wall following."""
        try:
            # Get current camera frame
            frame = self.get_frame()
            if frame is None:
                self.status = BehaviorStatus.FAILURE
                return self.status

            frame_height, frame_width = frame.shape[:2]

            # Detect potential wall surfaces
            wall_distance = self._detect_wall(frame, frame_width, frame_height)

            if wall_distance is None:
                # No wall detected
                self.robot.stop()
                self.state = "detecting"
                with self._lock:
                    self.wall_detection_count = 0
                    self.current_wall_distance_cm = None
                    self.distance_history.clear()
                self.status = BehaviorStatus.FAILURE
                return self.status

            # Update wall detection state
            with self._lock:
                self.wall_detection_count += 1
                self.current_wall_distance_cm = wall_distance
                self.distance_history.append(wall_distance)
                if len(self.distance_history) > self.max_history_size:
                    self.distance_history.pop(0)

            # Need minimum detections to confirm wall
            if self.wall_detection_count < self.MIN_WALL_DETECTIONS:
                self.robot.set_speed(self.BASE_SPEED, self.BASE_SPEED)
                self.state = "detecting"
                self.status = BehaviorStatus.RUNNING
                return self.status

            # Use smoothed distance
            smoothed_distance = np.mean(self.distance_history)

            # Calculate distance error
            distance_error = smoothed_distance - self.TARGET_WALL_DISTANCE_CM

            # Determine control action
            if abs(distance_error) <= self.DISTANCE_TOLERANCE_CM:
                # Distance is good - move straight
                self.state = "following"
                self.robot.set_speed(self.BASE_SPEED, self.BASE_SPEED)
            else:
                # Need to adjust distance to wall
                self.state = "adjusting"

                # Calculate correction proportional to error
                correction_factor = min(abs(distance_error) / self.TARGET_WALL_DISTANCE_CM, 1.0)
                correction = int(self.MAX_CORRECTION * correction_factor)

                if self.follow_side == "left":
                    # Following wall on left side
                    if distance_error > 0:
                        # Too far from wall - turn left
                        left_speed = self.BASE_SPEED - correction
                        right_speed = self.BASE_SPEED + correction
                    else:
                        # Too close to wall - turn right
                        left_speed = self.BASE_SPEED + correction
                        right_speed = self.BASE_SPEED - correction
                else:
                    # Following wall on right side
                    if distance_error > 0:
                        # Too far from wall - turn right
                        left_speed = self.BASE_SPEED + correction
                        right_speed = self.BASE_SPEED - correction
                    else:
                        # Too close to wall - turn left
                        left_speed = self.BASE_SPEED - correction
                        right_speed = self.BASE_SPEED + correction

                self.robot.set_speed(left_speed, right_speed)

            self.status = BehaviorStatus.RUNNING
            return self.status

        except Exception as e:
            print(f"Visual wall following error: {e}")
            self.robot.stop()
            self.status = BehaviorStatus.FAILURE
            return self.status

    def _detect_wall(
        self,
        frame: np.ndarray,
        frame_width: int,
        frame_height: int
    ) -> Optional[float]:
        """
        Detect wall surface and estimate distance.

        Args:
            frame: Current camera frame
            frame_width: Frame width in pixels
            frame_height: Frame height in pixels

        Returns:
            Wall distance in cm, or None if no wall detected
        """
        try:
            # Detect objects
            detections, _ = self.object_detector.detect(frame, return_metrics=False)

            # Define region of interest based on which side we're following
            roi_start_x = 0 if self.follow_side == "left" else frame_width // 2
            roi_end_x = frame_width // 2 if self.follow_side == "left" else frame_width

            # Look for large vertical surfaces on the appropriate side
            wall_candidates = []

            for detection in detections:
                x1, y1, x2, y2 = detection.bbox
                width = x2 - x1
                height = y2 - y1
                center_x = (x1 + x2) / 2

                # Check if detection is on the correct side
                if not (roi_start_x <= center_x <= roi_end_x):
                    continue

                # Check size criteria for wall
                if height < self.MIN_WALL_HEIGHT_PIXELS or width < self.MIN_WALL_WIDTH_PIXELS:
                    continue

                # Check confidence
                if detection.confidence < self.WALL_CONFIDENCE_THRESHOLD:
                    continue

                # Estimate distance
                depth_result = self.depth_estimator.estimate_depth(
                    bbox=detection.bbox,
                    class_name=detection.class_name,
                    detection_confidence=detection.confidence,
                    frame=frame
                )

                # Convert meters to centimeters
                distance_cm = depth_result.distance_m * 100.0

                # Prefer explicit wall classes, but accept large objects
                is_explicit_wall = detection.class_name in self.WALL_CLASSES
                priority = 2 if is_explicit_wall else 1

                wall_candidates.append((distance_cm, priority, height))

            if not wall_candidates:
                return None

            # Select best wall candidate (prefer explicit walls, then largest)
            wall_candidates.sort(key=lambda x: (-x[1], -x[2]))
            best_distance = wall_candidates[0][0]

            return best_distance

        except Exception as e:
            print(f"Wall detection error: {e}")
            return None

    def reset(self):
        """Reset to initial state."""
        super().reset()
        self.state = "detecting"
        with self._lock:
            self.wall_detection_count = 0
            self.current_wall_distance_cm = None
            self.distance_history.clear()

    def get_debug_info(self) -> dict:
        """Get debug information about wall following state."""
        with self._lock:
            return {
                'state': self.state,
                'follow_side': self.follow_side,
                'current_wall_distance_cm': self.current_wall_distance_cm,
                'wall_detection_count': self.wall_detection_count,
                'distance_history_avg': np.mean(self.distance_history) if self.distance_history else None
            }
