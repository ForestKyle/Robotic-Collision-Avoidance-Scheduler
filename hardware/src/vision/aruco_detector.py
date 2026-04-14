"""
ArUco marker detector for waypoint navigation.

Detects ArUco markers in camera frames to identify navigation waypoints.
Provides real-time marker detection with pose estimation and distance calculation.
"""

import os
import sys
import cv2
import numpy as np
import time
import threading
import traceback
import psutil
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
from enum import Enum

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from utils.debug_logger import get_logger

# Initialize logger for this module
logger = get_logger(__name__)


class ArucoDict(Enum):
    """Supported ArUco dictionary types."""
    DICT_4X4_50 = cv2.aruco.DICT_4X4_50
    DICT_5X5_50 = cv2.aruco.DICT_5X5_50
    DICT_6X6_50 = cv2.aruco.DICT_6X6_50


@dataclass
class MarkerDetection:
    """
    Single ArUco marker detection result.

    Attributes:
        marker_id: Unique marker identifier (0-49)
        corners: 4 corner points in image space [(x,y), ...], top-left clockwise
        center: Marker center point (x, y) in pixels
        distance_estimate: Estimated distance to marker in cm (based on marker size)
        rvec: Rotation vector (if pose estimation available)
        tvec: Translation vector in cm (if pose estimation available)
        confidence: Detection confidence score (0.0-1.0)
        detection_time: Timestamp when detected (seconds since epoch)
    """
    marker_id: int
    corners: np.ndarray  # Shape: (4, 2)
    center: Tuple[float, float]
    distance_estimate: float
    rvec: Optional[np.ndarray] = None
    tvec: Optional[np.ndarray] = None
    confidence: float = 1.0
    detection_time: float = 0.0


class ArUcoDetector:
    """
    Real-time ArUco marker detector optimized for waypoint navigation.

    Features:
    - Multiple dictionary support (4x4, 5x5, 6x6)
    - Distance estimation from marker size
    - Optional 3D pose estimation with camera calibration
    - Confidence filtering for reliable detections
    - Performance tracking for real-time operation
    - Thread-safe implementation
    - Visualization tools for debugging

    The detector is optimized for ~10ms detection time on typical hardware.
    Use 4x4 markers for fastest detection, 6x6 for more robust detection.

    Example:
        >>> detector = ArUcoDetector(marker_size_cm=10.0)
        >>> frame = camera.read()
        >>> markers = detector.detect(frame)
        >>> for marker in markers:
        ...     print(f"Marker {marker.marker_id} at {marker.distance_estimate:.1f}cm")
        >>> vis_frame = detector.visualize(frame, markers)
    """

    def __init__(
        self,
        dictionary: ArucoDict = ArucoDict.DICT_4X4_50,
        marker_size_cm: float = 10.0,
        camera_matrix: Optional[np.ndarray] = None,
        dist_coeffs: Optional[np.ndarray] = None,
        min_confidence: float = 0.3,
        enable_pose: bool = True
    ):
        """
        Initialize ArUco detector.

        Args:
            dictionary: ArUco dictionary type to use
            marker_size_cm: Physical size of markers in centimeters (for distance estimation)
            camera_matrix: 3x3 camera intrinsic matrix (for pose estimation)
            dist_coeffs: Camera distortion coefficients (for pose estimation)
            min_confidence: Minimum confidence threshold (0.0-1.0) for valid detections
            enable_pose: Enable 3D pose estimation if calibration available

        Notes:
            - DICT_4X4_50: Fastest detection, 50 unique markers, less robust
            - DICT_5X5_50: Balanced speed and robustness
            - DICT_6X6_50: Most robust, slightly slower detection

            For pose estimation, provide camera_matrix and dist_coeffs from calibration.
            Without calibration, only 2D detection and distance estimation available.
        """
        logger.info("=" * 80)
        logger.info("Initializing ArUcoDetector")
        logger.info(f"  Dictionary: {dictionary.name} ({dictionary.value})")
        logger.info(f"  Marker size: {marker_size_cm} cm")
        logger.info(f"  Min confidence: {min_confidence}")
        logger.info(f"  Enable pose estimation: {enable_pose}")
        logger.info(f"  Camera calibration: {'provided' if camera_matrix is not None else 'not provided'}")

        try:
            # ArUco setup - support both old and new OpenCV API
            logger.debug(f"Loading ArUco dictionary: {dictionary.name}")
            self.dictionary = cv2.aruco.getPredefinedDictionary(dictionary.value)
            logger.debug(f"Dictionary loaded successfully")

            # Detect OpenCV ArUco API version
            # OpenCV 4.7+ uses ArucoDetector class, older uses detectMarkers function
            logger.debug("Detecting OpenCV ArUco API version...")
            try:
                # Try new API (OpenCV 4.7+)
                self.parameters = cv2.aruco.DetectorParameters()
                self.detector = cv2.aruco.ArucoDetector(self.dictionary, self.parameters)
                self._use_new_api = True
                logger.info("Using new ArUco API (OpenCV 4.7+)")
            except AttributeError:
                # Fall back to old API (OpenCV < 4.7)
                self.parameters = cv2.aruco.DetectorParameters_create()
                self.detector = None
                self._use_new_api = False
                logger.info("Using legacy ArUco API (OpenCV < 4.7)")

            # Optimize detection parameters for speed
            logger.debug("Configuring detection parameters for speed optimization...")
            self.parameters.adaptiveThreshWinSizeMin = 3
            self.parameters.adaptiveThreshWinSizeMax = 23
            self.parameters.adaptiveThreshWinSizeStep = 10
            self.parameters.minMarkerPerimeterRate = 0.03
            self.parameters.maxMarkerPerimeterRate = 4.0
            self.parameters.polygonalApproxAccuracyRate = 0.03
            self.parameters.minCornerDistanceRate = 0.05
            self.parameters.minDistanceToBorder = 3
            logger.debug("  adaptiveThreshWinSize: 3-23 (step 10)")
            logger.debug(f"  minMarkerPerimeterRate: {self.parameters.minMarkerPerimeterRate}")
            logger.debug(f"  maxMarkerPerimeterRate: {self.parameters.maxMarkerPerimeterRate}")

            # Detection settings
            self.marker_size_cm = marker_size_cm
            self.min_confidence = min_confidence
            self.enable_pose = enable_pose

            # Camera calibration (optional)
            self.camera_matrix = camera_matrix
            self.dist_coeffs = dist_coeffs
            self.has_calibration = (camera_matrix is not None and dist_coeffs is not None)

            if self.has_calibration:
                logger.info("Camera calibration available:")
                logger.debug(f"  Camera matrix shape: {camera_matrix.shape}")
                logger.debug(f"  Camera matrix:\n{camera_matrix}")
                logger.debug(f"  Distortion coeffs: {dist_coeffs.flatten()}")
                if not enable_pose:
                    logger.warning("Camera calibration provided but pose estimation is disabled")
            else:
                logger.info("No camera calibration - using distance estimation only")

            # Performance tracking
            self._detection_times: List[float] = []
            self._max_time_samples = 100
            logger.debug(f"Performance tracking initialized (max samples: {self._max_time_samples})")

            # Thread safety
            self._lock = threading.Lock()
            logger.debug("Thread lock initialized")

            # Statistics
            self._total_detections = 0
            self._filtered_detections = 0

            # Get system info
            memory = psutil.virtual_memory()
            logger.info(f"System memory: {memory.total / (1024**3):.2f}GB total, "
                       f"{memory.available / (1024**3):.2f}GB available ({memory.percent}% used)")

            logger.info("ArUcoDetector initialization complete")
            logger.info("=" * 80)

        except Exception as e:
            logger.error(f"Failed to initialize ArUcoDetector: {e}")
            logger.error(f"Traceback:\n{traceback.format_exc()}")
            raise

    def detect(self, frame: np.ndarray) -> List[MarkerDetection]:
        """
        Detect ArUco markers in frame.

        Args:
            frame: Input BGR image from camera

        Returns:
            List of detected markers sorted by distance (closest first)

        Performance:
            Typical detection time: 5-15ms depending on frame size and marker count

        Thread Safety:
            This method is thread-safe and can be called from multiple threads.
        """
        logger.debug(f"detect() called with frame shape: {frame.shape if frame is not None else 'None'}")

        try:
            if frame is None:
                logger.error("detect() received None frame!")
                return []

            if frame.size == 0:
                logger.error("detect() received empty frame!")
                return []

            logger.debug(f"Frame valid: shape={frame.shape}, dtype={frame.dtype}")

            start_time = time.perf_counter()

            # Convert to grayscale for detection
            logger.debug("Converting frame to grayscale...")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            logger.debug(f"Grayscale frame: shape={gray.shape}, dtype={gray.dtype}")

            # Apply CLAHE preprocessing for better detection in varying lighting
            logger.debug("Applying CLAHE preprocessing...")
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)

            # Detect markers using appropriate API
            logger.debug(f"Running marker detection (API: {'new' if self._use_new_api else 'old'})...")
            with self._lock:
                if self._use_new_api:
                    # OpenCV 4.7+ API
                    corners, ids, rejected = self.detector.detectMarkers(gray)
                else:
                    # OpenCV < 4.7 API
                    corners, ids, rejected = cv2.aruco.detectMarkers(
                        gray,
                        self.dictionary,
                        parameters=self.parameters
                    )

            # Track performance
            detection_time = (time.perf_counter() - start_time) * 1000  # ms
            self._update_performance(detection_time)
            logger.debug(f"Marker detection completed in {detection_time:.2f}ms")

            # No markers detected
            if ids is None or len(ids) == 0:
                logger.debug(f"No markers detected (rejected candidates: {len(rejected) if rejected is not None else 0})")
                return []

            logger.info(f"Detected {len(ids)} marker(s), {len(rejected) if rejected is not None else 0} rejected")

            # Process detections
            markers = []
            current_time = time.time()
            filtered_count = 0

            for i, marker_id in enumerate(ids.flatten()):
                marker_corners = corners[i][0]  # Shape: (4, 2)
                logger.debug(f"Processing marker ID={marker_id}")

                # Calculate center
                center = marker_corners.mean(axis=0)
                logger.debug(f"  Center: ({center[0]:.1f}, {center[1]:.1f})")

                # Estimate distance from marker size
                distance_est = self._estimate_distance(marker_corners)
                logger.debug(f"  Distance estimate: {distance_est:.1f} cm")

                # Calculate confidence based on corner quality
                confidence = self._calculate_confidence(marker_corners)
                logger.debug(f"  Confidence: {confidence:.3f}")

                # Filter low-confidence detections
                if confidence < self.min_confidence:
                    logger.debug(f"  FILTERED: confidence {confidence:.3f} < threshold {self.min_confidence}")
                    filtered_count += 1
                    with self._lock:
                        self._filtered_detections += 1
                    continue

                # 3D pose estimation (if enabled and calibration available)
                rvec, tvec = None, None
                if self.enable_pose and self.has_calibration:
                    logger.debug("  Estimating 3D pose...")
                    rvec, tvec = self._estimate_pose(marker_corners)
                    # Update distance from pose if available
                    if tvec is not None:
                        # tvec[2] is distance along camera z-axis
                        pose_distance = float(tvec[2][0])
                        logger.debug(f"    Pose-based distance: {pose_distance:.1f} cm (vs size-based: {distance_est:.1f} cm)")
                        distance_est = pose_distance
                    else:
                        logger.debug("    Pose estimation failed, using size-based distance")

                marker = MarkerDetection(
                    marker_id=int(marker_id),
                    corners=marker_corners.copy(),
                    center=(float(center[0]), float(center[1])),
                    distance_estimate=distance_est,
                    rvec=rvec,
                    tvec=tvec,
                    confidence=confidence,
                    detection_time=current_time
                )

                markers.append(marker)
                logger.debug(f"  Added marker: ID={marker_id}, dist={distance_est:.1f}cm, conf={confidence:.3f}")

                with self._lock:
                    self._total_detections += 1

            # Sort by distance (closest first) for navigation priority
            markers.sort(key=lambda m: m.distance_estimate)
            logger.debug(f"Markers sorted by distance: {[f'ID{m.marker_id}({m.distance_estimate:.0f}cm)' for m in markers]}")

            logger.info(f"Marker detection complete: {len(markers)} valid, {filtered_count} filtered, "
                       f"time={detection_time:.2f}ms")

            return markers

        except Exception as e:
            logger.error(f"Marker detection failed: {e}")
            logger.error(f"Traceback:\n{traceback.format_exc()}")
            return []

    def _estimate_distance(self, corners: np.ndarray) -> float:
        """
        Estimate distance to marker based on apparent size.

        Uses pinhole camera model: distance = (real_size * focal_length) / pixel_size

        Args:
            corners: Marker corners in image space (4, 2)

        Returns:
            Estimated distance in cm
        """
        # Calculate marker perimeter in pixels
        perimeter = 0.0
        for i in range(4):
            p1 = corners[i]
            p2 = corners[(i + 1) % 4]
            perimeter += np.linalg.norm(p2 - p1)

        # Average side length
        avg_side_pixels = perimeter / 4.0

        # Avoid division by zero
        if avg_side_pixels < 1.0:
            return 1000.0  # Very far away

        # Simple distance estimation (assumes calibrated focal length ~500 pixels)
        # This is a rough estimate - use pose estimation for accuracy
        focal_length_approx = 500.0  # Typical webcam focal length in pixels
        distance = (self.marker_size_cm * focal_length_approx) / avg_side_pixels

        # Clamp to reasonable range (5cm to 500cm)
        distance = np.clip(distance, 5.0, 500.0)

        return float(distance)

    def _estimate_pose(self, corners: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Estimate 3D pose of marker using camera calibration.

        Args:
            corners: Marker corners in image space (4, 2)

        Returns:
            Tuple of (rotation_vector, translation_vector) or (None, None) if failed

            - rvec: Rotation vector (3, 1) - orientation in camera frame
            - tvec: Translation vector (3, 1) in cm - position in camera frame
              tvec[0]: x position (right positive)
              tvec[1]: y position (down positive)
              tvec[2]: z position (forward positive) - distance to marker
        """
        if not self.has_calibration:
            return None, None

        # Define 3D coordinates of marker corners (centered at origin)
        half_size = self.marker_size_cm / 2.0
        object_points = np.array([
            [-half_size,  half_size, 0],  # Top-left
            [ half_size,  half_size, 0],  # Top-right
            [ half_size, -half_size, 0],  # Bottom-right
            [-half_size, -half_size, 0],  # Bottom-left
        ], dtype=np.float32)

        try:
            # Solve PnP problem
            success, rvec, tvec = cv2.solvePnP(
                object_points,
                corners.astype(np.float32),
                self.camera_matrix,
                self.dist_coeffs,
                flags=cv2.SOLVEPNP_IPPE_SQUARE
            )

            if success:
                return rvec, tvec
            else:
                return None, None

        except cv2.error:
            return None, None

    def _calculate_confidence(self, corners: np.ndarray) -> float:
        """
        Calculate detection confidence based on corner geometry.

        Good detections have:
        - Square-like shape (similar side lengths)
        - Reasonable size (not too small)
        - Convex quadrilateral

        Args:
            corners: Marker corners (4, 2)

        Returns:
            Confidence score 0.0-1.0
        """
        # Calculate side lengths
        sides = []
        for i in range(4):
            p1 = corners[i]
            p2 = corners[(i + 1) % 4]
            sides.append(np.linalg.norm(p2 - p1))

        sides = np.array(sides)

        # Confidence from size (prefer larger markers)
        avg_side = sides.mean()
        size_confidence = min(avg_side / 100.0, 1.0)  # Normalized to 100 pixels

        # Confidence from square-ness (uniform side lengths)
        if avg_side > 0:
            side_variance = sides.std() / avg_side
            square_confidence = np.exp(-side_variance * 5)  # Decay with variance
        else:
            square_confidence = 0.0

        # Confidence from convexity (cross product of diagonal vectors)
        diag1 = corners[2] - corners[0]
        diag2 = corners[3] - corners[1]
        cross = abs(np.cross(diag1, diag2))
        area = cross / 2.0
        expected_area = avg_side * avg_side
        if expected_area > 0:
            convex_confidence = min(area / expected_area, 1.0)
        else:
            convex_confidence = 0.0

        # Combined confidence (weighted average)
        confidence = (
            0.3 * size_confidence +
            0.4 * square_confidence +
            0.3 * convex_confidence
        )

        return float(np.clip(confidence, 0.0, 1.0))

    def visualize(
        self,
        frame: np.ndarray,
        markers: List[MarkerDetection],
        show_pose: bool = True,
        show_distance: bool = True,
        show_id: bool = True
    ) -> np.ndarray:
        """
        Draw detected markers on frame for visualization.

        Args:
            frame: Input BGR image
            markers: List of detected markers
            show_pose: Draw 3D pose axes (requires pose estimation)
            show_distance: Show distance text
            show_id: Show marker ID text

        Returns:
            Annotated frame (copy of input)
        """
        vis_frame = frame.copy()

        for marker in markers:
            corners = marker.corners.astype(np.int32)

            # Draw marker boundary
            cv2.polylines(vis_frame, [corners], True, (0, 255, 0), 2)

            # Draw corners
            for corner in corners:
                cv2.circle(vis_frame, tuple(corner), 4, (0, 0, 255), -1)

            # Draw center
            center = tuple(np.int32(marker.center))
            cv2.circle(vis_frame, center, 5, (255, 0, 0), -1)

            # Show marker ID
            if show_id:
                text = f"ID:{marker.marker_id}"
                cv2.putText(
                    vis_frame, text,
                    (center[0] - 30, center[1] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2
                )

            # Show distance
            if show_distance:
                dist_text = f"{marker.distance_estimate:.1f}cm"
                cv2.putText(
                    vis_frame, dist_text,
                    (center[0] - 30, center[1] + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2
                )

            # Draw 3D pose axes
            if show_pose and marker.rvec is not None and marker.tvec is not None:
                if self.has_calibration:
                    self._draw_pose_axes(vis_frame, marker.rvec, marker.tvec)

        # Draw performance info
        avg_time = self.get_average_detection_time()
        perf_text = f"Detection: {avg_time:.1f}ms"
        cv2.putText(
            vis_frame, perf_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
        )

        return vis_frame

    def _draw_pose_axes(self, frame: np.ndarray, rvec: np.ndarray, tvec: np.ndarray):
        """
        Draw 3D coordinate axes for marker pose.

        Args:
            frame: Image to draw on
            rvec: Rotation vector
            tvec: Translation vector
        """
        # Axis length (same as marker size)
        axis_length = self.marker_size_cm

        # Define axis points in 3D
        axis_points = np.float32([
            [0, 0, 0],              # Origin
            [axis_length, 0, 0],    # X-axis (red)
            [0, axis_length, 0],    # Y-axis (green)
            [0, 0, axis_length]     # Z-axis (blue)
        ])

        # Project 3D points to 2D
        img_points, _ = cv2.projectPoints(
            axis_points,
            rvec, tvec,
            self.camera_matrix,
            self.dist_coeffs
        )

        img_points = img_points.astype(np.int32).reshape(-1, 2)
        origin = tuple(img_points[0])

        # Draw axes
        cv2.line(frame, origin, tuple(img_points[1]), (0, 0, 255), 3)  # X: Red
        cv2.line(frame, origin, tuple(img_points[2]), (0, 255, 0), 3)  # Y: Green
        cv2.line(frame, origin, tuple(img_points[3]), (255, 0, 0), 3)  # Z: Blue

    def _update_performance(self, detection_time_ms: float):
        """Track detection performance."""
        with self._lock:
            self._detection_times.append(detection_time_ms)
            if len(self._detection_times) > self._max_time_samples:
                self._detection_times.pop(0)

    def get_average_detection_time(self) -> float:
        """
        Get average detection time over recent detections.

        Returns:
            Average detection time in milliseconds
        """
        with self._lock:
            if not self._detection_times:
                return 0.0
            return float(np.mean(self._detection_times))

    def get_detection_stats(self) -> Dict[str, float]:
        """
        Get detection statistics.

        Returns:
            Dictionary with performance metrics:
            - avg_time_ms: Average detection time
            - max_time_ms: Maximum detection time
            - min_time_ms: Minimum detection time
            - total_detections: Total markers detected
            - filtered_detections: Detections filtered by confidence
            - filter_rate: Percentage of detections filtered
        """
        with self._lock:
            if not self._detection_times:
                return {
                    'avg_time_ms': 0.0,
                    'max_time_ms': 0.0,
                    'min_time_ms': 0.0,
                    'total_detections': self._total_detections,
                    'filtered_detections': self._filtered_detections,
                    'filter_rate': 0.0
                }

            total = self._total_detections + self._filtered_detections
            filter_rate = (self._filtered_detections / total * 100) if total > 0 else 0.0

            return {
                'avg_time_ms': float(np.mean(self._detection_times)),
                'max_time_ms': float(np.max(self._detection_times)),
                'min_time_ms': float(np.min(self._detection_times)),
                'total_detections': self._total_detections,
                'filtered_detections': self._filtered_detections,
                'filter_rate': filter_rate
            }

    def reset_stats(self):
        """Reset performance statistics."""
        with self._lock:
            self._detection_times.clear()
            self._total_detections = 0
            self._filtered_detections = 0

    def set_marker_size(self, size_cm: float):
        """
        Update marker size for distance estimation.

        Args:
            size_cm: New marker size in centimeters
        """
        with self._lock:
            self.marker_size_cm = size_cm

    def set_confidence_threshold(self, threshold: float):
        """
        Update minimum confidence threshold.

        Args:
            threshold: New threshold (0.0-1.0)
        """
        threshold = np.clip(threshold, 0.0, 1.0)
        with self._lock:
            self.min_confidence = threshold

    def set_camera_calibration(
        self,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray
    ):
        """
        Update camera calibration parameters.

        Args:
            camera_matrix: 3x3 camera intrinsic matrix
            dist_coeffs: Camera distortion coefficients
        """
        with self._lock:
            self.camera_matrix = camera_matrix.copy()
            self.dist_coeffs = dist_coeffs.copy()
            self.has_calibration = True

    def get_marker_by_id(
        self,
        markers: List[MarkerDetection],
        marker_id: int
    ) -> Optional[MarkerDetection]:
        """
        Find specific marker by ID from detection list.

        Args:
            markers: List of detected markers
            marker_id: Target marker ID

        Returns:
            MarkerDetection if found, None otherwise
        """
        for marker in markers:
            if marker.marker_id == marker_id:
                return marker
        return None

    def get_closest_marker(
        self,
        markers: List[MarkerDetection]
    ) -> Optional[MarkerDetection]:
        """
        Get closest detected marker.

        Args:
            markers: List of detected markers (should be pre-sorted by distance)

        Returns:
            Closest MarkerDetection or None if list empty
        """
        return markers[0] if markers else None
