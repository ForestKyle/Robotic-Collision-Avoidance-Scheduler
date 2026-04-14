"""
Simple obstacle detection using OpenCV contour detection.

Much faster than neural network-based detection (~10-20ms vs 150-200ms).
Detects obstacles without classification - just "obstacle at distance".
"""

import time
import threading
from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np
import cv2


@dataclass
class Detection:
    """
    Single object detection result.

    Attributes:
        class_id: Numeric class identifier
        class_name: Human-readable class name
        confidence: Detection confidence score (0.0 to 1.0)
        bbox: Bounding box as (x1, y1, x2, y2) in pixel coordinates
    """
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)

    def __repr__(self):
        return (f"Detection(class_name='{self.class_name}', "
                f"confidence={self.confidence:.2f}, bbox={self.bbox})")


@dataclass
class PerformanceMetrics:
    """
    Performance metrics for object detection.

    Attributes:
        inference_time_ms: Time spent in model inference
        preprocessing_time_ms: Time spent preprocessing frame
        postprocessing_time_ms: Time spent postprocessing results
        total_time_ms: Total detection time
        fps: Frames per second (instantaneous)
        avg_fps: Average FPS over recent frames
        frame_count: Total frames processed
    """
    inference_time_ms: float
    preprocessing_time_ms: float
    postprocessing_time_ms: float
    total_time_ms: float
    fps: float
    avg_fps: float
    frame_count: int

    def __repr__(self):
        return (f"PerformanceMetrics(total={self.total_time_ms:.1f}ms, "
                f"fps={self.fps:.1f}, avg_fps={self.avg_fps:.1f})")


class ObstacleDetector:
    """
    Fast obstacle detector using OpenCV contour detection.

    Detects obstacles based on edges/contours rather than ML classification.
    Returns Detection objects with class_name="obstacle" for compatibility.
    """

    def __init__(
        self,
        min_contour_area: int = 500,      # Minimum area to consider (pixels^2)
        max_contour_area: int = 100000,   # Maximum area (ignore huge blobs)
        blur_kernel: int = 5,              # Gaussian blur kernel size
        canny_low: int = 50,               # Canny edge detection low threshold
        canny_high: int = 150,             # Canny edge detection high threshold
        focal_length: float = 500.0,       # Camera focal length for distance
        known_width: float = 5.0,          # Reference object width in cm
    ):
        """
        Initialize obstacle detector.

        Args:
            min_contour_area: Minimum contour area to detect (filters noise)
            max_contour_area: Maximum contour area (filters background)
            blur_kernel: Gaussian blur kernel size (odd number)
            canny_low: Canny edge detector low threshold
            canny_high: Canny edge detector high threshold
            focal_length: Camera focal length in pixels (for distance estimation)
            known_width: Reference width of typical obstacle in cm
        """
        self.min_contour_area = min_contour_area
        self.max_contour_area = max_contour_area
        self.blur_kernel = blur_kernel
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.focal_length = focal_length
        self.known_width = known_width

        # Thread safety
        self._lock = threading.Lock()

        # Performance tracking
        self._frame_count = 0
        self._total_time = 0.0
        self._fps_history = []
        self._max_fps_history = 30

    def detect(
        self,
        frame: np.ndarray,
        return_metrics: bool = True
    ) -> Tuple[List[Detection], Optional[PerformanceMetrics]]:
        """
        Detect obstacles in frame using contour detection.

        Args:
            frame: Input frame (BGR format)
            return_metrics: Whether to return performance metrics

        Returns:
            Tuple of (list of Detection objects, PerformanceMetrics or None)
        """
        with self._lock:
            total_start = time.time()

            # Get frame dimensions
            orig_h, orig_w = frame.shape[:2]

            # Preprocessing
            preprocess_start = time.time()
            processed = self._preprocess(frame)
            preprocess_time = (time.time() - preprocess_start) * 1000

            # Find contours (this is our "inference")
            inference_start = time.time()
            contours = self._find_contours(processed)
            inference_time = (time.time() - inference_start) * 1000

            # Postprocessing - convert contours to detections
            postprocess_start = time.time()
            detections = self._postprocess(contours, orig_w, orig_h)
            postprocess_time = (time.time() - postprocess_start) * 1000

            # Calculate total time and FPS
            total_time = (time.time() - total_start) * 1000
            fps = 1000.0 / total_time if total_time > 0 else 0

            # Update tracking
            self._frame_count += 1
            self._total_time += total_time
            self._fps_history.append(fps)
            if len(self._fps_history) > self._max_fps_history:
                self._fps_history.pop(0)

            avg_fps = sum(self._fps_history) / len(self._fps_history)

            if return_metrics:
                metrics = PerformanceMetrics(
                    inference_time_ms=inference_time,
                    preprocessing_time_ms=preprocess_time,
                    postprocessing_time_ms=postprocess_time,
                    total_time_ms=total_time,
                    fps=fps,
                    avg_fps=avg_fps,
                    frame_count=self._frame_count
                )
                return detections, metrics

            return detections, None

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess frame for contour detection.

        Args:
            frame: Input BGR frame

        Returns:
            Processed binary edge image
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (self.blur_kernel, self.blur_kernel), 0)

        # Apply Canny edge detection
        edges = cv2.Canny(blurred, self.canny_low, self.canny_high)

        # Dilate edges to connect nearby edges
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=1)

        return dilated

    def _find_contours(self, edges: np.ndarray) -> List:
        """
        Find contours in edge image.

        Args:
            edges: Binary edge image

        Returns:
            List of contours
        """
        contours, _ = cv2.findContours(
            edges,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        return contours

    def _postprocess(
        self,
        contours: List,
        frame_w: int,
        frame_h: int
    ) -> List[Detection]:
        """
        Convert contours to Detection objects.

        Args:
            contours: List of contours from cv2.findContours
            frame_w: Frame width
            frame_h: Frame height

        Returns:
            List of Detection objects
        """
        detections = []

        for contour in contours:
            area = cv2.contourArea(contour)

            # Filter by area
            if area < self.min_contour_area or area > self.max_contour_area:
                continue

            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)

            # Calculate confidence based on contour solidity
            # (how "solid" the shape is - ratio of contour area to bounding rect area)
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0
            confidence = min(solidity, 0.99)  # Cap at 0.99

            # Create detection with class_name="obstacle"
            detection = Detection(
                class_id=0,
                class_name="obstacle",
                confidence=confidence,
                bbox=(x, y, x + w, y + h)
            )
            detections.append(detection)

        # Sort by area (largest first - closest obstacles)
        detections.sort(key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]), reverse=True)

        # Limit to top 10 obstacles
        return detections[:10]

    def estimate_distance(self, bbox: Tuple[int, int, int, int], frame_height: int = 480) -> float:
        """
        Estimate distance based on bbox size and position.

        Larger bbox + lower in frame = closer.
        No ML model needed - very fast.

        Args:
            bbox: Bounding box (x1, y1, x2, y2)
            frame_height: Frame height for position calculation

        Returns:
            Estimated distance in meters (approximate)
        """
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        area = width * height

        if area <= 0:
            return float('inf')

        # Distance based on area (larger = closer)
        # Calibrated for typical obstacles at 0.2m - 2m range
        # area ~50000 = very close (~0.2m), area ~500 = far (~2m)
        area_factor = min(area / 50000, 1.0)  # Normalize to 0-1

        # Position factor (bottom of frame = closer)
        y_center = (y1 + y2) / 2
        position_factor = y_center / frame_height  # 0 = top, 1 = bottom

        # Combine factors: more area + lower position = closer
        combined = (area_factor * 0.7) + (position_factor * 0.3)

        # Convert to distance: combined 1.0 = 0.2m, combined 0.0 = 2.5m
        distance_m = 2.5 - (combined * 2.3)
        distance_m = max(0.1, min(distance_m, 3.0))  # Clamp to 0.1-3m

        return distance_m

    def get_info(self) -> dict:
        """Get detector information."""
        return {
            'name': 'ObstacleDetector (Contour-based)',
            'min_contour_area': self.min_contour_area,
            'max_contour_area': self.max_contour_area,
            'blur_kernel': self.blur_kernel,
            'canny_thresholds': (self.canny_low, self.canny_high),
            'framework': 'OpenCV'
        }

    def reset_metrics(self):
        """Reset performance metrics."""
        with self._lock:
            self._frame_count = 0
            self._total_time = 0.0
            self._fps_history = []
