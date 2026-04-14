"""
Monocular depth estimation for obstacle distance measurement.

This module provides depth estimation using size-based calculations and optional
MiDaS integration for general depth maps. Optimized for 0.5-3m range accuracy
with <20ms performance target.
"""

import os
import sys
import cv2
import numpy as np
import time
import threading
import traceback
import psutil
from typing import Dict, Tuple, Optional, Any
from dataclasses import dataclass
from enum import Enum

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from utils.debug_logger import get_logger

# Initialize logger for this module
logger = get_logger(__name__)


class DepthMethod(Enum):
    """Depth estimation methods."""
    SIZE_BASED = "size_based"
    MIDAS = "midas"
    HYBRID = "hybrid"


@dataclass
class DepthEstimate:
    """Container for depth estimation results."""
    distance_m: float
    confidence: float
    method: DepthMethod
    warnings: list[str]
    computation_time_ms: float

    def __str__(self) -> str:
        """String representation of depth estimate."""
        warn_str = f" (warnings: {', '.join(self.warnings)})" if self.warnings else ""
        return (f"Distance: {self.distance_m:.2f}m, "
                f"Confidence: {self.confidence:.2f}, "
                f"Method: {self.method.value}, "
                f"Time: {self.computation_time_ms:.1f}ms{warn_str}")


class ObjectCalibration:
    """Calibration data for common object types."""

    # Object heights in meters (typical values)
    OBJECT_HEIGHTS = {
        # People
        'person': 1.70,
        'child': 1.20,

        # Furniture
        'chair': 0.90,
        'couch': 0.85,
        'table': 0.75,
        'dining table': 0.75,
        'desk': 0.75,
        'bed': 0.60,
        'bench': 0.45,

        # Electronics
        'tv': 0.70,
        'laptop': 0.35,
        'monitor': 0.45,

        # Household items
        'refrigerator': 1.70,
        'oven': 0.90,
        'microwave': 0.35,
        'sink': 0.90,
        'toilet': 0.75,

        # Animals
        'dog': 0.60,
        'cat': 0.30,
        'bird': 0.15,

        # Vehicles
        'bicycle': 1.10,
        'car': 1.50,
        'motorcycle': 1.20,
        'bus': 3.00,
        'truck': 2.50,

        # Sports
        'sports ball': 0.22,
        'baseball bat': 0.85,
        'tennis racket': 0.68,

        # Containers
        'bottle': 0.25,
        'wine glass': 0.20,
        'cup': 0.10,
        'bowl': 0.08,
        'vase': 0.30,
        'potted plant': 0.40,
        'backpack': 0.45,
        'handbag': 0.30,
        'suitcase': 0.70,

        # Other
        'book': 0.24,
        'clock': 0.30,
        'umbrella': 0.90,
        'stop sign': 0.75,
        'fire hydrant': 0.80,
        'parking meter': 1.20,
    }

    # Confidence weights for different object types
    CONFIDENCE_WEIGHTS = {
        'person': 0.95,
        'chair': 0.85,
        'table': 0.80,
        'dining table': 0.80,
        'car': 0.90,
        'bicycle': 0.85,
        'stop sign': 0.95,
        'fire hydrant': 0.95,
    }

    # Default confidence for objects not in weights
    DEFAULT_CONFIDENCE = 0.70

    # Height variation (standard deviation as fraction of mean)
    HEIGHT_VARIATION = {
        'person': 0.10,  # People vary more
        'child': 0.15,
        'dog': 0.20,
        'cat': 0.15,
    }

    DEFAULT_VARIATION = 0.05  # 5% for manufactured objects

    @classmethod
    def get_object_height(cls, class_name: str) -> Optional[float]:
        """
        Get calibrated height for object class.

        Args:
            class_name: Object class name (e.g., 'person', 'chair')

        Returns:
            Height in meters, or None if unknown
        """
        return cls.OBJECT_HEIGHTS.get(class_name.lower())

    @classmethod
    def get_confidence_weight(cls, class_name: str) -> float:
        """
        Get confidence weight for object class.

        Args:
            class_name: Object class name

        Returns:
            Confidence weight (0-1)
        """
        return cls.CONFIDENCE_WEIGHTS.get(class_name.lower(), cls.DEFAULT_CONFIDENCE)

    @classmethod
    def get_height_variation(cls, class_name: str) -> float:
        """
        Get height variation for object class.

        Args:
            class_name: Object class name

        Returns:
            Standard deviation as fraction of mean height
        """
        return cls.HEIGHT_VARIATION.get(class_name.lower(), cls.DEFAULT_VARIATION)


class DepthEstimator:
    """
    Monocular depth estimator using size-based calculations.

    This class provides depth estimation for detected objects using the inverse
    relationship between object size and distance. Optimized for robotics
    applications requiring real-time performance (<20ms) and accuracy in the
    0.5-3m range.

    Thread-safe implementation with optional MiDaS integration for general
    depth maps.

    Example:
        >>> estimator = DepthEstimator(focal_length=615.0, image_width=640)
        >>> bbox = [100, 150, 200, 400]  # [x1, y1, x2, y2]
        >>> result = estimator.estimate_depth(bbox, 'person', detection_confidence=0.85)
        >>> print(f"Distance: {result.distance_m:.2f}m, Confidence: {result.confidence:.2f}")
    """

    # Distance thresholds
    MIN_DISTANCE = 0.2  # Minimum reliable distance (m)
    MAX_DISTANCE = 5.0  # Maximum reliable distance (m)
    OPTIMAL_MIN = 0.5   # Optimal range start (m)
    OPTIMAL_MAX = 3.0   # Optimal range end (m)

    # Size thresholds (pixels)
    MIN_PIXEL_HEIGHT = 10   # Minimum object height in pixels
    MAX_PIXEL_HEIGHT = 1000  # Maximum object height in pixels

    # Confidence thresholds
    MIN_CONFIDENCE = 0.1
    HIGH_CONFIDENCE = 0.8

    def __init__(
        self,
        focal_length: float = 615.0,
        image_width: int = 640,
        image_height: int = 480,
        use_midas: bool = False,
        midas_model: str = 'MiDaS_small',
        calibration: Optional[ObjectCalibration] = None
    ):
        """
        Initialize depth estimator.

        Args:
            focal_length: Camera focal length in pixels (default for Pi Camera V2)
            image_width: Image width in pixels
            image_height: Image height in pixels
            use_midas: Whether to use MiDaS for depth maps (slower but more general)
            midas_model: MiDaS model variant ('MiDaS_small', 'DPT_Hybrid', etc.)
            calibration: Custom calibration data (uses default if None)
        """
        logger.info("=" * 80)
        logger.info("Initializing DepthEstimator")
        logger.info(f"  Focal length: {focal_length} px")
        logger.info(f"  Image size: {image_width}x{image_height}")
        logger.info(f"  Use MiDaS: {use_midas}")
        if use_midas:
            logger.info(f"  MiDaS model: {midas_model}")
        logger.info(f"  Custom calibration: {'provided' if calibration is not None else 'using default'}")

        try:
            self.focal_length = focal_length
            self.image_width = image_width
            self.image_height = image_height
            self.calibration = calibration or ObjectCalibration()

            if calibration is None:
                logger.debug(f"Using default calibration with {len(ObjectCalibration.OBJECT_HEIGHTS)} object classes")
                logger.debug(f"  Sample classes: {list(ObjectCalibration.OBJECT_HEIGHTS.keys())[:10]}")

            # Thread safety
            self._lock = threading.Lock()
            logger.debug("Thread lock initialized")

            # Performance tracking
            self._performance_stats = {
                'total_estimates': 0,
                'avg_time_ms': 0.0,
                'max_time_ms': 0.0,
                'min_time_ms': float('inf'),
                'method_counts': {method: 0 for method in DepthMethod},
            }
            logger.debug("Performance tracking initialized")

            # MiDaS model (optional)
            self._midas_model = None
            self._midas_transform = None
            self._use_midas = use_midas

            # Get system info
            memory = psutil.virtual_memory()
            logger.info(f"System memory: {memory.total / (1024**3):.2f}GB total, "
                       f"{memory.available / (1024**3):.2f}GB available ({memory.percent}% used)")

            if use_midas:
                logger.info("Initializing MiDaS model...")
                self._init_midas(midas_model)
            else:
                logger.info("MiDaS disabled - using size-based depth estimation only")

            logger.info("DepthEstimator initialization complete")
            logger.info("=" * 80)

        except Exception as e:
            logger.error(f"Failed to initialize DepthEstimator: {e}")
            logger.error(f"Traceback:\n{traceback.format_exc()}")
            raise

    def _init_midas(self, model_name: str) -> None:
        """
        Initialize MiDaS depth estimation model.

        Args:
            model_name: MiDaS model variant name
        """
        logger.debug(f"_init_midas() called with model: {model_name}")

        try:
            logger.debug("Importing PyTorch...")
            import torch
            logger.info(f"PyTorch version: {torch.__version__}")
            logger.info(f"CUDA available: {torch.cuda.is_available()}")
            if torch.cuda.is_available():
                logger.info(f"CUDA device: {torch.cuda.get_device_name(0)}")

            # Load MiDaS model
            logger.info(f"Loading MiDaS model '{model_name}' from torch.hub...")
            load_start = time.time()

            if model_name == 'MiDaS_small':
                self._midas_model = torch.hub.load('intel-isl/MiDaS', 'MiDaS_small')
            elif model_name == 'DPT_Hybrid':
                self._midas_model = torch.hub.load('intel-isl/MiDaS', 'DPT_Hybrid')
            else:
                self._midas_model = torch.hub.load('intel-isl/MiDaS', model_name)

            load_time = (time.time() - load_start) * 1000
            logger.info(f"Model loaded in {load_time:.2f}ms")

            # Get transform
            logger.debug("Loading MiDaS transforms...")
            midas_transforms = torch.hub.load('intel-isl/MiDaS', 'transforms')
            if model_name == 'MiDaS_small':
                self._midas_transform = midas_transforms.small_transform
                logger.debug("Using small_transform")
            else:
                self._midas_transform = midas_transforms.dpt_transform
                logger.debug("Using dpt_transform")

            # Set to eval mode
            logger.debug("Setting model to eval mode...")
            self._midas_model.eval()

            # Move to GPU if available
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            logger.info(f"Moving model to device: {device}")
            self._midas_model.to(device)

            logger.info(f"MiDaS model '{model_name}' initialized successfully on {device}")

        except ImportError as e:
            logger.error(f"PyTorch not available: {e}")
            logger.warning("MiDaS disabled - falling back to size-based depth only")
            self._use_midas = False
        except Exception as e:
            logger.error(f"Failed to initialize MiDaS: {e}")
            logger.error(f"Traceback:\n{traceback.format_exc()}")
            logger.warning("MiDaS disabled - falling back to size-based depth only")
            self._use_midas = False

    def estimate_depth(
        self,
        bbox: tuple[int, int, int, int],
        class_name: str,
        detection_confidence: float = 1.0,
        frame: Optional[np.ndarray] = None,
        method: DepthMethod = DepthMethod.SIZE_BASED
    ) -> DepthEstimate:
        """
        Estimate depth for a detected object.

        Args:
            bbox: Bounding box as (x1, y1, x2, y2) in pixels
            class_name: Object class name (e.g., 'person', 'chair')
            detection_confidence: Confidence of object detection (0-1)
            frame: Optional frame for MiDaS depth estimation
            method: Depth estimation method to use

        Returns:
            DepthEstimate containing distance, confidence, and metadata

        Raises:
            ValueError: If bbox is invalid or class unknown
        """
        logger.debug(f"estimate_depth() called for '{class_name}' at bbox={bbox}, method={method.value}")

        try:
            start_time = time.perf_counter()
            warnings = []

            # Validate inputs
            x1, y1, x2, y2 = bbox
            if x1 >= x2 or y1 >= y2:
                logger.error(f"Invalid bounding box: {bbox} (x1 >= x2 or y1 >= y2)")
                raise ValueError(f"Invalid bounding box: {bbox}")

            # Calculate pixel dimensions
            pixel_width = x2 - x1
            pixel_height = y2 - y1
            logger.debug(f"  Pixel dimensions: {pixel_width}x{pixel_height}")
            logger.debug(f"  Detection confidence: {detection_confidence:.3f}")

            # Check if object is partially visible
            if x1 <= 0 or y1 <= 0 or x2 >= self.image_width or y2 >= self.image_height:
                logger.warning(f"Object partially out of frame: bbox={bbox}, image_size={self.image_width}x{self.image_height}")
                warnings.append("Object partially out of frame")

            # Select estimation method
            logger.debug(f"Selecting depth estimation method: {method.value}")

            if method == DepthMethod.SIZE_BASED or (method == DepthMethod.HYBRID and frame is None):
                logger.debug("Using SIZE_BASED method")
                distance, confidence = self._estimate_size_based(
                    class_name, pixel_height, pixel_width, detection_confidence, warnings
                )
                actual_method = DepthMethod.SIZE_BASED
                logger.debug(f"  SIZE_BASED result: distance={distance:.2f}m, confidence={confidence:.3f}")

            elif method == DepthMethod.MIDAS and self._use_midas and frame is not None:
                logger.debug("Using MIDAS method")
                distance, confidence = self._estimate_midas(
                    bbox, frame, class_name, detection_confidence, warnings
                )
                actual_method = DepthMethod.MIDAS
                logger.debug(f"  MIDAS result: distance={distance:.2f}m, confidence={confidence:.3f}")

            elif method == DepthMethod.HYBRID and self._use_midas and frame is not None:
                logger.debug("Using HYBRID method (combining SIZE_BASED + MIDAS)")
                # Combine both methods
                size_dist, size_conf = self._estimate_size_based(
                    class_name, pixel_height, pixel_width, detection_confidence, warnings
                )
                logger.debug(f"  SIZE_BASED: distance={size_dist:.2f}m, confidence={size_conf:.3f}")

                midas_dist, midas_conf = self._estimate_midas(
                    bbox, frame, class_name, detection_confidence, warnings
                )
                logger.debug(f"  MIDAS: distance={midas_dist:.2f}m, confidence={midas_conf:.3f}")

                # Weighted average based on confidence
                total_conf = size_conf + midas_conf
                distance = (size_dist * size_conf + midas_dist * midas_conf) / total_conf
                confidence = min(1.0, (size_conf + midas_conf) / 2)
                actual_method = DepthMethod.HYBRID
                logger.debug(f"  HYBRID result: distance={distance:.2f}m, confidence={confidence:.3f}")

            else:
                logger.debug(f"Fallback to SIZE_BASED (requested={method.value}, frame={'present' if frame is not None else 'None'}, midas={self._use_midas})")
                # Fallback to size-based
                distance, confidence = self._estimate_size_based(
                    class_name, pixel_height, pixel_width, detection_confidence, warnings
                )
                actual_method = DepthMethod.SIZE_BASED
                if method != DepthMethod.SIZE_BASED:
                    warnings.append(f"Fallback to size-based from {method.value}")
                    logger.warning(f"Fallback to size-based from {method.value}")

            # Calculate computation time
            computation_time_ms = (time.perf_counter() - start_time) * 1000

            # Update performance stats
            with self._lock:
                self._update_performance_stats(computation_time_ms, actual_method)

            # Create result
            result = DepthEstimate(
                distance_m=distance,
                confidence=confidence,
                method=actual_method,
                warnings=warnings,
                computation_time_ms=computation_time_ms
            )

            logger.info(f"Depth estimation for '{class_name}': {distance:.2f}m (conf={confidence:.3f}, "
                       f"method={actual_method.value}, time={computation_time_ms:.2f}ms)")
            if warnings:
                logger.debug(f"  Warnings: {', '.join(warnings)}")

            return result

        except Exception as e:
            logger.error(f"Depth estimation failed: {e}")
            logger.error(f"Traceback:\n{traceback.format_exc()}")
            raise

    def _estimate_size_based(
        self,
        class_name: str,
        pixel_height: int,
        pixel_width: int,
        detection_confidence: float,
        warnings: list[str]
    ) -> Tuple[float, float]:
        """
        Estimate depth using size-based calculation.

        Uses the formula: distance = (known_height * focal_length) / pixel_height

        Args:
            class_name: Object class name
            pixel_height: Object height in pixels
            pixel_width: Object width in pixels
            detection_confidence: Detection confidence (0-1)
            warnings: List to append warnings to

        Returns:
            Tuple of (distance_m, confidence)
        """
        # Get calibrated object height
        known_height = self.calibration.get_object_height(class_name)

        if known_height is None:
            warnings.append(f"Unknown object class: {class_name}")
            # Use a rough estimate based on pixel size
            known_height = self._estimate_unknown_object_height(pixel_height, pixel_width)
            base_confidence = 0.3
        else:
            base_confidence = self.calibration.get_confidence_weight(class_name)

        # Check pixel size constraints
        if pixel_height < self.MIN_PIXEL_HEIGHT:
            warnings.append(f"Object too small ({pixel_height}px)")
            base_confidence *= 0.5

        if pixel_height > self.MAX_PIXEL_HEIGHT:
            warnings.append(f"Object very large ({pixel_height}px)")
            base_confidence *= 0.8

        # Calculate distance using pinhole camera model
        # distance = (real_height * focal_length) / pixel_height
        distance = (known_height * self.focal_length) / pixel_height

        # Apply distance-based confidence adjustments
        confidence = self._calculate_confidence(
            distance, base_confidence, detection_confidence, class_name, warnings
        )

        # Clamp distance to valid range
        distance = max(self.MIN_DISTANCE, min(distance, self.MAX_DISTANCE))

        return distance, confidence

    def _estimate_midas(
        self,
        bbox: tuple[int, int, int, int],
        frame: np.ndarray,
        class_name: str,
        detection_confidence: float,
        warnings: list[str]
    ) -> Tuple[float, float]:
        """
        Estimate depth using MiDaS model.

        Args:
            bbox: Bounding box (x1, y1, x2, y2)
            frame: Input frame (BGR)
            class_name: Object class name
            detection_confidence: Detection confidence
            warnings: List to append warnings to

        Returns:
            Tuple of (distance_m, confidence)
        """
        if self._midas_model is None or self._midas_transform is None:
            warnings.append("MiDaS not available")
            return 0.0, 0.0

        try:
            import torch

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Apply transform
            input_batch = self._midas_transform(rgb_frame)

            # Move to device
            device = next(self._midas_model.parameters()).device
            input_batch = input_batch.to(device)

            # Predict depth
            with torch.no_grad():
                prediction = self._midas_model(input_batch)
                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=rgb_frame.shape[:2],
                    mode='bicubic',
                    align_corners=False
                ).squeeze()

            # Get depth map
            depth_map = prediction.cpu().numpy()

            # Extract depth in bounding box region
            x1, y1, x2, y2 = bbox
            roi_depth = depth_map[y1:y2, x1:x2]

            # Use median depth in ROI (more robust than mean)
            relative_depth = np.median(roi_depth)

            # Convert relative depth to absolute distance (requires calibration)
            # For now, use a simple linear mapping based on typical range
            # This should be calibrated with ground truth measurements
            distance = self._calibrate_midas_depth(relative_depth, class_name)

            # MiDaS confidence based on depth map consistency
            depth_std = np.std(roi_depth)
            depth_consistency = 1.0 / (1.0 + depth_std / (relative_depth + 1e-6))

            base_confidence = 0.7 * depth_consistency
            confidence = self._calculate_confidence(
                distance, base_confidence, detection_confidence, class_name, warnings
            )

            return distance, confidence

        except Exception as e:
            warnings.append(f"MiDaS estimation failed: {str(e)}")
            return 0.0, 0.0

    def _calibrate_midas_depth(self, relative_depth: float, class_name: str) -> float:
        """
        Convert MiDaS relative depth to absolute distance.

        This is a simplified calibration. For production, this should be
        calibrated using ground truth measurements.

        Args:
            relative_depth: Relative depth from MiDaS
            class_name: Object class name

        Returns:
            Absolute distance in meters
        """
        # Simple inverse relationship with empirical scaling
        # These values should be calibrated for your specific camera
        SCALE_FACTOR = 5.0
        OFFSET = 0.1

        distance = SCALE_FACTOR / (relative_depth + OFFSET)
        return np.clip(distance, self.MIN_DISTANCE, self.MAX_DISTANCE)

    def _estimate_unknown_object_height(
        self,
        pixel_height: int,
        pixel_width: int
    ) -> float:
        """
        Estimate height for unknown object classes.

        Uses heuristics based on typical object sizes.

        Args:
            pixel_height: Object height in pixels
            pixel_width: Object width in pixels

        Returns:
            Estimated height in meters
        """
        # Aspect ratio
        aspect_ratio = pixel_height / (pixel_width + 1e-6)

        # Heuristic: tall thin objects are likely ~1m, wide objects ~0.5m
        if aspect_ratio > 1.5:
            return 1.0  # Tall object (person-like)
        elif aspect_ratio > 1.0:
            return 0.7  # Medium object (chair-like)
        else:
            return 0.5  # Wide object (table-like)

    def _calculate_confidence(
        self,
        distance: float,
        base_confidence: float,
        detection_confidence: float,
        class_name: str,
        warnings: list[str]
    ) -> float:
        """
        Calculate overall confidence score.

        Combines base confidence, detection confidence, distance confidence,
        and measurement uncertainty.

        Args:
            distance: Estimated distance in meters
            base_confidence: Base confidence from object type
            detection_confidence: Object detection confidence
            class_name: Object class name
            warnings: List to append warnings to

        Returns:
            Overall confidence score (0-1)
        """
        # Start with base confidence
        confidence = base_confidence

        # Factor in detection confidence
        confidence *= detection_confidence

        # Distance-based confidence (optimal in 0.5-3m range)
        if distance < self.MIN_DISTANCE:
            warnings.append(f"Distance too close ({distance:.2f}m)")
            distance_conf = 0.3
        elif distance > self.MAX_DISTANCE:
            warnings.append(f"Distance too far ({distance:.2f}m)")
            distance_conf = 0.3
        elif self.OPTIMAL_MIN <= distance <= self.OPTIMAL_MAX:
            distance_conf = 1.0
        elif distance < self.OPTIMAL_MIN:
            # Linear falloff below optimal range
            distance_conf = 0.5 + 0.5 * (distance - self.MIN_DISTANCE) / (self.OPTIMAL_MIN - self.MIN_DISTANCE)
        else:
            # Linear falloff above optimal range
            distance_conf = 0.5 + 0.5 * (self.MAX_DISTANCE - distance) / (self.MAX_DISTANCE - self.OPTIMAL_MAX)

        confidence *= distance_conf

        # Account for measurement uncertainty due to object height variation
        height_variation = self.calibration.get_height_variation(class_name)
        uncertainty_factor = 1.0 - min(0.3, height_variation)
        confidence *= uncertainty_factor

        # Clamp to valid range
        confidence = max(self.MIN_CONFIDENCE, min(1.0, confidence))

        return confidence

    def _update_performance_stats(
        self,
        computation_time_ms: float,
        method: DepthMethod
    ) -> None:
        """
        Update performance statistics.

        Args:
            computation_time_ms: Computation time in milliseconds
            method: Depth estimation method used
        """
        stats = self._performance_stats

        stats['total_estimates'] += 1
        stats['method_counts'][method] += 1

        # Update timing stats
        n = stats['total_estimates']
        stats['avg_time_ms'] = (stats['avg_time_ms'] * (n - 1) + computation_time_ms) / n
        stats['max_time_ms'] = max(stats['max_time_ms'], computation_time_ms)
        stats['min_time_ms'] = min(stats['min_time_ms'], computation_time_ms)

    def get_performance_stats(self) -> Dict[str, Any]:
        """
        Get performance statistics.

        Returns:
            Dictionary containing performance metrics
        """
        with self._lock:
            return self._performance_stats.copy()

    def reset_performance_stats(self) -> None:
        """Reset performance statistics."""
        with self._lock:
            self._performance_stats = {
                'total_estimates': 0,
                'avg_time_ms': 0.0,
                'max_time_ms': 0.0,
                'min_time_ms': float('inf'),
                'method_counts': {method: 0 for method in DepthMethod},
            }

    def calibrate_focal_length(
        self,
        known_distance: float,
        known_height: float,
        measured_pixel_height: int
    ) -> float:
        """
        Calibrate focal length using known measurements.

        Place an object of known height at a known distance and measure its
        pixel height to calibrate the focal length.

        Args:
            known_distance: Actual distance to object in meters
            known_height: Actual object height in meters
            measured_pixel_height: Measured height in pixels

        Returns:
            Calibrated focal length in pixels

        Example:
            >>> # Place 1.7m tall person at 2.0m distance
            >>> # Person appears as 425 pixels tall
            >>> focal_length = estimator.calibrate_focal_length(2.0, 1.7, 425)
            >>> print(f"Calibrated focal length: {focal_length:.1f}px")
        """
        # focal_length = (pixel_height * distance) / real_height
        focal_length = (measured_pixel_height * known_distance) / known_height

        with self._lock:
            self.focal_length = focal_length

        return focal_length

    def update_calibration(
        self,
        class_name: str,
        height: float,
        confidence_weight: Optional[float] = None,
        height_variation: Optional[float] = None
    ) -> None:
        """
        Update calibration for a specific object class.

        Args:
            class_name: Object class name
            height: Object height in meters
            confidence_weight: Optional confidence weight (0-1)
            height_variation: Optional height variation (std dev fraction)
        """
        with self._lock:
            self.calibration.OBJECT_HEIGHTS[class_name.lower()] = height

            if confidence_weight is not None:
                self.calibration.CONFIDENCE_WEIGHTS[class_name.lower()] = confidence_weight

            if height_variation is not None:
                self.calibration.HEIGHT_VARIATION[class_name.lower()] = height_variation

    def estimate_multiple(
        self,
        detections: list[Dict[str, Any]],
        frame: Optional[np.ndarray] = None,
        method: DepthMethod = DepthMethod.SIZE_BASED
    ) -> list[DepthEstimate]:
        """
        Estimate depth for multiple detections.

        Args:
            detections: List of detection dictionaries with keys:
                       'bbox': (x1, y1, x2, y2)
                       'class': class name
                       'confidence': detection confidence
            frame: Optional frame for MiDaS
            method: Depth estimation method

        Returns:
            List of DepthEstimate results
        """
        results = []

        for detection in detections:
            try:
                result = self.estimate_depth(
                    bbox=detection['bbox'],
                    class_name=detection['class'],
                    detection_confidence=detection.get('confidence', 1.0),
                    frame=frame,
                    method=method
                )
                results.append(result)
            except Exception as e:
                # Create error result
                results.append(DepthEstimate(
                    distance_m=0.0,
                    confidence=0.0,
                    method=method,
                    warnings=[f"Estimation failed: {str(e)}"],
                    computation_time_ms=0.0
                ))

        return results

    def __repr__(self) -> str:
        """String representation of DepthEstimator."""
        return (f"DepthEstimator(focal_length={self.focal_length:.1f}px, "
                f"resolution={self.image_width}x{self.image_height}, "
                f"midas={'enabled' if self._use_midas else 'disabled'})")
