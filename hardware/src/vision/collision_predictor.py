"""
Collision prediction using vision-based depth estimation and robot motion state.

Calculates time-to-collision (TTC) and threat levels for detected obstacles
without requiring ultrasonic sensors. Uses distance estimates from the vision
pipeline combined with robot motor speeds.
"""

import time
from dataclasses import dataclass
from enum import Enum
from typing import List, Dict, Tuple, Optional, Any


class ThreatLevel(Enum):
    """Collision threat severity levels."""
    SAFE = "safe"          # Green: >1.5m or TTC >5s
    CAUTION = "caution"    # Yellow: 1.0-1.5m or TTC 2-5s
    DANGER = "danger"      # Orange: 0.5-1.0m or TTC 1-2s
    CRITICAL = "critical"  # Red: <0.5m or TTC <1s


# Color mapping for OpenCV (BGR format)
THREAT_COLORS_BGR = {
    ThreatLevel.SAFE: (0, 255, 0),       # Green
    ThreatLevel.CAUTION: (0, 255, 255),  # Yellow
    ThreatLevel.DANGER: (0, 165, 255),   # Orange
    ThreatLevel.CRITICAL: (0, 0, 255),   # Red
}

# Color mapping for Rich/Textual (color names)
THREAT_COLORS_RICH = {
    ThreatLevel.SAFE: "green",
    ThreatLevel.CAUTION: "yellow",
    ThreatLevel.DANGER: "orange1",
    ThreatLevel.CRITICAL: "red",
}


@dataclass
class CollisionPrediction:
    """
    Collision prediction for a single detected obstacle.

    Attributes:
        detection_idx: Index of the detection in the detections list
        bbox: Bounding box (x1, y1, x2, y2) in pixels
        distance_m: Estimated distance in meters
        closing_speed_mps: Speed at which robot is approaching (m/s, positive = approaching)
        time_to_collision_s: Estimated seconds until collision (None if moving away)
        threat_level: Severity classification
        label_text: Pre-formatted label for overlay display
        confidence: Confidence in the distance estimate (0-1)
    """
    detection_idx: int
    bbox: Tuple[int, int, int, int]
    distance_m: float
    closing_speed_mps: float
    time_to_collision_s: Optional[float]
    threat_level: ThreatLevel
    label_text: str
    confidence: float = 0.5


class CollisionPredictor:
    """
    Predicts collision risk based on vision depth estimates and robot motion.

    TTC (Time-To-Collision) = distance / closing_speed

    The closing speed is derived from:
    1. Robot's forward velocity (estimated from motor commands)
    2. Lateral offset factor (objects to the side are lower risk)

    This works without encoders by estimating speed from motor duty cycle.
    """

    # Distance thresholds (meters)
    CRITICAL_DISTANCE_M = 0.5
    DANGER_DISTANCE_M = 1.0
    CAUTION_DISTANCE_M = 1.5

    # TTC thresholds (seconds)
    CRITICAL_TTC_S = 1.0
    DANGER_TTC_S = 2.0
    CAUTION_TTC_S = 5.0

    def __init__(self, robot_max_speed_mps: float = 0.3):
        """
        Initialize collision predictor.

        Args:
            robot_max_speed_mps: Maximum robot forward speed in m/s at 100% motor duty.
                                 AlphaBot2 typical max speed is ~0.3 m/s.
        """
        self.robot_max_speed_mps = robot_max_speed_mps

    def predict(
        self,
        detections: List[Any],
        depth_estimates: Dict[int, Any],
        motor_left: int,
        motor_right: int,
        frame_width: int
    ) -> List[CollisionPrediction]:
        """
        Calculate collision predictions for all detected obstacles.

        Args:
            detections: List of Detection objects with bbox attribute
            depth_estimates: Dict mapping detection index to DepthEstimate
            motor_left: Left motor speed (-100 to 100)
            motor_right: Right motor speed (-100 to 100)
            frame_width: Camera frame width in pixels

        Returns:
            List of CollisionPrediction for each detection
        """
        predictions = []

        # Calculate robot forward speed from motor commands
        robot_speed_mps = self._estimate_robot_speed(motor_left, motor_right)

        for idx, det in enumerate(detections):
            # Get distance estimate
            distance_m, confidence = self._get_distance(det, idx, depth_estimates)

            # Calculate lateral offset factor
            # Objects in center of frame get full closing speed
            # Objects at edges get reduced closing speed (less likely to hit)
            lateral_factor = self._calculate_lateral_factor(det.bbox, frame_width)

            # Effective closing speed
            closing_speed = robot_speed_mps * lateral_factor

            # Calculate TTC
            if closing_speed > 0.01 and distance_m > 0:
                ttc = distance_m / closing_speed
            else:
                ttc = None  # Not approaching or stationary

            # Determine threat level
            threat = self._calculate_threat_level(distance_m, ttc)

            # Format display label
            label = self._format_label(distance_m, ttc)

            predictions.append(CollisionPrediction(
                detection_idx=idx,
                bbox=det.bbox,
                distance_m=distance_m,
                closing_speed_mps=closing_speed,
                time_to_collision_s=ttc,
                threat_level=threat,
                label_text=label,
                confidence=confidence
            ))

        # Sort by threat level (most dangerous first)
        threat_order = {
            ThreatLevel.CRITICAL: 0,
            ThreatLevel.DANGER: 1,
            ThreatLevel.CAUTION: 2,
            ThreatLevel.SAFE: 3
        }
        predictions.sort(key=lambda p: (threat_order[p.threat_level], p.distance_m))

        return predictions

    def _estimate_robot_speed(self, motor_left: int, motor_right: int) -> float:
        """
        Estimate forward speed from motor commands.

        Args:
            motor_left: Left motor duty cycle (-100 to 100)
            motor_right: Right motor duty cycle (-100 to 100)

        Returns:
            Estimated forward speed in m/s (positive = forward)
        """
        # Clamp values
        motor_left = max(-100, min(100, motor_left))
        motor_right = max(-100, min(100, motor_right))

        # Forward motion requires both motors same sign
        if motor_left >= 0 and motor_right >= 0:
            # Forward motion
            avg_duty = (motor_left + motor_right) / 2
            return (avg_duty / 100) * self.robot_max_speed_mps
        elif motor_left <= 0 and motor_right <= 0:
            # Reverse motion (negative closing speed - moving away)
            avg_duty = (abs(motor_left) + abs(motor_right)) / 2
            return -(avg_duty / 100) * self.robot_max_speed_mps
        else:
            # Turning in place - minimal forward component
            return 0.0

    def _get_distance(
        self,
        detection: Any,
        idx: int,
        depth_estimates: Dict[int, Any]
    ) -> Tuple[float, float]:
        """
        Get distance estimate for a detection.

        Returns:
            Tuple of (distance_m, confidence)
        """
        # Try depth_estimates dict first
        if idx in depth_estimates and depth_estimates[idx] is not None:
            depth_info = depth_estimates[idx]
            if hasattr(depth_info, 'distance_m'):
                confidence = getattr(depth_info, 'confidence', 0.7)
                return depth_info.distance_m, confidence
            elif isinstance(depth_info, dict):
                dist = depth_info.get('distance_m', 0)
                if dist <= 0:
                    dist = depth_info.get('distance_cm', 0) / 100
                return dist, depth_info.get('confidence', 0.5)

        # Fallback: estimate from bbox size (less accurate)
        return self._fallback_distance(detection.bbox), 0.4

    def _fallback_distance(self, bbox: Tuple[int, int, int, int]) -> float:
        """
        Fallback distance estimation from bounding box size.

        Larger bounding box = closer object.
        """
        x1, y1, x2, y2 = bbox
        area = (x2 - x1) * (y2 - y1)

        if area <= 0:
            return 3.0

        # Heuristic: area 50000px² ≈ 0.2m, area 500px² ≈ 2.5m
        area_factor = min(area / 50000, 1.0)
        distance_m = 2.5 - (area_factor * 2.3)

        return max(0.1, min(distance_m, 3.0))

    def _calculate_lateral_factor(
        self,
        bbox: Tuple[int, int, int, int],
        frame_width: int
    ) -> float:
        """
        Calculate lateral offset factor.

        Objects in center of frame get factor 1.0 (full closing speed).
        Objects at edges get reduced factor (0.3 minimum).

        This reflects that objects directly ahead are more likely to be hit.
        """
        x1, y1, x2, y2 = bbox
        bbox_center_x = (x1 + x2) / 2
        frame_center_x = frame_width / 2

        # Normalized offset from center (0 = center, 1 = edge)
        lateral_offset = abs(bbox_center_x - frame_center_x) / frame_center_x

        # Linear reduction from 1.0 (center) to 0.3 (edge)
        lateral_factor = 1.0 - (lateral_offset * 0.7)

        return max(0.3, lateral_factor)

    def _calculate_threat_level(
        self,
        distance_m: float,
        ttc: Optional[float]
    ) -> ThreatLevel:
        """
        Determine threat level from distance and TTC.

        Uses whichever indicates higher threat (distance or TTC).
        """
        # Distance-based assessment
        if distance_m < self.CRITICAL_DISTANCE_M:
            return ThreatLevel.CRITICAL
        if distance_m < self.DANGER_DISTANCE_M:
            return ThreatLevel.DANGER
        if distance_m < self.CAUTION_DISTANCE_M:
            return ThreatLevel.CAUTION

        # TTC-based assessment (only if approaching)
        if ttc is not None and ttc > 0:
            if ttc < self.CRITICAL_TTC_S:
                return ThreatLevel.CRITICAL
            if ttc < self.DANGER_TTC_S:
                return ThreatLevel.DANGER
            if ttc < self.CAUTION_TTC_S:
                return ThreatLevel.CAUTION

        return ThreatLevel.SAFE

    def _format_label(self, distance_m: float, ttc: Optional[float]) -> str:
        """
        Format label text for overlay display.

        Format: "1.2m | 3.1s" or "0.5m | !!!" for critical
        """
        dist_str = f"{distance_m:.1f}m"

        if ttc is None:
            ttc_str = "--"
        elif ttc < 1.0:
            ttc_str = "!!!"
        elif ttc > 99:
            ttc_str = ">99s"
        else:
            ttc_str = f"{ttc:.1f}s"

        return f"{dist_str} | {ttc_str}"


def get_overall_threat(predictions: List[CollisionPrediction]) -> ThreatLevel:
    """
    Get the overall threat level from a list of predictions.

    Returns the highest threat level among all predictions.
    """
    if not predictions:
        return ThreatLevel.SAFE

    threat_priority = {
        ThreatLevel.CRITICAL: 0,
        ThreatLevel.DANGER: 1,
        ThreatLevel.CAUTION: 2,
        ThreatLevel.SAFE: 3
    }

    highest_threat = ThreatLevel.SAFE
    for pred in predictions:
        if threat_priority[pred.threat_level] < threat_priority[highest_threat]:
            highest_threat = pred.threat_level

    return highest_threat


def get_min_ttc(predictions: List[CollisionPrediction]) -> Optional[float]:
    """
    Get the minimum time-to-collision from a list of predictions.

    Returns None if no objects are being approached.
    """
    ttcs = [p.time_to_collision_s for p in predictions if p.time_to_collision_s is not None]
    return min(ttcs) if ttcs else None
