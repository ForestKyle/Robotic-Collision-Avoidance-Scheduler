"""
Simulated ArUco marker detection for PyBullet simulation.

Creates visual ArUco-like markers in the simulation and provides
detection via raycasting, mimicking real ArUco marker behavior.
"""

import pybullet as p
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict


@dataclass
class SimulatedMarker:
    """
    Configuration for a simulated ArUco marker.

    Attributes:
        marker_id: Unique marker identifier (0-49)
        position: [x, y, z] position in world coordinates
        size: Physical size of marker (simulation units)
        body_id: PyBullet body ID (set after creation)
    """
    marker_id: int
    position: List[float]
    size: float = 0.5
    body_id: int = -1


@dataclass
class MarkerDetection:
    """
    Detection result for a simulated ArUco marker.

    Attributes:
        marker_id: Unique marker identifier
        distance: Distance from robot to marker
        angle: Relative angle to marker (radians, positive = left)
        position: Marker world position [x, y, z]
        is_visible: Whether marker is currently visible (in FOV and not occluded)
    """
    marker_id: int
    distance: float
    angle: float
    position: Tuple[float, float, float]
    is_visible: bool


class ArucoSimulator:
    """
    Simulates ArUco marker detection in PyBullet.

    Creates visual markers in the simulation and provides detection
    functionality via raycasting, similar to real ArUco detection.

    Features:
    - Create markers at specified positions with unique IDs
    - Detect markers within field of view
    - Calculate distance and angle to markers
    - Handle occlusion (markers behind obstacles not detected)
    """

    # Marker colors for different ID ranges (for visual distinction)
    MARKER_COLORS = [
        [0.9, 0.1, 0.1, 1.0],  # Red (IDs 0-9)
        [0.1, 0.9, 0.1, 1.0],  # Green (IDs 10-19)
        [0.1, 0.1, 0.9, 1.0],  # Blue (IDs 20-29)
        [0.9, 0.9, 0.1, 1.0],  # Yellow (IDs 30-39)
        [0.9, 0.1, 0.9, 1.0],  # Magenta (IDs 40-49)
    ]

    def __init__(self, detection_range: float = 10.0, fov_degrees: float = 90.0):
        """
        Initialize the ArUco simulator.

        Args:
            detection_range: Maximum distance for marker detection
            fov_degrees: Field of view in degrees (centered on robot heading)
        """
        self.detection_range = detection_range
        self.fov_radians = np.radians(fov_degrees)
        self.markers: Dict[int, SimulatedMarker] = {}

    def create_marker(self, marker_id: int, position: List[float],
                     size: float = 0.5, height: float = 1.0) -> int:
        """
        Create a visual marker in the simulation.

        Args:
            marker_id: Unique identifier (0-49)
            position: [x, y, z] world position (z is height above ground)
            size: Marker size (width/depth)
            height: Marker height

        Returns:
            PyBullet body ID of created marker
        """
        if marker_id in self.markers:
            # Remove existing marker
            p.removeBody(self.markers[marker_id].body_id)

        # Choose color based on ID
        color_index = marker_id // 10
        color = self.MARKER_COLORS[min(color_index, len(self.MARKER_COLORS) - 1)]

        # Create visual shape (flat box to represent marker)
        visual_shape = p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[size / 2, size / 2, height / 2],
            rgbaColor=color
        )

        # Create collision shape
        collision_shape = p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[size / 2, size / 2, height / 2]
        )

        # Create the body
        body_id = p.createMultiBody(
            baseMass=0,  # Static
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=position
        )

        # Add ID label above marker
        label_pos = [position[0], position[1], position[2] + height / 2 + 0.3]
        p.addUserDebugText(
            f"M{marker_id}",
            label_pos,
            textColorRGB=[1, 1, 1],
            textSize=1.2,
            lifeTime=0
        )

        # Store marker info
        marker = SimulatedMarker(
            marker_id=marker_id,
            position=position,
            size=size,
            body_id=body_id
        )
        self.markers[marker_id] = marker

        return body_id

    def detect_markers(self, robot_pos: List[float],
                       robot_orientation) -> List[MarkerDetection]:
        """
        Detect visible markers from robot's perspective.

        Uses raycasting to check visibility and calculates
        distance/angle for each visible marker.

        Args:
            robot_pos: [x, y, z] robot position
            robot_orientation: Quaternion [x, y, z, w] robot orientation

        Returns:
            List of MarkerDetection objects for visible markers
        """
        detections = []

        # Get robot heading
        euler = p.getEulerFromQuaternion(robot_orientation)
        robot_yaw = euler[2]

        for marker_id, marker in self.markers.items():
            # Calculate relative position
            dx = marker.position[0] - robot_pos[0]
            dy = marker.position[1] - robot_pos[1]
            distance = np.sqrt(dx**2 + dy**2)

            # Check if within detection range
            if distance > self.detection_range:
                continue

            # Calculate angle to marker (relative to robot heading)
            angle_to_marker = np.arctan2(dy, dx)
            relative_angle = self._normalize_angle(angle_to_marker - robot_yaw)

            # Check if within field of view
            if abs(relative_angle) > self.fov_radians / 2:
                continue

            # Raycast to check for occlusion
            ray_start = list(robot_pos)
            ray_end = list(marker.position)

            result = p.rayTest(ray_start, ray_end)
            hit_object_id = result[0][0]

            # Check if ray hit the marker (not occluded by obstacle)
            is_visible = (hit_object_id == marker.body_id or hit_object_id == -1)

            if is_visible:
                detection = MarkerDetection(
                    marker_id=marker_id,
                    distance=distance,
                    angle=relative_angle,
                    position=tuple(marker.position),
                    is_visible=True
                )
                detections.append(detection)

        # Sort by distance (closest first)
        detections.sort(key=lambda d: d.distance)

        return detections

    def get_marker_by_id(self, marker_id: int) -> Optional[SimulatedMarker]:
        """Get marker configuration by ID."""
        return self.markers.get(marker_id)

    def remove_marker(self, marker_id: int) -> bool:
        """Remove a marker from the simulation."""
        if marker_id in self.markers:
            p.removeBody(self.markers[marker_id].body_id)
            del self.markers[marker_id]
            return True
        return False

    def remove_all_markers(self):
        """Remove all markers from the simulation."""
        for marker in self.markers.values():
            p.removeBody(marker.body_id)
        self.markers.clear()

    def visualize_detection(self, robot_pos: List[float], detection: MarkerDetection):
        """
        Draw debug visualization for a marker detection.

        Args:
            robot_pos: Robot position
            detection: Detection to visualize
        """
        # Draw line from robot to marker
        p.addUserDebugLine(
            robot_pos,
            detection.position,
            lineColorRGB=[0, 1, 1],  # Cyan
            lineWidth=2,
            lifeTime=0.1
        )

    def _normalize_angle(self, angle: float) -> float:
        """Normalize angle to [-pi, pi]."""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle


def create_marker_course(simulator: ArucoSimulator) -> List[int]:
    """
    Create a predefined course with ArUco markers as waypoints.

    Returns:
        List of marker IDs in order they should be visited
    """
    # Waypoint markers forming a path through the environment
    waypoints = [
        (0, [-10.0, -10.0, 0.75]),   # Start checkpoint
        (1, [-5.0, -5.0, 0.75]),     # Waypoint 1
        (2, [0.0, 0.0, 0.75]),       # Center waypoint
        (3, [5.0, 5.0, 0.75]),       # Waypoint 3
        (4, [10.25, 8.25, 0.75]),    # Goal (near target position)
    ]

    marker_ids = []
    for marker_id, position in waypoints:
        simulator.create_marker(marker_id, position)
        marker_ids.append(marker_id)

    return marker_ids
