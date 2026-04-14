"""
Potential Fields navigation for obstacle avoidance.

Uses artificial potential fields to compute robot velocity:
- Attractive force toward goal
- Repulsive forces from obstacles
"""

import logging
import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Dict, Any

# Set up logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


@dataclass
class Force:
    """2D force vector."""
    fx: float
    fy: float

    @property
    def magnitude(self) -> float:
        return np.sqrt(self.fx**2 + self.fy**2)

    @property
    def angle(self) -> float:
        return np.arctan2(self.fy, self.fx)

    def __add__(self, other):
        return Force(self.fx + other.fx, self.fy + other.fy)


@dataclass
class Obstacle:
    """Obstacle representation."""
    x: float
    y: float
    radius: float = 10.0  # cm
    source: str = "unknown"  # "ir", "vision", "fused"
    confidence: float = 1.0  # Confidence level (0.0 to 1.0)
    distance: float = 0.0  # Distance from robot in cm


class PotentialFields:
    """
    Potential Fields path planner.

    Computes velocity commands based on:
    - Attractive potential toward goal
    - Repulsive potential from obstacles
    """

    def __init__(self):
        # Goal parameters
        self.goal: Optional[tuple] = None  # (x, y) in cm
        self.goal_tolerance = 5.0  # cm

        # Attractive field parameters
        self.k_att = 1.0  # Attractive gain
        self.d_goal_thresh = 50.0  # Distance threshold for parabolic/conic

        # Repulsive field parameters
        self.k_rep = 500.0  # Repulsive gain
        self.d_obstacle_thresh = 30.0  # Influence distance (cm)

        # Obstacles (detected from sensors)
        self.obstacles: list[Obstacle] = []
        self.vision_obstacles: list[Obstacle] = []
        self.ir_obstacles: list[Obstacle] = []

        # Vision-based obstacle parameters
        self.vision_k_rep = 300.0  # Repulsive gain for vision obstacles (weaker than IR)
        self.fusion_distance_threshold = 15.0  # cm - merge obstacles closer than this

        # Depth-aware force scaling
        self.close_distance = 50.0  # cm - strong repulsion
        self.medium_distance = 150.0  # cm - moderate repulsion
        self.far_distance = 300.0  # cm - weak repulsion
        self.close_scale = 2.0
        self.medium_scale = 1.0
        self.far_scale = 0.3

        # ArUco marker goal parameters
        self.aruco_goal: Optional[Dict[str, Any]] = None
        self.target_marker_id: Optional[int] = None
        self.aruco_k_att = 1.5  # Stronger attraction for markers

        # Local minima prevention
        self.noise_injection = True
        self.noise_scale = 0.1

        # Output limits
        self.max_velocity = 50.0  # cm/s
        self.max_angular_velocity = 2.0  # rad/s

        # Robot state
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_theta = 0.0

    def set_goal(self, x: float, y: float):
        """Set goal position in cm."""
        self.goal = (x, y)

    def clear_goal(self):
        """Clear the current goal."""
        self.goal = None

    def set_robot_state(self, x: float, y: float, theta: float):
        """Update robot position and heading."""
        self.robot_x = x
        self.robot_y = y
        self.robot_theta = theta

    def add_obstacle(self, x: float, y: float, radius: float = 10.0):
        """Add a known obstacle."""
        self.obstacles.append(Obstacle(x, y, radius))

    def clear_obstacles(self):
        """Clear all obstacles (legacy and IR)."""
        self.obstacles = []
        self.ir_obstacles = []

    def clear_vision_obstacles(self):
        """Clear vision-detected obstacles."""
        self.vision_obstacles = []

    def add_vision_obstacles(self, detections: List[Dict[str, Any]],
                            depth_estimates: Optional[Dict[str, float]] = None):
        """
        Add obstacles detected from vision system.

        Args:
            detections: List of vision detections, each with:
                - 'label': Object class name
                - 'confidence': Detection confidence (0.0 to 1.0)
                - 'bbox': Bounding box [x1, y1, x2, y2]
                - 'center': Optional (x, y) center in image coordinates
                - 'distance': Optional distance estimate in cm
            depth_estimates: Optional dict mapping detection index to depth in cm
        """
        self.vision_obstacles = []

        for i, det in enumerate(detections):
            confidence = det.get('confidence', 0.5)

            # Get distance from detection or depth estimates
            distance = None
            if 'distance' in det:
                distance = det['distance']
            elif depth_estimates and i in depth_estimates:
                distance = depth_estimates[i]

            if distance is None or distance <= 0:
                # Skip obstacles without valid distance
                continue

            # Calculate obstacle position relative to robot
            # Assume camera is forward-facing at robot center
            # Use bbox center to estimate horizontal angle
            if 'center' in det:
                center_x, center_y = det['center']
                # Normalize to [-1, 1] range (assuming image width known)
                # For now, assume center_x is already normalized or use bbox
            else:
                bbox = det.get('bbox', [0, 0, 1, 1])
                center_x = (bbox[0] + bbox[2]) / 2

            # Estimate angle based on center position
            # Assume FOV of ~60 degrees (±30 degrees)
            # This is a simplified model - should be calibrated
            fov_rad = np.deg2rad(60)
            # Normalize center_x to [-0.5, 0.5] range if needed
            if center_x > 1.0:
                # Assume pixel coordinates, normalize (needs image width)
                # For now, assume already normalized
                normalized_x = 0
            else:
                normalized_x = center_x - 0.5

            angle_offset = normalized_x * fov_rad
            angle = self.robot_theta + angle_offset

            # Calculate obstacle position in world frame
            obs_x = self.robot_x + distance * np.cos(angle)
            obs_y = self.robot_y + distance * np.sin(angle)

            # Create obstacle with appropriate radius based on object type
            label = det.get('label', 'unknown')
            radius = self._estimate_obstacle_radius(label)

            self.vision_obstacles.append(Obstacle(
                x=obs_x,
                y=obs_y,
                radius=radius,
                source="vision",
                confidence=confidence,
                distance=distance
            ))

    def _estimate_obstacle_radius(self, label: str) -> float:
        """Estimate obstacle radius based on object class."""
        # Rough estimates in cm
        size_map = {
            'person': 25.0,
            'chair': 20.0,
            'bottle': 5.0,
            'cup': 5.0,
            'book': 10.0,
            'laptop': 15.0,
            'cell phone': 5.0,
            'default': 10.0
        }
        return size_map.get(label.lower(), size_map['default'])

    def set_aruco_goal(self, marker_id: int, marker_position: tuple,
                       marker_distance: float):
        """
        Set ArUco marker as navigation goal.

        Args:
            marker_id: ArUco marker ID
            marker_position: (x, y) position in world coordinates (cm)
            marker_distance: Distance to marker in cm
        """
        self.aruco_goal = {
            'id': marker_id,
            'position': marker_position,
            'distance': marker_distance
        }

        # Also set as regular goal
        self.goal = marker_position

    def clear_aruco_goal(self):
        """Clear ArUco marker goal."""
        self.aruco_goal = None

    def update_aruco_markers(self, markers: List[Dict[str, Any]]):
        """
        Update from list of detected ArUco markers.

        If target_marker_id is set, navigate to that marker.
        Otherwise, navigate to the closest marker.

        Args:
            markers: List of detected markers, each with:
                - 'id': Marker ID
                - 'position': (x, y) position in world coordinates (cm)
                - 'distance': Distance to marker in cm
        """
        if not markers:
            self.clear_aruco_goal()
            return

        # Find target marker if specified
        if self.target_marker_id is not None:
            for marker in markers:
                if marker['id'] == self.target_marker_id:
                    self.set_aruco_goal(
                        marker['id'],
                        marker['position'],
                        marker['distance']
                    )
                    return

        # Otherwise, navigate to closest marker
        closest_marker = min(markers, key=lambda m: m['distance'])
        self.set_aruco_goal(
            closest_marker['id'],
            closest_marker['position'],
            closest_marker['distance']
        )

    def get_combined_obstacles(self) -> List[Obstacle]:
        """
        Fuse vision and IR obstacles.

        Returns fused list where:
        - IR obstacles have priority (safety-critical)
        - Vision obstacles that are close to IR obstacles are merged
        - Remaining vision obstacles are added with reduced weight
        """
        combined = []

        # Start with IR obstacles (always trusted)
        for ir_obs in self.ir_obstacles:
            combined.append(Obstacle(
                x=ir_obs.x,
                y=ir_obs.y,
                radius=ir_obs.radius,
                source="ir",
                confidence=1.0,
                distance=ir_obs.distance
            ))

        # Add vision obstacles, checking for fusion with IR obstacles
        for vision_obs in self.vision_obstacles:
            # Check if this vision obstacle is near any IR obstacle
            fused = False
            for i, ir_obs in enumerate(self.ir_obstacles):
                dx = vision_obs.x - ir_obs.x
                dy = vision_obs.y - ir_obs.y
                dist = np.sqrt(dx**2 + dy**2)

                if dist < self.fusion_distance_threshold:
                    # Fuse by increasing confidence of existing IR obstacle
                    combined[i].confidence = min(1.0, combined[i].confidence + 0.2)
                    combined[i].source = "fused"
                    fused = True
                    break

            if not fused:
                # Add as separate vision obstacle
                combined.append(vision_obs)

        return combined

    def update_obstacle_from_sensor(self, distance: float, sensor_angle: float = 0):
        """
        Update obstacles from distance sensor reading (IR sensor).

        Args:
            distance: Measured distance in cm
            sensor_angle: Sensor angle relative to robot heading (radians)
        """
        if distance < 0 or distance > self.d_obstacle_thresh * 2:
            return

        # Calculate obstacle position in world frame
        angle = self.robot_theta + sensor_angle
        obs_x = self.robot_x + distance * np.cos(angle)
        obs_y = self.robot_y + distance * np.sin(angle)

        # Add as IR obstacle (safety-critical, high confidence)
        ir_obs = Obstacle(
            x=obs_x,
            y=obs_y,
            radius=5.0,
            source="ir",
            confidence=1.0,
            distance=distance
        )

        # Add to both lists for backward compatibility
        self.obstacles.append(ir_obs)
        self.ir_obstacles.append(ir_obs)

    def _attractive_force(self) -> Force:
        """Calculate attractive force toward goal."""
        if self.goal is None:
            logger.debug("[PotentialFields] No goal set, attractive force = 0")
            return Force(0, 0)

        dx = self.goal[0] - self.robot_x
        dy = self.goal[1] - self.robot_y
        d = np.sqrt(dx**2 + dy**2)

        if d < self.goal_tolerance:
            logger.debug(f"[PotentialFields] At goal (d={d:.2f} < {self.goal_tolerance}), attractive force = 0")
            return Force(0, 0)

        # Use stronger attraction for ArUco marker goals
        k_att = self.aruco_k_att if self.aruco_goal else self.k_att

        if d <= self.d_goal_thresh:
            # Parabolic potential (linear force)
            fx = k_att * dx
            fy = k_att * dy
            logger.debug(f"[PotentialFields] Attractive (parabolic): goal_dist={d:.1f}cm, k_att={k_att}, force=({fx:.2f}, {fy:.2f})")
        else:
            # Conic potential (constant magnitude force)
            fx = k_att * self.d_goal_thresh * dx / d
            fy = k_att * self.d_goal_thresh * dy / d
            logger.debug(f"[PotentialFields] Attractive (conic): goal_dist={d:.1f}cm, k_att={k_att}, force=({fx:.2f}, {fy:.2f})")

        return Force(fx, fy)

    def _get_depth_scale(self, distance: float) -> float:
        """
        Get force scaling factor based on obstacle distance.

        Args:
            distance: Distance to obstacle in cm

        Returns:
            Scaling factor for repulsive force
        """
        if distance < self.close_distance:
            return self.close_scale
        elif distance < self.medium_distance:
            return self.medium_scale
        elif distance < self.far_distance:
            return self.far_scale
        else:
            return 0.0  # No repulsion for very far obstacles

    def _repulsive_force(self) -> Force:
        """
        Calculate total repulsive force from all obstacles.

        Uses multi-sensor fusion and depth-aware force scaling.
        """
        total_fx = 0
        total_fy = 0

        # Get fused obstacle list (combines vision and IR)
        combined_obstacles = self.get_combined_obstacles()

        # Also include any obstacles from the legacy list that aren't IR
        for obs in self.obstacles:
            if obs.source != "ir":
                combined_obstacles.append(obs)

        logger.debug(f"[PotentialFields] Repulsive: processing {len(combined_obstacles)} obstacles")

        for obs in combined_obstacles:
            dx = self.robot_x - obs.x
            dy = self.robot_y - obs.y
            d_to_center = np.sqrt(dx**2 + dy**2)
            d = d_to_center - obs.radius

            if d <= 0:
                # Inside obstacle - maximum repulsion
                d = 0.1
                logger.warning(f"[PotentialFields] Robot inside obstacle! source={obs.source}, distance={d_to_center:.2f}cm")

            if d < self.d_obstacle_thresh:
                # Select repulsive gain based on source
                if obs.source == "ir" or obs.source == "fused":
                    k_rep = self.k_rep  # Strong repulsion for IR
                else:
                    k_rep = self.vision_k_rep  # Weaker for vision-only

                # Apply confidence scaling
                k_rep *= obs.confidence

                # Apply depth-aware scaling
                depth_scale = self._get_depth_scale(obs.distance if obs.distance > 0 else d)
                k_rep *= depth_scale

                # Repulsive force magnitude
                magnitude = k_rep * (1/d - 1/self.d_obstacle_thresh) / (d**2)

                # Direction away from obstacle
                if d_to_center > 0:
                    fx_contrib = magnitude * dx / d_to_center
                    fy_contrib = magnitude * dy / d_to_center
                    total_fx += fx_contrib
                    total_fy += fy_contrib
                    logger.debug(f"[PotentialFields] Obstacle contribution: source={obs.source}, dist={d:.1f}cm, "
                               f"k_rep={k_rep:.1f}, depth_scale={depth_scale:.2f}, force=({fx_contrib:.2f}, {fy_contrib:.2f})")

        # Add noise to escape local minima
        if self.noise_injection and (total_fx != 0 or total_fy != 0):
            noise_fx = np.random.uniform(-self.noise_scale, self.noise_scale)
            noise_fy = np.random.uniform(-self.noise_scale, self.noise_scale)
            total_fx += noise_fx
            total_fy += noise_fy
            logger.debug(f"[PotentialFields] Noise injection: ({noise_fx:.3f}, {noise_fy:.3f})")

        logger.debug(f"[PotentialFields] Total repulsive force: ({total_fx:.2f}, {total_fy:.2f})")
        return Force(total_fx, total_fy)

    def compute_force(self) -> Force:
        """Compute total potential field force."""
        f_att = self._attractive_force()
        f_rep = self._repulsive_force()
        return f_att + f_rep

    def compute_velocity(self) -> tuple:
        """
        Compute velocity command from potential field.

        Returns:
            Tuple of (linear_velocity, angular_velocity)
        """
        force = self.compute_force()

        # Convert force to velocity command
        # Linear velocity proportional to force in heading direction
        fx_body = (force.fx * np.cos(self.robot_theta) +
                   force.fy * np.sin(self.robot_theta))
        fy_body = (-force.fx * np.sin(self.robot_theta) +
                    force.fy * np.cos(self.robot_theta))

        linear_vel = np.clip(fx_body, -self.max_velocity, self.max_velocity)

        # Angular velocity to turn toward force direction
        desired_theta = np.arctan2(force.fy, force.fx)
        theta_error = desired_theta - self.robot_theta

        # Normalize angle error
        theta_error = np.arctan2(np.sin(theta_error), np.cos(theta_error))

        angular_vel = np.clip(theta_error * 2.0,
                              -self.max_angular_velocity,
                              self.max_angular_velocity)

        return (linear_vel, angular_vel)

    def compute_motor_speeds(self, wheel_base: float = 10.0) -> tuple:
        """
        Compute differential drive motor speeds.

        Args:
            wheel_base: Distance between wheels in cm

        Returns:
            Tuple of (left_speed, right_speed) in range [-100, 100]
        """
        linear_vel, angular_vel = self.compute_velocity()
        logger.debug(f"[PotentialFields] Velocity: linear={linear_vel:.2f}cm/s, angular={angular_vel:.3f}rad/s")

        # Differential drive kinematics
        v_left = linear_vel - angular_vel * wheel_base / 2
        v_right = linear_vel + angular_vel * wheel_base / 2

        # Scale to motor range [-100, 100]
        scale = 100 / self.max_velocity
        left_speed = np.clip(v_left * scale, -100, 100)
        right_speed = np.clip(v_right * scale, -100, 100)

        logger.debug(f"[PotentialFields] Motor speeds: left={int(left_speed)}, right={int(right_speed)}")
        return (int(left_speed), int(right_speed))

    def at_goal(self) -> bool:
        """Check if robot has reached the goal."""
        if self.goal is None:
            return True

        dx = self.goal[0] - self.robot_x
        dy = self.goal[1] - self.robot_y
        d = np.sqrt(dx**2 + dy**2)

        return d < self.goal_tolerance

    def get_field_visualization(self, grid_size: int = 20,
                                 area_size: float = 200.0) -> np.ndarray:
        """
        Generate potential field visualization.

        Args:
            grid_size: Number of points per dimension
            area_size: Size of visualization area in cm

        Returns:
            Array of shape (grid_size, grid_size, 2) with force vectors
        """
        field = np.zeros((grid_size, grid_size, 2))

        # Save current robot state
        orig_x, orig_y = self.robot_x, self.robot_y

        half_size = area_size / 2
        step = area_size / grid_size

        for i in range(grid_size):
            for j in range(grid_size):
                # Calculate world position
                x = -half_size + j * step
                y = -half_size + i * step

                # Temporarily set robot position
                self.robot_x = x
                self.robot_y = y

                # Calculate force at this point
                force = self.compute_force()
                field[i, j, 0] = force.fx
                field[i, j, 1] = force.fy

        # Restore robot state
        self.robot_x = orig_x
        self.robot_y = orig_y

        return field

    def set_gains(self, k_att: float = None, k_rep: float = None):
        """Set potential field gains."""
        if k_att is not None:
            self.k_att = k_att
        if k_rep is not None:
            self.k_rep = k_rep
