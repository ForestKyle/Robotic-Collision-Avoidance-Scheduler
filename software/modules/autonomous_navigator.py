"""
Autonomous navigation controller for ArUco marker target tracking.

Uses behavior tree for decision-making with exploration memory
for intelligent random walk when target is not visible.
"""

import pybullet as p
import numpy as np
import time
from enum import Enum
from typing import Optional, List, Tuple
from collections import deque
from dataclasses import dataclass

from modules.behavior_tree import (
    BehaviorStatus, BehaviorNode, Selector, Sequence, Condition, Action
)
from modules.aruco_simulation import MarkerDetection


class NavigationState(Enum):
    """Navigation state for visual feedback."""
    IDLE = "idle"
    SEARCHING = "searching"
    NAVIGATING = "navigating"
    AVOIDING = "avoiding"
    REACHED = "reached"


class SearchPhase(Enum):
    """Phases of the intelligent search."""
    WAIT = "wait"         # Stop for detection
    FORWARD = "forward"   # Move forward
    TURN = "turn"         # Exploration-biased turn
    AVOID = "avoid"       # Obstacle avoidance turn
    RECOVERY = "recovery" # Stuck recovery maneuver
    SPIRAL_FORWARD = "spiral_forward"
    SPIRAL_TURN = "spiral_turn"


@dataclass
class NavigatorConfig:
    """Configuration for autonomous navigator."""
    detection_range: float = 5.0       # Distance to consider goal reached
    obstacle_distance: float = 1.5     # Distance to trigger avoidance (meters)
    turn_speed: float = 2.0            # Angular velocity for turns
    forward_speed: float = 1.5         # Linear velocity for forward motion
    search_timeout: float = 120.0      # Seconds before fallback search
    wait_duration: float = 0.3         # Seconds to wait for detection
    forward_duration_min: float = 0.5  # Min forward motion duration
    forward_duration_max: float = 2.0  # Max forward motion duration
    use_boustrophedon: bool = True     # Use lawn-mower (True) or spiral (False)
    stuck_timeout: float = 2.0         # Seconds before stuck detection triggers
    motion_stuck_timeout: float = 5.0  # Seconds without progress = stuck


class ExplorationMemory:
    """
    Grid-based spatial tracking with dead reckoning.

    Tracks estimated position using motor commands.
    Provides turn direction bias toward unexplored areas.
    """

    GRID_SIZE = 20          # 20x20 grid
    CELL_SIZE = 2.0         # Simulation units per cell
    DECAY_RATE = 0.98       # Fade old exploration data

    def __init__(self):
        self.grid = np.zeros((self.GRID_SIZE, self.GRID_SIZE), dtype=np.float32)
        # Start at center of grid
        self.position = np.array([self.GRID_SIZE / 2, self.GRID_SIZE / 2], dtype=np.float32)
        self.heading = 0.0  # radians
        self.visit_history = deque(maxlen=20)
        self._mark_visited()

    def _get_cell(self) -> Tuple[int, int]:
        """Get current grid cell indices."""
        x = int(np.clip(self.position[0], 0, self.GRID_SIZE - 1))
        y = int(np.clip(self.position[1], 0, self.GRID_SIZE - 1))
        return (x, y)

    def _mark_visited(self):
        """Mark current cell as visited."""
        cell = self._get_cell()
        self.grid[cell[0], cell[1]] += 1.0
        self.visit_history.append((time.time(), cell))

    def update_forward(self, distance: float):
        """Update position estimate after forward movement."""
        distance_cells = distance / self.CELL_SIZE

        dx = distance_cells * np.cos(self.heading)
        dy = distance_cells * np.sin(self.heading)
        self.position[0] += dx
        self.position[1] += dy

        # Clamp to grid bounds
        self.position[0] = np.clip(self.position[0], 0, self.GRID_SIZE - 1)
        self.position[1] = np.clip(self.position[1], 0, self.GRID_SIZE - 1)

        self._mark_visited()

    def update_turn(self, angle: float):
        """Update heading after turn (angle in radians)."""
        self.heading += angle
        self.heading = np.arctan2(np.sin(self.heading), np.cos(self.heading))

    def get_unexplored_bias(self) -> Tuple[str, float]:
        """
        Get direction bias toward least explored area.

        Returns:
            (direction, strength): "left"/"right"/"none" and bias strength 0-1
        """
        sample_distance = 3

        directions = {
            "left": self.heading + np.pi / 4,
            "forward": self.heading,
            "right": self.heading - np.pi / 4
        }

        exploration_levels = {}
        for name, angle in directions.items():
            sample_x = int(self.position[0] + sample_distance * np.cos(angle))
            sample_y = int(self.position[1] + sample_distance * np.sin(angle))

            sample_x = np.clip(sample_x, 0, self.GRID_SIZE - 1)
            sample_y = np.clip(sample_y, 0, self.GRID_SIZE - 1)

            exploration_levels[name] = self.grid[sample_x, sample_y]

        min_explored = min(exploration_levels.values())
        max_explored = max(exploration_levels.values())

        if max_explored - min_explored < 0.3:
            return ("none", 0.0)

        if exploration_levels["left"] == min_explored:
            strength = (max_explored - min_explored) / (max_explored + 0.1)
            return ("left", min(strength, 1.0))
        elif exploration_levels["right"] == min_explored:
            strength = (max_explored - min_explored) / (max_explored + 0.1)
            return ("right", min(strength, 1.0))
        else:
            return ("none", 0.0)

    def decay(self):
        """Apply decay to exploration grid."""
        self.grid *= self.DECAY_RATE

    def is_oscillating(self, window: float = 5.0) -> bool:
        """Check if robot is oscillating between same cells."""
        current_time = time.time()
        recent = [cell for t, cell in self.visit_history
                  if current_time - t < window]

        if len(recent) < 4:
            return False

        unique_cells = set(recent)
        return len(unique_cells) <= 3 and len(recent) >= 6

    def reset(self):
        """Reset exploration memory."""
        self.grid.fill(0)
        self.position = np.array([self.GRID_SIZE / 2, self.GRID_SIZE / 2], dtype=np.float32)
        self.heading = 0.0
        self.visit_history.clear()
        self._mark_visited()

    def get_coverage(self) -> float:
        """Get percentage of grid cells explored."""
        explored = np.sum(self.grid > 0.1)
        return explored / (self.GRID_SIZE ** 2)


class StuckDetector:
    """
    Multi-level stuck detection adapted for simulation.

    Uses distance values instead of binary IR sensors.
    Levels:
    1. Continuously blocked (>2s at close range)
    2. No forward progress (>5s)
    3. Corner detection (4+ obstacle turns in 8s) or oscillation
    """

    DISTANCE_STUCK_THRESHOLD = 1.5   # meters - considered "blocked"
    STUCK_TIMEOUT = 2.0              # seconds
    MOTION_STUCK_TIMEOUT = 5.0       # seconds
    CORNER_DETECTION_TIMEOUT = 8.0   # seconds
    CORNER_TURN_THRESHOLD = 4

    def __init__(self, exploration: ExplorationMemory):
        self.exploration = exploration
        self.obstacle_turn_times = deque(maxlen=10)
        self.last_successful_forward = time.time()
        self.blocked_start_time = None
        self.stuck_level = 0
        self.stuck_type = None

    def update(self, ultrasonic_distance: float, phase: str,
               obstacle_triggered: bool = False) -> dict:
        """
        Update stuck detection using distance values.

        Args:
            ultrasonic_distance: Distance from ultrasonic sensor (meters)
            phase: Current search phase
            obstacle_triggered: True if turn was triggered by obstacle

        Returns:
            dict with 'stuck_level', 'stuck_type', 'recommended_action'
        """
        current_time = time.time()

        # Convert distance to "blocked" state (replaces IR sensors)
        is_blocked = ultrasonic_distance < self.DISTANCE_STUCK_THRESHOLD

        if obstacle_triggered:
            self.obstacle_turn_times.append(current_time)

        if phase == "forward" and not is_blocked:
            self.last_successful_forward = current_time

        self.stuck_level = 0
        self.stuck_type = None
        action = None

        # Level 1: Continuously blocked
        if is_blocked:
            if self.blocked_start_time is None:
                self.blocked_start_time = current_time
            elif current_time - self.blocked_start_time > self.STUCK_TIMEOUT:
                self.stuck_level = 1
                self.stuck_type = "blocked"
                action = "turn_away"
        else:
            self.blocked_start_time = None

        # Level 2: No forward progress
        if current_time - self.last_successful_forward > self.MOTION_STUCK_TIMEOUT:
            self.stuck_level = max(self.stuck_level, 2)
            self.stuck_type = "motion"
            action = "backup_spin"

        # Level 3: Corner detection
        recent_obstacle_turns = sum(
            1 for t in self.obstacle_turn_times
            if current_time - t < self.CORNER_DETECTION_TIMEOUT
        )
        if recent_obstacle_turns >= self.CORNER_TURN_THRESHOLD:
            self.stuck_level = 3
            self.stuck_type = "corner"
            action = "escape_corner"

        # Level 3: Oscillation
        if self.exploration.is_oscillating():
            self.stuck_level = max(self.stuck_level, 3)
            self.stuck_type = "oscillation"
            action = "break_pattern"

        return {
            'stuck_level': self.stuck_level,
            'stuck_type': self.stuck_type,
            'recommended_action': action
        }

    def report_successful_motion(self):
        """Call after successful recovery to reset timers."""
        self.last_successful_forward = time.time()
        self.obstacle_turn_times.clear()
        self.blocked_start_time = None

    def reset(self):
        """Reset all stuck detection state."""
        self.obstacle_turn_times.clear()
        self.last_successful_forward = time.time()
        self.blocked_start_time = None
        self.stuck_level = 0
        self.stuck_type = None


class BoustrophedonPatternGenerator:
    """
    Generates boustrophedon (lawn-mower) pattern for systematic area coverage.

    Adapted for simulation with appropriate timing values.
    Pattern: Move forward until boundary -> pause -> turn -> pause -> step -> turn -> pause
    """

    # Timing adapted for simulation physics
    FORWARD_SPEED = 1.5          # simulation velocity
    TURN_SPEED = 2.0             # simulation angular velocity
    ROW_STEP_DURATION = 0.5      # seconds to move between rows
    TURN_DURATION = 0.4          # seconds for 90-degree turn
    PAUSE_DURATION = 0.3         # pause after turns for detection
    SCAN_PAUSE_DURATION = 0.25   # minimum for marker detection
    MAX_ROW_DURATION = 10.0      # max time in one direction (safety)

    def __init__(self):
        self.direction = 1
        self.row_count = 0
        self.phase = "forward"
        self.phase_start_time = 0.0
        self.boundary_hit = False

    def start(self):
        """Start or restart the pattern."""
        self.phase = "forward"
        self.phase_start_time = 0.0
        self.boundary_hit = False

    def update(self, current_time: float, boundary_detected: bool = False) -> dict:
        """
        Update pattern state and get current action.

        Args:
            current_time: Current timestamp
            boundary_detected: True if obstacle detected at boundary

        Returns:
            dict with 'action', 'linear_vel', 'angular_vel', 'phase_complete', 'row_complete'
        """
        if self.phase_start_time == 0.0:
            self.phase_start_time = current_time

        elapsed = current_time - self.phase_start_time

        if self.phase == "forward":
            if boundary_detected or elapsed >= self.MAX_ROW_DURATION:
                self.phase = "pause_after_forward"
                self.phase_start_time = current_time
                return {'action': 'stop', 'linear_vel': 0, 'angular_vel': 0,
                        'phase_complete': True, 'row_complete': False}
            return {'action': 'forward', 'linear_vel': self.FORWARD_SPEED, 'angular_vel': 0,
                    'phase_complete': False, 'row_complete': False}

        elif self.phase == "pause_after_forward":
            if elapsed >= self.PAUSE_DURATION:
                self.phase = "turn1"
                self.phase_start_time = current_time
                return {'action': 'stop', 'linear_vel': 0, 'angular_vel': 0,
                        'phase_complete': True, 'row_complete': False}
            return {'action': 'stop', 'linear_vel': 0, 'angular_vel': 0,
                    'phase_complete': False, 'row_complete': False}

        elif self.phase == "turn1":
            if elapsed >= self.TURN_DURATION:
                self.phase = "pause_after_turn1"
                self.phase_start_time = current_time
                return {'action': 'stop', 'linear_vel': 0, 'angular_vel': 0,
                        'phase_complete': True, 'row_complete': False}
            turn_dir = 1 if self.row_count % 2 == 0 else -1
            return {'action': 'turn', 'linear_vel': 0, 'angular_vel': self.TURN_SPEED * turn_dir,
                    'phase_complete': False, 'row_complete': False}

        elif self.phase == "pause_after_turn1":
            if elapsed >= self.PAUSE_DURATION:
                self.phase = "step"
                self.phase_start_time = current_time
                return {'action': 'stop', 'linear_vel': 0, 'angular_vel': 0,
                        'phase_complete': True, 'row_complete': False}
            return {'action': 'stop', 'linear_vel': 0, 'angular_vel': 0,
                    'phase_complete': False, 'row_complete': False}

        elif self.phase == "step":
            if elapsed >= self.ROW_STEP_DURATION:
                self.phase = "turn2"
                self.phase_start_time = current_time
                return {'action': 'stop', 'linear_vel': 0, 'angular_vel': 0,
                        'phase_complete': True, 'row_complete': False}
            return {'action': 'forward', 'linear_vel': self.FORWARD_SPEED, 'angular_vel': 0,
                    'phase_complete': False, 'row_complete': False}

        elif self.phase == "turn2":
            if elapsed >= self.TURN_DURATION:
                self.phase = "scan"
                self.phase_start_time = current_time
                self.row_count += 1
                self.direction *= -1
                return {'action': 'stop', 'linear_vel': 0, 'angular_vel': 0,
                        'phase_complete': True, 'row_complete': True}
            turn_dir = 1 if (self.row_count) % 2 == 0 else -1
            return {'action': 'turn', 'linear_vel': 0, 'angular_vel': self.TURN_SPEED * turn_dir,
                    'phase_complete': False, 'row_complete': False}

        else:  # scan (pause after turn2)
            if elapsed >= self.SCAN_PAUSE_DURATION:
                self.phase = "forward"
                self.phase_start_time = current_time
                return {'action': 'forward', 'linear_vel': self.FORWARD_SPEED, 'angular_vel': 0,
                        'phase_complete': True, 'row_complete': False}
            return {'action': 'stop', 'linear_vel': 0, 'angular_vel': 0,
                    'phase_complete': False, 'row_complete': False}

    def get_progress(self) -> dict:
        """Get current pattern state."""
        return {
            'row_count': self.row_count,
            'direction': self.direction,
            'phase': self.phase,
            'estimated_coverage': min(self.row_count * 0.4 / 3.0, 1.0)
        }

    def reset(self):
        """Reset pattern to beginning."""
        self.direction = 1
        self.row_count = 0
        self.phase = "forward"
        self.phase_start_time = 0.0


class SpiralPatternGenerator:
    """
    Generates outward spiral movement pattern for systematic area coverage.

    Pattern: Move forward N steps, pause, turn 90 degrees, pause, repeat.
    N increases every 2 turns (1,1,2,2,3,3,4,4...).
    """

    STEP_DURATION = 0.6       # seconds per forward step
    TURN_DURATION = 0.35      # seconds for 90-degree turn
    PAUSE_DURATION = 0.35     # seconds to pause for detection
    INITIAL_STEPS = 1
    FORWARD_SPEED = 1.5
    TURN_SPEED = 2.0

    def __init__(self):
        self.steps_per_side = self.INITIAL_STEPS
        self.current_step = 0
        self.sides_completed = 0
        self.phase = "forward"
        self.phase_start_time = 0.0
        self.turn_direction = 1  # Always turn right for consistent spiral

    def start(self):
        """Start or restart the spiral pattern."""
        self.phase = "forward"
        self.phase_start_time = 0.0

    def update(self, current_time: float) -> dict:
        """
        Update spiral state and get current action.

        Returns:
            dict with 'action', 'linear_vel', 'angular_vel', 'phase_complete', 'leg_complete'
        """
        if self.phase_start_time == 0.0:
            self.phase_start_time = current_time

        elapsed = current_time - self.phase_start_time
        phase_complete = False
        leg_complete = False

        if self.phase == "forward":
            if elapsed >= self.STEP_DURATION:
                phase_complete = True
                self.phase = "pause_after_forward"
                self.phase_start_time = 0.0

            return {
                'action': 'forward',
                'linear_vel': self.FORWARD_SPEED,
                'angular_vel': 0,
                'phase_complete': phase_complete,
                'leg_complete': False
            }

        elif self.phase == "pause_after_forward":
            if elapsed >= self.PAUSE_DURATION:
                phase_complete = True
                self.current_step += 1

                if self.current_step >= self.steps_per_side:
                    self.phase = "turn"
                    self.current_step = 0
                else:
                    self.phase = "forward"

                self.phase_start_time = 0.0

            return {
                'action': 'stop',
                'linear_vel': 0,
                'angular_vel': 0,
                'phase_complete': phase_complete,
                'leg_complete': False
            }

        elif self.phase == "turn":
            if elapsed >= self.TURN_DURATION:
                phase_complete = True
                self.phase = "pause_after_turn"
                self.phase_start_time = 0.0

            return {
                'action': 'turn',
                'linear_vel': 0,
                'angular_vel': -self.TURN_SPEED,  # Turn right
                'phase_complete': phase_complete,
                'leg_complete': False
            }

        else:  # pause_after_turn
            if elapsed >= self.PAUSE_DURATION:
                phase_complete = True
                leg_complete = True
                self.sides_completed += 1

                if self.sides_completed % 2 == 0:
                    self.steps_per_side += 1

                self.phase = "forward"
                self.phase_start_time = 0.0

            return {
                'action': 'stop',
                'linear_vel': 0,
                'angular_vel': 0,
                'phase_complete': phase_complete,
                'leg_complete': leg_complete
            }

    def get_progress(self) -> dict:
        """Get current spiral state for status reporting."""
        return {
            'steps_per_side': self.steps_per_side,
            'current_step': self.current_step,
            'sides_completed': self.sides_completed,
            'phase': self.phase,
            'ring': self.sides_completed // 4 + 1
        }

    def reset(self):
        """Reset spiral to beginning."""
        self.steps_per_side = self.INITIAL_STEPS
        self.current_step = 0
        self.sides_completed = 0
        self.phase = "forward"
        self.phase_start_time = 0.0


class AutonomousNavigator:
    """
    Autonomous navigation using behavior tree and exploration memory.

    Navigation states:
    - IDLE: Waiting for target
    - SEARCHING: Random walk looking for target marker
    - NAVIGATING: Moving toward detected marker
    - AVOIDING: Obstacle avoidance
    - REACHED: Goal reached
    """

    # State colors for visualization
    STATE_COLORS = {
        NavigationState.IDLE: [0.5, 0.5, 0.5],      # Gray
        NavigationState.SEARCHING: [1.0, 1.0, 0.0],  # Yellow
        NavigationState.NAVIGATING: [0.0, 1.0, 0.0], # Green
        NavigationState.AVOIDING: [1.0, 0.0, 0.0],   # Red
        NavigationState.REACHED: [0.0, 1.0, 1.0],    # Cyan
    }

    def __init__(self, config: Optional[NavigatorConfig] = None):
        """Initialize the autonomous navigator."""
        self.config = config or NavigatorConfig()

        # State
        self.state = NavigationState.IDLE
        self.target_marker_id: Optional[int] = None
        self.target_detection: Optional[MarkerDetection] = None
        self.goal_reached = False

        # Search state
        self.search_phase = SearchPhase.WAIT
        self.phase_start_time = time.time()
        self.phase_duration = 0.0

        # Exploration
        self.exploration = ExplorationMemory()

        # Stuck detection
        self.stuck_detector = StuckDetector(self.exploration)

        # Pattern generators
        self.boustrophedon = BoustrophedonPatternGenerator()
        self.spiral = SpiralPatternGenerator()

        # Recovery state
        self.recovery_action = None
        self.recovery_start = 0.0
        self.recovery_duration = 1.0

        # Last ultrasonic reading
        self.last_ultrasonic_distance = float('inf')
        self._ultrasonic = None

        # Timing
        self.start_time: Optional[float] = None

        # Last commanded velocities
        self.linear_vel = 0.0
        self.angular_vel = 0.0

        # Build behavior tree
        self._build_behavior_tree()

    def _build_behavior_tree(self):
        """Build the behavior tree for navigation."""
        # Root selector: try each behavior in priority order
        self.behavior_tree = Selector("RootSelector", [
            # Priority 1: Check if goal reached
            Sequence("GoalCheck", [
                Condition("IsGoalReached", self._is_goal_reached),
                Action("StopAtGoal", self._action_stop_at_goal)
            ]),

            # Priority 2: Obstacle avoidance
            Sequence("AvoidObstacle", [
                Condition("ObstacleAhead", self._is_obstacle_ahead),
                Action("AvoidAction", self._action_avoid_obstacle)
            ]),

            # Priority 3: Navigate to target if visible
            Sequence("NavigateToTarget", [
                Condition("TargetVisible", self._is_target_visible),
                Action("MoveToTarget", self._action_move_to_target)
            ]),

            # Priority 4: Random search
            Action("RandomSearch", self._action_random_search)
        ])

    def set_target(self, marker_id: int):
        """Set the target marker ID to navigate to."""
        self.target_marker_id = marker_id
        self.goal_reached = False
        self.state = NavigationState.SEARCHING
        self.start_time = time.time()
        self.exploration.reset()

    def update(self, robot_pos: List[float], robot_orn,
               ultrasonic_reading: dict,
               marker_detections: List[MarkerDetection]) -> Tuple[float, float]:
        """
        Update navigation and return commanded velocities.

        Args:
            robot_pos: [x, y, z] robot position
            robot_orn: Robot orientation quaternion
            ultrasonic_reading: dict from UltrasonicSensor.get_distance()
            marker_detections: ArUco marker detections

        Returns:
            (linear_vel, angular_vel) commanded velocities
        """
        # Store current sensor data for behavior tree conditions
        self._robot_pos = robot_pos
        self._robot_orn = robot_orn
        self._ultrasonic = ultrasonic_reading
        self.last_ultrasonic_distance = ultrasonic_reading['distance']
        self._marker_detections = marker_detections

        # Update target detection
        self._update_target_detection()

        # Decay exploration memory
        self.exploration.decay()

        # Tick behavior tree
        self.behavior_tree.tick()

        return self.linear_vel, self.angular_vel

    def _update_target_detection(self):
        """Update target marker detection."""
        self.target_detection = None
        if self.target_marker_id is not None:
            for detection in self._marker_detections:
                if detection.marker_id == self.target_marker_id and detection.is_visible:
                    self.target_detection = detection
                    break

    # Condition functions
    def _is_goal_reached(self) -> bool:
        """Check if goal has been reached."""
        if self.target_detection is None:
            return False
        return self.target_detection.distance < self.config.detection_range

    def _is_obstacle_ahead(self) -> bool:
        """Check if obstacle is directly ahead using ultrasonic sensor."""
        if self._ultrasonic is None:
            return False
        return self._ultrasonic['distance'] < self.config.obstacle_distance

    def _is_target_visible(self) -> bool:
        """Check if target marker is visible."""
        return self.target_detection is not None and self.target_detection.is_visible

    # Action functions
    def _action_stop_at_goal(self) -> BehaviorStatus:
        """Stop at goal and update state."""
        self.linear_vel = 0.0
        self.angular_vel = 0.0
        self.state = NavigationState.REACHED
        self.goal_reached = True
        return BehaviorStatus.SUCCESS

    def _action_avoid_obstacle(self) -> BehaviorStatus:
        """Perform obstacle avoidance using ultrasonic sensor."""
        self.state = NavigationState.AVOIDING

        # With single front ultrasonic, we alternate turn direction
        # Use exploration bias to choose turn direction
        bias_dir, bias_strength = self.exploration.get_unexplored_bias()

        if bias_dir == "left" and bias_strength > 0.3:
            self.angular_vel = self.config.turn_speed
        elif bias_dir == "right" and bias_strength > 0.3:
            self.angular_vel = -self.config.turn_speed
        else:
            # Random turn direction if no clear bias
            if not hasattr(self, '_avoid_turn_dir') or np.random.random() < 0.1:
                self._avoid_turn_dir = np.random.choice([-1, 1])
            self.angular_vel = self.config.turn_speed * self._avoid_turn_dir

        # Backup slightly while turning
        self.linear_vel = -0.2

        return BehaviorStatus.RUNNING

    def _action_move_to_target(self) -> BehaviorStatus:
        """Navigate toward visible target marker."""
        self.state = NavigationState.NAVIGATING

        if self.target_detection is None:
            return BehaviorStatus.FAILURE

        # Calculate turn toward target
        angle_error = self.target_detection.angle

        if abs(angle_error) > 0.1:
            # Turn toward target
            self.angular_vel = self.config.turn_speed * np.sign(angle_error)
            self.linear_vel = self.config.forward_speed * 0.5
        else:
            # Move forward
            self.angular_vel = angle_error * 2.0  # Proportional correction
            self.linear_vel = self.config.forward_speed

        return BehaviorStatus.RUNNING

    def _action_random_search(self) -> BehaviorStatus:
        """Perform systematic search using pattern generators."""
        self.state = NavigationState.SEARCHING

        current_time = time.time()

        # Check for stuck conditions
        stuck_status = self.stuck_detector.update(
            self.last_ultrasonic_distance,
            self.search_phase.value,
            obstacle_triggered=(self.search_phase == SearchPhase.AVOID)
        )

        # Handle stuck recovery
        if stuck_status['stuck_level'] >= 2:
            return self._execute_recovery(current_time, stuck_status['recommended_action'])

        # Handle recovery phase if active
        if self.search_phase == SearchPhase.RECOVERY:
            return self._execute_recovery_phase(current_time)

        # Check for obstacles - switch to avoid mode
        if self._ultrasonic and self._ultrasonic['blocked']:
            self.search_phase = SearchPhase.AVOID
            self.phase_start_time = current_time
            self.phase_duration = np.random.uniform(0.5, 1.0)
            self._turn_direction = np.random.choice([-1, 1])
            return BehaviorStatus.RUNNING

        # Handle avoid phase
        if self.search_phase == SearchPhase.AVOID:
            return self._execute_avoid_phase(current_time)

        # Use selected pattern generator
        if self.config.use_boustrophedon:
            return self._execute_boustrophedon_search(current_time)
        else:
            return self._execute_spiral_search(current_time)

    def _execute_recovery(self, current_time: float, action: str) -> BehaviorStatus:
        """Start recovery from stuck state."""
        self.search_phase = SearchPhase.RECOVERY
        self.recovery_action = action
        self.recovery_start = current_time
        self.recovery_duration = 1.5
        return BehaviorStatus.RUNNING

    def _execute_recovery_phase(self, current_time: float) -> BehaviorStatus:
        """Execute stuck recovery maneuver."""
        phase_elapsed = current_time - self.recovery_start

        if phase_elapsed >= self.recovery_duration:
            # Recovery complete - restart pattern
            self.search_phase = SearchPhase.WAIT
            self.stuck_detector.report_successful_motion()
            self.boustrophedon.start()
            self.spiral.start()
            return BehaviorStatus.RUNNING

        # Execute recovery action
        if self.recovery_action == "backup_spin":
            self.linear_vel = -self.config.forward_speed * 0.5
            self.angular_vel = self.config.turn_speed * 1.5
        elif self.recovery_action == "escape_corner":
            self.linear_vel = -self.config.forward_speed
            self.angular_vel = self.config.turn_speed * 2.0
        elif self.recovery_action == "break_pattern":
            self.linear_vel = self.config.forward_speed
            self.angular_vel = self.config.turn_speed * np.random.choice([-1, 1])
        else:  # turn_away
            self.linear_vel = -self.config.forward_speed * 0.3
            self.angular_vel = self.config.turn_speed

        return BehaviorStatus.RUNNING

    def _execute_avoid_phase(self, current_time: float) -> BehaviorStatus:
        """Execute obstacle avoidance turn."""
        phase_elapsed = current_time - self.phase_start_time

        if phase_elapsed < self.phase_duration:
            self.linear_vel = -0.2  # Slight backup
            self.angular_vel = self._turn_direction * self.config.turn_speed * 1.5
        else:
            # Done avoiding - restart search
            self.search_phase = SearchPhase.WAIT
            self.boustrophedon.start()
            self.spiral.start()

        return BehaviorStatus.RUNNING

    def _execute_boustrophedon_search(self, current_time: float) -> BehaviorStatus:
        """Execute boustrophedon (lawn-mower) pattern search."""
        # Check for boundary (obstacle ahead)
        boundary_detected = self._ultrasonic and self._ultrasonic['distance'] < self.config.obstacle_distance * 1.5

        pattern_state = self.boustrophedon.update(current_time, boundary_detected)

        self.linear_vel = pattern_state.get('linear_vel', 0)
        self.angular_vel = pattern_state.get('angular_vel', 0)

        # Update exploration on forward phases
        if pattern_state['phase_complete'] and pattern_state['action'] == 'forward':
            distance = self.config.forward_speed * 0.3
            self.exploration.update_forward(distance)

        return BehaviorStatus.RUNNING

    def _execute_spiral_search(self, current_time: float) -> BehaviorStatus:
        """Execute expanding spiral pattern search."""
        pattern_state = self.spiral.update(current_time)

        self.linear_vel = pattern_state.get('linear_vel', 0)
        self.angular_vel = pattern_state.get('angular_vel', 0)

        # Update exploration on leg completion
        if pattern_state['leg_complete']:
            distance = self.spiral.STEP_DURATION * self.config.forward_speed * self.spiral.steps_per_side
            self.exploration.update_forward(distance)

        return BehaviorStatus.RUNNING

    def _start_wait_phase(self):
        """Start wait phase for detection."""
        self.search_phase = SearchPhase.WAIT
        self.phase_start_time = time.time()

    def _start_forward_phase(self):
        """Start forward motion phase."""
        self.search_phase = SearchPhase.FORWARD
        self.phase_start_time = time.time()
        self.phase_duration = np.random.uniform(
            self.config.forward_duration_min,
            self.config.forward_duration_max
        )

    def _start_turn_phase(self, obstacle_triggered: bool = False):
        """Start turn phase (legacy method, kept for compatibility)."""
        if obstacle_triggered:
            self.search_phase = SearchPhase.AVOID
            self.phase_duration = np.random.uniform(0.5, 1.5)

            # Use exploration bias to choose turn direction
            bias_dir, bias_strength = self.exploration.get_unexplored_bias()
            if bias_dir == "left" and bias_strength > 0.3:
                self._turn_direction = 1.0
            elif bias_dir == "right" and bias_strength > 0.3:
                self._turn_direction = -1.0
            else:
                self._turn_direction = np.random.choice([-1.0, 1.0])
        else:
            self.search_phase = SearchPhase.TURN
            self.phase_duration = np.random.uniform(0.3, 1.0)

            # Use exploration bias
            bias_dir, bias_strength = self.exploration.get_unexplored_bias()
            if bias_dir == "left" and np.random.random() < bias_strength:
                self._turn_direction = 1.0
            elif bias_dir == "right" and np.random.random() < bias_strength:
                self._turn_direction = -1.0
            else:
                self._turn_direction = np.random.choice([-1.0, 1.0])

        self.phase_start_time = time.time()

    def visualize_state(self, robot_pos: List[float]):
        """Draw state indicator above robot."""
        color = self.STATE_COLORS.get(self.state, [1, 1, 1])
        p.addUserDebugLine(
            robot_pos,
            [robot_pos[0], robot_pos[1], robot_pos[2] + 1.0],
            lineColorRGB=color,
            lineWidth=3,
            lifeTime=0.1
        )

    def reset(self):
        """Reset navigator state."""
        self.state = NavigationState.IDLE
        self.target_marker_id = None
        self.target_detection = None
        self.goal_reached = False
        self.search_phase = SearchPhase.WAIT
        self.phase_start_time = time.time()
        self.linear_vel = 0.0
        self.angular_vel = 0.0
        self.last_ultrasonic_distance = float('inf')
        self._ultrasonic = None
        self.exploration.reset()
        self.stuck_detector.reset()
        self.boustrophedon.reset()
        self.spiral.reset()
        self.behavior_tree.reset()
