"""
Autonomous navigation controller for ArUco marker target tracking.

Uses behavior tree for decision-making with state machine for LED feedback.
Combines IR sensors and vision depth for obstacle avoidance.
"""

import os
import sys
import time
import random
import threading
from collections import deque
from enum import Enum
from typing import Optional, Callable

import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from utils.debug_logger import get_logger

from navigation.behavior_tree import (
    BehaviorStatus, BehaviorNode, Selector, Sequence, Condition, Action
)
from vision.collision_predictor import ThreatLevel, get_overall_threat, get_min_ttc


class NavigationState(Enum):
    """Navigation state for LED feedback."""
    IDLE = "idle"
    SEARCHING = "searching"
    NAVIGATING = "navigating"
    AVOIDING = "avoiding"
    REACHED = "reached"


class SearchPhase(Enum):
    """Phases of the intelligent random walk search."""
    WAIT = "wait"         # Stop for camera detection
    FORWARD = "forward"   # Move forward (Levy flight duration)
    TURN = "turn"         # Exploration-biased turn
    AVOID = "avoid"       # Proactive avoidance turn
    RECOVERY = "recovery" # Stuck recovery maneuver
    # Spiral search phases
    SPIRAL_FORWARD = "spiral_forward"  # Moving forward in spiral leg
    SPIRAL_TURN = "spiral_turn"        # 90° turn for next spiral leg


class ExplorationMemory:
    """
    Lightweight grid-based spatial tracking with dead reckoning.

    Tracks estimated position using motor commands (no encoders).
    Provides turn direction bias toward unexplored areas.
    Uses decay to handle drift over time.
    """

    GRID_SIZE = 20          # 20x20 grid
    CELL_SIZE = 50.0        # cm per cell (1m x 1m total)
    DECAY_RATE = 0.98       # Fade old exploration data each step
    CALIBRATION_FACTOR = 0.67  # cm per (duration * speed)
    TURN_RATE = 3.0         # degrees per (duration * speed)

    def __init__(self):
        self.grid = np.zeros((self.GRID_SIZE, self.GRID_SIZE), dtype=np.float32)
        # Start at center of grid
        self.position = np.array([self.GRID_SIZE / 2, self.GRID_SIZE / 2], dtype=np.float32)
        self.heading = 0.0  # radians, 0 = positive X (right)
        self.visit_history = deque(maxlen=20)
        self._mark_visited()

    def _get_cell(self) -> tuple:
        """Get current grid cell indices."""
        x = int(np.clip(self.position[0], 0, self.GRID_SIZE - 1))
        y = int(np.clip(self.position[1], 0, self.GRID_SIZE - 1))
        return (x, y)

    def _mark_visited(self):
        """Mark current cell as visited."""
        cell = self._get_cell()
        self.grid[cell[0], cell[1]] += 1.0
        self.visit_history.append((time.time(), cell))

    def update_forward(self, duration: float, speed: int):
        """Update position estimate after forward movement."""
        # Estimate distance traveled
        distance_cm = duration * speed * self.CALIBRATION_FACTOR
        distance_cells = distance_cm / self.CELL_SIZE

        # Update position based on heading
        dx = distance_cells * np.cos(self.heading)
        dy = distance_cells * np.sin(self.heading)
        self.position[0] += dx
        self.position[1] += dy

        # Clamp to grid bounds
        self.position[0] = np.clip(self.position[0], 0, self.GRID_SIZE - 1)
        self.position[1] = np.clip(self.position[1], 0, self.GRID_SIZE - 1)

        self._mark_visited()

    def update_turn(self, duration: float, direction: str, speed: int):
        """Update heading estimate after turn."""
        angle_change = np.deg2rad(duration * speed * self.TURN_RATE)
        if direction == "left":
            self.heading += angle_change
        else:
            self.heading -= angle_change
        # Normalize to [-pi, pi]
        self.heading = np.arctan2(np.sin(self.heading), np.cos(self.heading))

    def get_unexplored_bias(self) -> tuple:
        """
        Get direction bias toward least explored area.

        Returns:
            (direction, strength): "left"/"right"/"none" and bias strength 0-1
        """
        cell = self._get_cell()

        # Sample exploration levels in 3 directions (left, forward, right)
        # Look 3 cells ahead in each direction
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

            # Clamp to grid
            sample_x = np.clip(sample_x, 0, self.GRID_SIZE - 1)
            sample_y = np.clip(sample_y, 0, self.GRID_SIZE - 1)

            exploration_levels[name] = self.grid[sample_x, sample_y]

        # Find least explored direction
        min_explored = min(exploration_levels.values())
        max_explored = max(exploration_levels.values())

        if max_explored - min_explored < 0.3:
            # All directions similarly explored
            return ("none", 0.0)

        # Bias toward least explored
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
        """Check if robot is oscillating between same 2-3 cells."""
        current_time = time.time()
        recent = [cell for t, cell in self.visit_history
                  if current_time - t < window]

        if len(recent) < 4:
            return False

        # Check if only visiting 2-3 unique cells
        unique_cells = set(recent)
        return len(unique_cells) <= 3 and len(recent) >= 6

    def get_coverage(self) -> float:
        """Get percentage of grid cells explored."""
        explored = np.sum(self.grid > 0.1)
        return explored / (self.GRID_SIZE ** 2)

    def reset(self):
        """Reset exploration memory."""
        self.grid.fill(0)
        self.position = np.array([self.GRID_SIZE / 2, self.GRID_SIZE / 2], dtype=np.float32)
        self.heading = 0.0
        self.visit_history.clear()
        self._mark_visited()


class StuckDetector:
    """
    Multi-level stuck detection with pattern recognition.

    Levels:
    1. IR stuck: Sensor continuously triggered >2s
    2. Motion stuck: No forward progress >5s
    3. Corner stuck: 4+ obstacle-triggered turns in 8s
    3. Oscillation: Repeated visit to same 2-3 cells
    """

    IR_STUCK_TIMEOUT = 2.0        # seconds
    MOTION_STUCK_TIMEOUT = 5.0    # seconds
    CORNER_DETECTION_TIMEOUT = 8.0 # seconds
    CORNER_TURN_THRESHOLD = 4     # obstacle turns to trigger

    def __init__(self, exploration: ExplorationMemory):
        self.exploration = exploration
        self.obstacle_turn_times = deque(maxlen=10)
        self.last_successful_forward = time.time()
        self.ir_left_stuck_start = None
        self.ir_right_stuck_start = None
        self.stuck_level = 0
        self.stuck_type = None

    def update(self, ir_left: bool, ir_right: bool,
               phase: str, obstacle_triggered: bool = False) -> dict:
        """
        Update stuck detection and return status.

        Args:
            ir_left: Left IR sensor reading
            ir_right: Right IR sensor reading
            phase: Current search phase ("forward", "turn", etc.)
            obstacle_triggered: True if turn was triggered by obstacle

        Returns:
            dict with 'stuck_level', 'stuck_type', 'recommended_action'
        """
        current_time = time.time()

        # Track obstacle-triggered turns for corner detection
        if obstacle_triggered:
            self.obstacle_turn_times.append(current_time)

        # Track successful forward motion
        if phase == "forward" and not ir_left and not ir_right:
            self.last_successful_forward = current_time

        # Reset stuck state
        self.stuck_level = 0
        self.stuck_type = None
        action = None

        # Level 1: IR sensor stuck
        if ir_left:
            if self.ir_left_stuck_start is None:
                self.ir_left_stuck_start = current_time
            elif current_time - self.ir_left_stuck_start > self.IR_STUCK_TIMEOUT:
                self.stuck_level = 1
                self.stuck_type = "ir_left"
                action = "reset_ir"
        else:
            self.ir_left_stuck_start = None

        if ir_right:
            if self.ir_right_stuck_start is None:
                self.ir_right_stuck_start = current_time
            elif current_time - self.ir_right_stuck_start > self.IR_STUCK_TIMEOUT:
                self.stuck_level = 1
                self.stuck_type = "ir_right"
                action = "reset_ir"
        else:
            self.ir_right_stuck_start = None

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
        self.ir_left_stuck_start = None
        self.ir_right_stuck_start = None

    def reset(self):
        """Reset all stuck detection state."""
        self.obstacle_turn_times.clear()
        self.last_successful_forward = time.time()
        self.ir_left_stuck_start = None
        self.ir_right_stuck_start = None
        self.stuck_level = 0
        self.stuck_type = None


class SpiralPatternGenerator:
    """
    Generates outward spiral movement pattern for systematic area coverage.

    Pattern: Move forward N steps, PAUSE, turn 90°, PAUSE, repeat.
    N increases every 2 turns (1,1,2,2,3,3,4,4...).
    This creates an expanding square spiral that covers the area systematically.
    Pauses allow the camera to detect markers while stationary.
    """

    STEP_DURATION = 0.6       # Seconds per forward movement step (reduced from 1.0)
    TURN_DURATION = 0.35      # Seconds for 90-degree turn (reduced from 0.5)
    PAUSE_DURATION = 0.35     # Seconds to pause for camera detection (reduced from 1.0)
    INITIAL_STEPS = 1         # Starting steps per side

    def __init__(self):
        self.steps_per_side = self.INITIAL_STEPS
        self.current_step = 0
        self.sides_completed = 0
        # Phases: "forward" -> "pause_after_forward" -> "turn" -> "pause_after_turn" -> "forward"
        self.phase = "forward"
        self.phase_start_time = 0.0
        self.turn_direction = "right"  # Always turn right for consistent spiral

    def start(self):
        """Start or restart the spiral pattern."""
        self.phase = "forward"
        self.phase_start_time = 0.0

    def update(self, current_time: float) -> dict:
        """
        Update spiral state and get current action.

        Args:
            current_time: Current timestamp

        Returns:
            dict with 'action', 'phase_complete', 'leg_complete'
            action: "forward", "stop", or "turn_right"
            phase_complete: True if current phase just finished
            leg_complete: True if a full spiral leg (all steps + turn) completed
        """
        # Initialize phase start time on first call
        if self.phase_start_time == 0.0:
            self.phase_start_time = current_time

        elapsed = current_time - self.phase_start_time
        phase_complete = False
        leg_complete = False

        if self.phase == "forward":
            if elapsed >= self.STEP_DURATION:
                # Forward step complete - now pause
                phase_complete = True
                self.phase = "pause_after_forward"
                self.phase_start_time = 0.0

            return {
                'action': 'forward',
                'phase_complete': phase_complete,
                'leg_complete': False
            }

        elif self.phase == "pause_after_forward":
            if elapsed >= self.PAUSE_DURATION:
                # Pause complete
                phase_complete = True
                self.current_step += 1

                if self.current_step >= self.steps_per_side:
                    # All forward steps done for this leg, time to turn
                    self.phase = "turn"
                    self.current_step = 0
                else:
                    # More steps to go
                    self.phase = "forward"

                self.phase_start_time = 0.0

            return {
                'action': 'stop',
                'phase_complete': phase_complete,
                'leg_complete': False
            }

        elif self.phase == "turn":
            if elapsed >= self.TURN_DURATION:
                # Turn complete - now pause
                phase_complete = True
                self.phase = "pause_after_turn"
                self.phase_start_time = 0.0

            return {
                'action': 'turn_right',
                'phase_complete': phase_complete,
                'leg_complete': False
            }

        else:  # pause_after_turn
            if elapsed >= self.PAUSE_DURATION:
                # Pause complete - leg is done
                phase_complete = True
                leg_complete = True
                self.sides_completed += 1

                # Increase step count every 2 sides (completing one "ring")
                if self.sides_completed % 2 == 0:
                    self.steps_per_side += 1

                self.phase = "forward"
                self.phase_start_time = 0.0

            return {
                'action': 'stop',
                'phase_complete': phase_complete,
                'leg_complete': leg_complete
            }

    def reset(self):
        """Reset spiral to beginning."""
        self.steps_per_side = self.INITIAL_STEPS
        self.current_step = 0
        self.sides_completed = 0
        self.phase = "forward"
        self.phase_start_time = 0.0

    def get_progress(self) -> dict:
        """Get current spiral state for status reporting."""
        return {
            'steps_per_side': self.steps_per_side,
            'current_step': self.current_step,
            'sides_completed': self.sides_completed,
            'phase': self.phase,
            'ring': self.sides_completed // 4 + 1
        }


class BoustrophedonPatternGenerator:
    """
    Generates boustrophedon (lawn-mower) pattern for systematic area coverage.

    Optimized for 3m x 3m space with ArUco marker detection.
    Pattern: Move forward until boundary -> pause -> turn -> pause -> step -> turn -> pause
    Pauses after turns allow camera to detect markers while stationary.
    """

    # Optimized timing for 3m space
    FORWARD_SPEED = 24              # +10%
    TURN_SPEED = 21                 # +10%
    ROW_STEP_DURATION = 0.4         # Time to move between rows (~20cm)
    TURN_DURATION = 0.35            # 90-degree turn
    PAUSE_DURATION = 0.35           # Pause after turns for camera detection
    SCAN_PAUSE_DURATION = 0.3       # Minimum for ArUco detection
    MAX_ROW_DURATION = 8.0          # Max time in one direction (safety)

    def __init__(self):
        self.direction = 1          # 1 = forward, -1 = reverse
        self.row_count = 0
        # Phases: forward -> pause_after_forward -> turn1 -> pause_after_turn1 -> step -> turn2 -> scan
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
            boundary_detected: True if IR/collision detected boundary

        Returns:
            dict with 'action', 'speed', 'phase_complete', 'row_complete'
        """
        if self.phase_start_time == 0.0:
            self.phase_start_time = current_time

        elapsed = current_time - self.phase_start_time

        if self.phase == "forward":
            if boundary_detected or elapsed >= self.MAX_ROW_DURATION:
                self.phase = "pause_after_forward"
                self.phase_start_time = current_time
                return {'action': 'stop', 'speed': 0,
                        'phase_complete': True, 'row_complete': False}
            return {'action': 'forward', 'speed': self.FORWARD_SPEED,
                    'phase_complete': False, 'row_complete': False}

        elif self.phase == "pause_after_forward":
            if elapsed >= self.PAUSE_DURATION:
                self.phase = "turn1"
                self.phase_start_time = current_time
                return {'action': 'stop', 'speed': 0,
                        'phase_complete': True, 'row_complete': False}
            return {'action': 'stop', 'speed': 0,
                    'phase_complete': False, 'row_complete': False}

        elif self.phase == "turn1":
            if elapsed >= self.TURN_DURATION:
                self.phase = "pause_after_turn1"
                self.phase_start_time = current_time
                return {'action': 'stop', 'speed': 0,
                        'phase_complete': True, 'row_complete': False}
            turn_dir = "right" if self.row_count % 2 == 0 else "left"
            return {'action': f'turn_{turn_dir}', 'speed': self.TURN_SPEED,
                    'phase_complete': False, 'row_complete': False}

        elif self.phase == "pause_after_turn1":
            if elapsed >= self.PAUSE_DURATION:
                self.phase = "step"
                self.phase_start_time = current_time
                return {'action': 'stop', 'speed': 0,
                        'phase_complete': True, 'row_complete': False}
            return {'action': 'stop', 'speed': 0,
                    'phase_complete': False, 'row_complete': False}

        elif self.phase == "step":
            if elapsed >= self.ROW_STEP_DURATION:
                self.phase = "turn2"
                self.phase_start_time = current_time
                return {'action': 'stop', 'speed': 0,
                        'phase_complete': True, 'row_complete': False}
            return {'action': 'forward', 'speed': self.FORWARD_SPEED,
                    'phase_complete': False, 'row_complete': False}

        elif self.phase == "turn2":
            if elapsed >= self.TURN_DURATION:
                self.phase = "scan"
                self.phase_start_time = current_time
                self.row_count += 1
                self.direction *= -1
                return {'action': 'stop', 'speed': 0,
                        'phase_complete': True, 'row_complete': True}
            turn_dir = "right" if (self.row_count) % 2 == 0 else "left"
            return {'action': f'turn_{turn_dir}', 'speed': self.TURN_SPEED,
                    'phase_complete': False, 'row_complete': False}

        else:  # scan (pause after turn2)
            if elapsed >= self.SCAN_PAUSE_DURATION:
                self.phase = "forward"
                self.phase_start_time = current_time
                return {'action': 'forward', 'speed': self.FORWARD_SPEED,
                        'phase_complete': True, 'row_complete': False}
            return {'action': 'stop', 'speed': 0,
                    'phase_complete': False, 'row_complete': False}

    def handle_obstacle(self) -> dict:
        """Save state for mid-row obstacle recovery."""
        return {
            'phase': self.phase,
            'direction': self.direction,
            'row_count': self.row_count
        }

    def resume_from_obstacle(self, saved_state: dict):
        """Resume pattern from saved state."""
        self.direction = saved_state['direction']
        self.row_count = saved_state['row_count']
        self.phase = "forward"
        self.phase_start_time = 0.0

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


class AutonomousNavigator:
    """
    Autonomous navigation controller for navigating to ArUco marker targets.

    Uses behavior tree for decision-making:
    - EmergencyStop: IR detects close obstacle → stop immediately
    - SearchForTarget: Random walk to explore and find target marker
    - NavigateToTarget: Move toward marker, avoid obstacles
    - ReachedTarget: Stop and signal success

    Random Walk Search:
    - Alternates between moving forward and random turns
    - Bounces off obstacles using IR sensors
    - Assumes enclosed space for safe exploration

    LED Feedback:
    - Blue: Searching for target (random walk)
    - Yellow: Navigating to target
    - Red: Avoiding obstacle
    - Green: Target reached (success)
    """

    # Configuration
    TARGET_REACHED_DISTANCE = 50  # cm
    SEARCH_ROTATION_SPEED = 21    # +10%
    NAVIGATION_SPEED = 29         # +10%
    OBSTACLE_CLOSE_THRESHOLD = 15  # cm (vision-based) - very close only
    STEERING_GAIN = 10  # Proportional steering gain

    # Random walk configuration
    RANDOM_WALK_SPEED = 24        # +10%
    RANDOM_WALK_MIN_FORWARD = 0.5  # seconds
    RANDOM_WALK_MAX_FORWARD = 3.0  # seconds
    RANDOM_WALK_MIN_TURN = 0.3     # seconds
    RANDOM_WALK_MAX_TURN = 1.5     # seconds

    # Intelligent search configuration
    PROACTIVE_AVOID_DISTANCE = 0.4  # meters - start avoiding before IR triggers
    DEPTH_CHECK_INTERVAL = 0.2      # seconds between depth checks
    LEVY_SHORT_PROB = 0.70          # 70% short steps
    LEVY_MEDIUM_PROB = 0.25         # 25% medium steps (5% long)
    LEVY_LONG_MULTIPLIER = 1.5      # Long steps are 1.5x max
    EXPLORATION_BIAS_THRESHOLD = 0.5  # Min bias strength to use
    WAIT_DURATION = 0.35            # Seconds to wait for camera (reduced from 0.8)

    # Collision prediction integration
    TTC_CRITICAL_THRESHOLD = 1.0    # Emergency stop below this TTC (seconds)
    TTC_DANGER_THRESHOLD = 2.0      # Stop/turn below this TTC
    CAUTION_SPEED_FACTOR = 0.6      # Speed reduction during CAUTION (60% speed)
    MAX_VISION_AGE_MS = 500         # Ignore stale collision predictions

    def __init__(
        self,
        robot,
        shared_state,
        target_marker_id: int = 0,
        frame_width: int = 640,
        on_state_change: Optional[Callable[[NavigationState], None]] = None,
        navigation_speed: Optional[int] = None,
        search_speed: Optional[int] = None,
        random_walk_speed: Optional[int] = None
    ):
        """
        Initialize autonomous navigator.

        Args:
            robot: Robot controller with motor and LED control
            shared_state: SharedState for vision results
            target_marker_id: ArUco marker ID to navigate to
            frame_width: Camera frame width for steering calculation
            on_state_change: Callback when navigation state changes
            navigation_speed: Motor speed when navigating (default from class constant)
            search_speed: Motor speed when searching (default from class constant)
            random_walk_speed: Motor speed for random walk (default from class constant)
        """
        self.robot = robot
        self.shared_state = shared_state
        self.target_marker_id = target_marker_id
        self.frame_width = frame_width
        self.on_state_change = on_state_change

        # Configurable motor speeds (override class constants if provided)
        self.navigation_speed = navigation_speed if navigation_speed is not None else self.navigation_speed
        self.search_speed = search_speed if search_speed is not None else self.search_speed
        self.random_walk_speed = random_walk_speed if random_walk_speed is not None else self.random_walk_speed

        self._state = NavigationState.IDLE
        self._running = False
        self._lock = threading.Lock()

        # Logger
        self.logger = get_logger(__name__)

        # IR sensor stuck detection (legacy - now handled by StuckDetector)
        self._ir_left_on_since = None
        self._ir_right_on_since = None
        self._ir_stuck_timeout = 2.0  # seconds

        # Avoidance state tracking
        self._avoid_start_time = 0.0
        self._avoid_direction = "right"  # Default turn direction

        # Intelligent search components
        self._exploration = ExplorationMemory()
        self._stuck_detector = StuckDetector(self._exploration)

        # Spiral search pattern generator
        self._spiral_generator = SpiralPatternGenerator()
        self._use_spiral_search = False  # Disabled - using boustrophedon instead

        # Boustrophedon search pattern generator (more efficient for small spaces)
        self._boustrophedon_generator = BoustrophedonPatternGenerator()
        self._use_boustrophedon_search = True  # Enable boustrophedon by default
        self._saved_pattern_state = {}  # For obstacle recovery

        # Obstacle detector for contour-based depth
        from vision.obstacle_detector import ObstacleDetector
        self._obstacle_detector = ObstacleDetector()

        # Random walk state tracking (using SearchPhase enum)
        self._walk_phase = SearchPhase.WAIT
        self._walk_phase_start = 0.0
        self._walk_phase_duration = self.WAIT_DURATION
        self._walk_turn_direction = "right"

        # Proactive avoidance state
        self._last_depth_check = 0.0
        self._avoid_triggered = False
        self._recovery_action = None
        self._recovery_start = 0.0

        # Target lock to prevent oscillation between search and navigate
        self._target_lock = False
        self._target_last_seen = 0.0
        self._target_lock_timeout = 1.0  # Stay locked for 1 second after losing target

        # Marker detection cache for intermittent detection
        self._cached_marker = None
        self._cached_marker_time = 0.0

        # Navigation metrics tracking
        self._obstacles_avoided: int = 0
        self._collision_count: int = 0
        self._target_first_detected_time: Optional[float] = None
        self._stuck_events: int = 0
        self._stuck_recoveries_successful: int = 0
        self._final_distance_cm: Optional[float] = None
        self._start_time: float = time.time()

        # Build behavior tree
        self._build_behavior_tree()

    def _build_behavior_tree(self):
        """Construct the behavior tree for navigation."""
        # Emergency stop (highest priority - but respects target lock during navigation)
        emergency_stop = Sequence("EmergencyStop", [
            Condition("IR_Close_Obstacle", self._check_ir_emergency),
            Action("Stop_Immediately", self._action_emergency_stop)
        ])

        # Search for target marker
        search = Sequence("SearchForTarget", [
            Condition("Target_Not_Visible", lambda: not self._is_target_visible()),
            Action("Rotate_To_Search", self._action_search)
        ])

        # Avoid obstacle sequence
        avoid = Sequence("AvoidObstacle", [
            Condition("Obstacle_In_Path", self._check_obstacle_in_path),
            Action("Go_Around", self._action_avoid)
        ])

        # Navigate to target
        navigate = Sequence("NavigateToTarget", [
            Condition("Target_Visible", self._is_target_visible),
            Selector("HandleNavigation", [
                # Check if reached
                Sequence("CheckReached", [
                    Condition("Target_Close", self._is_target_reached),
                    Action("Stop_Success", self._action_reached)
                ]),
                # Avoid obstacles if needed
                avoid,
                # Otherwise, steer toward target
                Action("Steer_To_Target", self._action_steer)
            ])
        ])

        # Root: Try in priority order
        self.behavior_tree = Selector("Root", [
            emergency_stop,
            navigate,
            search
        ])

    @property
    def state(self) -> NavigationState:
        """Get current navigation state."""
        with self._lock:
            return self._state

    def _set_state(self, new_state: NavigationState):
        """Set navigation state and trigger LED update."""
        with self._lock:
            if self._state != new_state:
                self._state = new_state
                self._update_leds(new_state)
                if self.on_state_change:
                    self.on_state_change(new_state)

    def _update_leds(self, state: NavigationState):
        """Update LEDs based on navigation state."""
        if state == NavigationState.SEARCHING:
            self.robot.leds_searching()
        elif state == NavigationState.NAVIGATING:
            self.robot.leds_navigating()
        elif state == NavigationState.AVOIDING:
            self.robot.leds_avoiding()
        elif state == NavigationState.REACHED:
            self.robot.leds_success()
        else:  # IDLE
            self.robot.leds_off()

    def start(self):
        """Start autonomous navigation."""
        with self._lock:
            self._running = True
        self._set_state(NavigationState.SEARCHING)

    def stop(self):
        """Stop autonomous navigation."""
        with self._lock:
            self._running = False
        self.robot.stop()
        self._set_state(NavigationState.IDLE)
        self._target_lock = False  # Reset target lock

    def is_running(self) -> bool:
        """Check if navigation is active."""
        with self._lock:
            return self._running

    def tick(self):
        """
        Execute one tick of the navigation behavior tree.

        Should be called periodically (e.g., 10-20 Hz).
        """
        if not self.is_running():
            return

        # Execute behavior tree
        self.behavior_tree.tick()

    # Condition Functions

    def _get_ir_with_stuck_detection(self) -> tuple:
        """Get IR readings, auto-reset if sensor appears stuck."""
        ir_left, ir_right = self.robot.get_ir_obstacles()
        current_time = time.time()

        # Check left sensor for stuck state
        if ir_left:
            if self._ir_left_on_since is None:
                self._ir_left_on_since = current_time
            elif current_time - self._ir_left_on_since > self._ir_stuck_timeout:
                # Sensor appears stuck - try reset
                self.logger.warning("Left IR sensor appears stuck, resetting GPIO")
                self.robot.reset_ir_sensors()
                self._ir_left_on_since = None
                self._ir_right_on_since = None
                return (False, False)  # Return clear after reset
        else:
            self._ir_left_on_since = None

        # Check right sensor for stuck state
        if ir_right:
            if self._ir_right_on_since is None:
                self._ir_right_on_since = current_time
            elif current_time - self._ir_right_on_since > self._ir_stuck_timeout:
                # Sensor appears stuck - try reset
                self.logger.warning("Right IR sensor appears stuck, resetting GPIO")
                self.robot.reset_ir_sensors()
                self._ir_left_on_since = None
                self._ir_right_on_since = None
                return (False, False)
        else:
            self._ir_right_on_since = None

        return (ir_left, ir_right)

    def _check_ir_close(self) -> bool:
        """Check if IR sensors detect very close obstacle."""
        ir_left, ir_right = self._get_ir_with_stuck_detection()
        return ir_left or ir_right

    def _check_ir_emergency(self) -> bool:
        """Check IR for emergency stop - also check CRITICAL collision predictions.

        When navigating with target lock active, IR triggers should be handled
        by _is_target_reached() instead of triggering emergency stop.
        """
        if self._target_lock and self._state == NavigationState.NAVIGATING:
            return False  # Let target_reached handle IR during navigation

        # Original IR check
        if self._check_ir_close():
            return True

        # Check collision predictions for CRITICAL threat
        threat, min_ttc, should_stop = self._check_collision_threat()
        if threat == ThreatLevel.CRITICAL and should_stop:
            ttc_str = f"{min_ttc:.2f}s" if min_ttc is not None else "N/A"
            self.logger.warning(f"CRITICAL collision threat detected! TTC={ttc_str}")
            return True

        return False

    def _is_target_visible(self) -> bool:
        """Check if target marker is visible with hysteresis to prevent oscillation."""
        marker = self._find_target_marker()
        current_time = time.time()

        if marker is not None:
            # Track first detection time for metrics
            if self._target_first_detected_time is None:
                self._target_first_detected_time = current_time
                self.logger.info(f"Target first detected at {current_time}")

            # Target found - lock on and update last seen time
            self._target_lock = True
            self._target_last_seen = current_time
            return True

        # Target not found - check if we're still within lock timeout
        if self._target_lock:
            time_since_seen = current_time - self._target_last_seen
            if time_since_seen < self._target_lock_timeout:
                # Still within timeout - pretend target is visible to prevent search
                self.logger.debug(f"Target lock active ({time_since_seen:.1f}s since seen)")
                return True
            else:
                # Timeout expired - release lock
                self.logger.info("Target lock released - switching to search")
                self._target_lock = False

        return False

    def _is_target_reached(self) -> bool:
        """Check if target is visible - that's enough to consider it reached."""
        marker = self._find_target_marker()

        # Success as soon as target is visible
        if marker is not None:
            self.logger.info(f"Target found! Distance: {marker.distance_estimate:.0f}cm")
            return True

        # If target lock is active (marker was recently visible),
        # trust IR sensors as indication we've reached the target
        if self._target_lock and self._state == NavigationState.NAVIGATING:
            ir_left, ir_right = self.robot.get_ir_obstacles()
            if ir_left or ir_right:
                self.logger.info("Target reached via IR sensors (target lock active)")
                return True

        return False

    def _check_obstacle_in_path(self) -> bool:
        """Check if obstacle is blocking the path to target."""
        # Check IR sensors first (most reliable)
        ir_left, ir_right = self._get_ir_with_stuck_detection()
        if ir_left or ir_right:
            return True

        # Check collision predictions for DANGER or CRITICAL threats
        threat, min_ttc, should_stop = self._check_collision_threat()
        if threat in (ThreatLevel.DANGER, ThreatLevel.CRITICAL):
            self.logger.debug(f"Collision threat in path: {threat.value}, TTC={min_ttc}")
            return True

        # Check vision-based obstacles (fallback)
        vision = self.shared_state.get_vision_result()
        if not vision.object_detections:
            return False

        # Check if any obstacle is close and in the path
        frame_center_x = self.frame_width // 2

        for idx, detection in enumerate(vision.object_detections):
            # Get obstacle center
            x1, y1, x2, y2 = detection.bbox
            obstacle_center_x = (x1 + x2) // 2
            obstacle_width = x2 - x1

            # Check if obstacle is in center region of frame
            center_margin = self.frame_width // 4
            in_center = abs(obstacle_center_x - frame_center_x) < center_margin

            # Get depth - be conservative, assume far unless confirmed close
            if idx in vision.depth_estimates:
                depth = vision.depth_estimates[idx].distance_m * 100  # m to cm
            else:
                # No depth estimate - assume far away (don't trigger on contours alone)
                depth = 200  # Assume 2m away

            # Close obstacle in center = blocking path
            if in_center and depth < self.OBSTACLE_CLOSE_THRESHOLD:
                return True

        return False

    def _check_collision_threat(self) -> tuple:
        """
        Check collision predictions for threats.

        Returns:
            Tuple of (threat_level, min_ttc, should_stop):
            - threat_level: ThreatLevel enum value
            - min_ttc: Minimum time-to-collision in seconds (None if no TTC)
            - should_stop: True if robot should stop immediately
        """
        # Check vision data freshness
        vision_age = self.shared_state.get_vision_age_ms()
        if vision_age > self.MAX_VISION_AGE_MS:
            return (ThreatLevel.SAFE, None, False)

        vision = self.shared_state.get_vision_result()
        predictions = vision.collision_predictions

        if not predictions:
            return (ThreatLevel.SAFE, None, False)

        # Get overall threat and minimum TTC
        threat = get_overall_threat(predictions)
        min_ttc = get_min_ttc(predictions)

        # Determine if we should stop
        should_stop = False
        if threat == ThreatLevel.CRITICAL:
            should_stop = True
        elif threat == ThreatLevel.DANGER and min_ttc is not None:
            should_stop = min_ttc < self.TTC_DANGER_THRESHOLD

        return (threat, min_ttc, should_stop)

    # Action Functions

    def _action_emergency_stop(self) -> BehaviorStatus:
        """Emergency stop action - handles both IR and collision prediction triggers.

        Stops briefly, backs up, turns away from obstacle, then resumes searching.
        """
        self.robot.stop()
        self._set_state(NavigationState.AVOIDING)

        # Log collision context if available
        threat, min_ttc, _ = self._check_collision_threat()
        if threat in (ThreatLevel.DANGER, ThreatLevel.CRITICAL):
            ttc_str = f"{min_ttc:.2f}s" if min_ttc is not None else "N/A"
            self.logger.warning(f"Emergency stop due to {threat.value} threat, TTC={ttc_str}")

        # Get IR readings to determine turn direction
        ir_left, ir_right = self.robot.get_ir_obstacles()
        turn_direction = self._choose_turn_direction(ir_left, ir_right)

        # Back up briefly
        self.robot.backward(speed=11)
        time.sleep(0.3)

        # Turn away from obstacle
        if turn_direction == "left":
            self.robot.turn_left(speed=self.search_speed)
        else:
            self.robot.turn_right(speed=self.search_speed)
        time.sleep(0.5)

        self.robot.stop()
        return BehaviorStatus.SUCCESS

    def _action_search(self) -> BehaviorStatus:
        """
        Search for target marker using configured search strategy.

        Supports three modes:
        - Boustrophedon search (default): Efficient lawn-mower pattern for small spaces
        - Spiral search: Systematic outward spiral pattern
        - Legacy random walk: Levy flight with exploration bias
        """
        # Only search if target is NOT visible - otherwise let navigation handle it
        if self._is_target_visible():
            return BehaviorStatus.FAILURE

        if self._use_boustrophedon_search:
            return self._action_boustrophedon_search()
        elif self._use_spiral_search:
            return self._action_spiral_search()
        else:
            return self._action_random_walk_search()

    def _action_spiral_search(self) -> BehaviorStatus:
        """
        Spiral pattern search for systematic area coverage.

        Moves through the space in an expanding square spiral.
        The forward-facing camera spots the marker as the robot covers the area.
        Collision detection handles obstacles encountered along the way.
        """
        self._set_state(NavigationState.SEARCHING)
        current_time = time.time()

        # Get IR sensor readings
        ir_left, ir_right = self._get_ir_with_stuck_detection()

        # === STUCK DETECTION ===
        stuck_status = self._stuck_detector.update(
            ir_left, ir_right,
            self._walk_phase.value,
            obstacle_triggered=self._avoid_triggered
        )

        if stuck_status['stuck_level'] >= 2:
            self.logger.warning(
                f"Stuck detected: {stuck_status['stuck_type']} (level {stuck_status['stuck_level']})"
            )
            self._walk_phase = SearchPhase.RECOVERY
            self._recovery_action = stuck_status['recommended_action']
            self._walk_phase_start = current_time
            self._walk_phase_duration = 1.0

        # === HANDLE RECOVERY PHASE ===
        if self._walk_phase == SearchPhase.RECOVERY:
            phase_elapsed = current_time - self._walk_phase_start
            if phase_elapsed >= self._walk_phase_duration:
                # Recovery complete - resume spiral
                self._walk_phase = SearchPhase.SPIRAL_FORWARD
                self._spiral_generator.start()
            elif self._recovery_action:
                self._execute_recovery(self._recovery_action)
                self._recovery_action = None
            return BehaviorStatus.RUNNING

        # === HANDLE AVOID PHASE ===
        if self._walk_phase == SearchPhase.AVOID:
            phase_elapsed = current_time - self._walk_phase_start
            if phase_elapsed >= self._walk_phase_duration:
                # Avoidance complete - resume spiral forward
                self._walk_phase = SearchPhase.SPIRAL_FORWARD
                self._spiral_generator.start()
                self._avoid_triggered = False
            else:
                # Continue turning away from obstacle
                if self._walk_turn_direction == "left":
                    self.robot.turn_left(speed=self.search_speed)
                else:
                    self.robot.turn_right(speed=self.search_speed)
            return BehaviorStatus.RUNNING

        # === IR OBSTACLE CHECK (reactive) ===
        if ir_left or ir_right:
            self.logger.debug(f"IR obstacle: left={ir_left}, right={ir_right}")
            self._walk_phase = SearchPhase.AVOID
            self._walk_phase_start = current_time
            self._walk_phase_duration = random.uniform(0.5, 1.0)
            self._walk_turn_direction = self._choose_turn_direction(ir_left, ir_right)
            self._avoid_triggered = True
            return BehaviorStatus.RUNNING

        # === SPIRAL PATTERN EXECUTION ===
        # Initialize to spiral forward if needed
        if self._walk_phase not in (SearchPhase.SPIRAL_FORWARD, SearchPhase.SPIRAL_TURN):
            self._walk_phase = SearchPhase.SPIRAL_FORWARD
            self._spiral_generator.start()

        # Update spiral generator and get current action
        spiral_state = self._spiral_generator.update(current_time)

        if spiral_state['action'] == 'forward':
            self._walk_phase = SearchPhase.SPIRAL_FORWARD

            # Check collision threat before moving forward
            threat, min_ttc, should_stop = self._check_collision_threat()
            if should_stop:
                self.logger.debug(f"Forward blocked by collision threat: {threat.value}")
                self._walk_phase = SearchPhase.AVOID
                self._walk_phase_start = current_time
                self._walk_phase_duration = 0.5
                self._walk_turn_direction = self._choose_turn_direction(False, False)
                return BehaviorStatus.RUNNING

            # Adjust speed based on threat
            forward_speed = self.random_walk_speed
            if threat == ThreatLevel.CAUTION:
                forward_speed = int(self.random_walk_speed * self.CAUTION_SPEED_FACTOR)

            self.robot.forward(speed=forward_speed)

            # Update exploration memory on step completion
            if spiral_state['phase_complete']:
                self._exploration.update_forward(
                    SpiralPatternGenerator.STEP_DURATION,
                    self.random_walk_speed
                )
                self._exploration.decay()

        elif spiral_state['action'] == 'turn_right':
            self._walk_phase = SearchPhase.SPIRAL_TURN
            self.robot.turn_right(speed=self.search_speed)

            # Update exploration heading on turn completion
            if spiral_state['phase_complete']:
                self._exploration.update_turn(
                    SpiralPatternGenerator.TURN_DURATION,
                    "right",
                    self.search_speed
                )

        else:  # stop - pause for camera detection
            self.robot.stop()

        return BehaviorStatus.RUNNING

    def _action_boustrophedon_search(self) -> BehaviorStatus:
        """
        Boustrophedon (lawn-mower) pattern search for efficient area coverage.

        Moves in systematic rows across the space, turning at boundaries.
        More efficient than spiral for small confined spaces (3m x 3m).
        """
        self._set_state(NavigationState.SEARCHING)
        current_time = time.time()

        # Get IR sensor readings
        ir_left, ir_right = self._get_ir_with_stuck_detection()

        # === STUCK DETECTION ===
        stuck_status = self._stuck_detector.update(
            ir_left, ir_right,
            self._walk_phase.value,
            obstacle_triggered=self._avoid_triggered
        )

        if stuck_status['stuck_level'] >= 2:
            self.logger.warning(
                f"Stuck detected: {stuck_status['stuck_type']} (level {stuck_status['stuck_level']})"
            )
            self._walk_phase = SearchPhase.RECOVERY
            self._recovery_action = stuck_status['recommended_action']
            self._walk_phase_start = current_time
            self._walk_phase_duration = 1.0

        # === HANDLE RECOVERY PHASE ===
        if self._walk_phase == SearchPhase.RECOVERY:
            phase_elapsed = current_time - self._walk_phase_start
            if phase_elapsed >= self._walk_phase_duration:
                # Recovery complete - resume boustrophedon
                self._walk_phase = SearchPhase.FORWARD
                self._boustrophedon_generator.start()
            elif self._recovery_action:
                self._execute_recovery(self._recovery_action)
                self._recovery_action = None
            return BehaviorStatus.RUNNING

        # === HANDLE AVOID PHASE ===
        if self._walk_phase == SearchPhase.AVOID:
            phase_elapsed = current_time - self._walk_phase_start
            if phase_elapsed >= self._walk_phase_duration:
                # Avoidance complete - resume boustrophedon from saved state
                self._walk_phase = SearchPhase.FORWARD
                if self._saved_pattern_state:
                    self._boustrophedon_generator.resume_from_obstacle(self._saved_pattern_state)
                else:
                    self._boustrophedon_generator.start()
                self._avoid_triggered = False
            else:
                # Continue turning away from obstacle
                if self._walk_turn_direction == "left":
                    self.robot.turn_left(speed=self.search_speed)
                else:
                    self.robot.turn_right(speed=self.search_speed)
            return BehaviorStatus.RUNNING

        # === IR OBSTACLE CHECK (boundary detection) ===
        boundary_detected = ir_left or ir_right
        if boundary_detected:
            # Check if we should stop or just treat as boundary
            threat, min_ttc, should_stop = self._check_collision_threat()
            if should_stop:
                # Save state and enter avoidance
                self._saved_pattern_state = self._boustrophedon_generator.handle_obstacle()
                self._walk_phase = SearchPhase.AVOID
                self._walk_phase_start = current_time
                self._walk_phase_duration = random.uniform(0.3, 0.6)
                self._walk_turn_direction = self._choose_turn_direction(ir_left, ir_right)
                self._avoid_triggered = True
                return BehaviorStatus.RUNNING

        # === BOUSTROPHEDON PATTERN EXECUTION ===
        # Initialize if needed
        if self._walk_phase not in (SearchPhase.FORWARD, SearchPhase.TURN):
            self._walk_phase = SearchPhase.FORWARD
            self._boustrophedon_generator.start()

        # Update pattern generator and get current action
        pattern_state = self._boustrophedon_generator.update(current_time, boundary_detected)
        action = pattern_state['action']
        speed = pattern_state['speed']

        if action == 'forward':
            self._walk_phase = SearchPhase.FORWARD

            # Check collision threat before moving forward
            threat, min_ttc, should_stop = self._check_collision_threat()
            if should_stop:
                # Treat as boundary hit
                pattern_state = self._boustrophedon_generator.update(current_time, True)
                action = pattern_state['action']
                speed = pattern_state['speed']
            else:
                # Adjust speed based on threat
                if threat == ThreatLevel.CAUTION:
                    speed = int(speed * self.CAUTION_SPEED_FACTOR)
                self.robot.forward(speed=speed)

        elif action.startswith('turn_'):
            self._walk_phase = SearchPhase.TURN
            if action == 'turn_right':
                self.robot.turn_right(speed=speed)
            else:
                self.robot.turn_left(speed=speed)

            # Update exploration heading on turn completion
            if pattern_state['phase_complete']:
                direction = 'right' if action == 'turn_right' else 'left'
                self._exploration.update_turn(
                    BoustrophedonPatternGenerator.TURN_DURATION,
                    direction,
                    speed
                )

        else:  # stop - pause for camera detection
            self.robot.stop()

        # Update exploration memory on row completion
        if pattern_state['row_complete']:
            self._exploration.decay()

        return BehaviorStatus.RUNNING

    def _action_random_walk_search(self) -> BehaviorStatus:
        """
        Legacy random walk search using Levy flights.

        Uses:
        - Levy flight step durations (optimal for search)
        - Exploration bias toward unexplored areas
        - Proactive obstacle avoidance (contour depth + IR)
        - Multi-level stuck detection and recovery
        - Smooth arc turns
        """
        self._set_state(NavigationState.SEARCHING)
        current_time = time.time()

        # Initialize phase start time on first call
        if self._walk_phase_start == 0.0:
            self._walk_phase_start = current_time

        # Get IR sensor readings
        ir_left, ir_right = self._get_ir_with_stuck_detection()

        # === STUCK DETECTION (only during actual searching) ===
        stuck_status = self._stuck_detector.update(
            ir_left, ir_right,
            self._walk_phase.value,
            obstacle_triggered=self._avoid_triggered
        )

        if stuck_status['stuck_level'] >= 2:
            self.logger.warning(
                f"Stuck detected: {stuck_status['stuck_type']} (level {stuck_status['stuck_level']})"
            )
            self._walk_phase = SearchPhase.RECOVERY
            self._recovery_action = stuck_status['recommended_action']
            self._walk_phase_start = current_time

        # === PROACTIVE OBSTACLE CHECK (during forward phase) ===
        if self._walk_phase == SearchPhase.FORWARD:
            # Check depth periodically
            if current_time - self._last_depth_check >= self.DEPTH_CHECK_INTERVAL:
                self._last_depth_check = current_time
                obstacle_detected, obstacle_side, dist = self._check_forward_obstacle_contour()

                if obstacle_detected:
                    self.logger.debug(f"Proactive avoid: obstacle at {dist:.2f}m on {obstacle_side}")
                    self._walk_phase = SearchPhase.AVOID
                    self._walk_phase_start = current_time
                    # Duration proportional to proximity
                    self._walk_phase_duration = 0.4 + (self.PROACTIVE_AVOID_DISTANCE - dist) * 0.5
                    self._walk_turn_direction = "right" if obstacle_side == "left" else "left"
                    self._avoid_triggered = True

        # === PHASE STATE MACHINE ===
        phase_elapsed = current_time - self._walk_phase_start

        # Handle phase completion
        if phase_elapsed >= self._walk_phase_duration:
            if self._walk_phase == SearchPhase.WAIT:
                # Wait complete - start forward with Levy flight duration
                self._walk_phase = SearchPhase.FORWARD
                self._walk_phase_start = current_time
                self._walk_phase_duration = self._get_levy_duration(
                    self.RANDOM_WALK_MIN_FORWARD, self.RANDOM_WALK_MAX_FORWARD
                )
                self._avoid_triggered = False

            elif self._walk_phase == SearchPhase.FORWARD:
                # Update exploration memory
                self._exploration.update_forward(phase_elapsed, self.random_walk_speed)
                self._exploration.decay()

                # Switch to turn phase with exploration bias
                self._walk_phase = SearchPhase.TURN
                self._walk_phase_start = current_time
                self._walk_phase_duration = random.uniform(
                    self.RANDOM_WALK_MIN_TURN, self.RANDOM_WALK_MAX_TURN
                )
                self._walk_turn_direction = self._choose_turn_direction(False, False)

            elif self._walk_phase == SearchPhase.TURN:
                # Update exploration heading
                self._exploration.update_turn(
                    phase_elapsed, self._walk_turn_direction, self.search_speed
                )

                # Wait for camera to detect markers
                self._walk_phase = SearchPhase.WAIT
                self._walk_phase_start = current_time
                self._walk_phase_duration = self.WAIT_DURATION

            elif self._walk_phase == SearchPhase.AVOID:
                # Avoidance complete - short forward then check again
                self._walk_phase = SearchPhase.FORWARD
                self._walk_phase_start = current_time
                self._walk_phase_duration = random.uniform(0.3, 0.8)

            elif self._walk_phase == SearchPhase.RECOVERY:
                # Recovery complete - back to wait
                self._walk_phase = SearchPhase.WAIT
                self._walk_phase_start = current_time
                self._walk_phase_duration = self.WAIT_DURATION

        # === REACTIVE IR OBSTACLE CHECK ===
        if self._walk_phase in (SearchPhase.FORWARD, SearchPhase.TURN):
            if ir_left or ir_right:
                # Obstacle detected - switch to turn phase
                self._walk_phase = SearchPhase.TURN
                self._walk_phase_start = current_time
                self._walk_phase_duration = random.uniform(0.5, 1.0)
                self._walk_turn_direction = self._choose_turn_direction(ir_left, ir_right)
                self._avoid_triggered = True

        # === EXECUTE CURRENT PHASE ===
        if self._walk_phase == SearchPhase.WAIT:
            self.robot.stop()

        elif self._walk_phase == SearchPhase.FORWARD:
            # Check collision threat before moving forward
            threat, min_ttc, should_stop = self._check_collision_threat()
            if should_stop:
                # Collision threat - switch to avoid phase
                self._walk_phase = SearchPhase.AVOID
                self._walk_phase_start = current_time
                self._walk_phase_duration = 0.5
                self._walk_turn_direction = self._choose_turn_direction(False, False)
            else:
                # Adjust speed based on threat
                forward_speed = self.random_walk_speed
                if threat == ThreatLevel.CAUTION:
                    forward_speed = int(self.random_walk_speed * self.CAUTION_SPEED_FACTOR)
                self.robot.forward(speed=forward_speed)

        elif self._walk_phase == SearchPhase.TURN:
            # Turn in place
            if self._walk_turn_direction == "left":
                self.robot.turn_left(speed=self.search_speed)
            else:
                self.robot.turn_right(speed=self.search_speed)

        elif self._walk_phase == SearchPhase.AVOID:
            # Turn away from obstacle
            if self._walk_turn_direction == "left":
                self.robot.turn_left(speed=self.search_speed)
            else:
                self.robot.turn_right(speed=self.search_speed)

        elif self._walk_phase == SearchPhase.RECOVERY:
            # Execute recovery maneuver (blocking)
            if self._recovery_action:
                self._execute_recovery(self._recovery_action)
                self._recovery_action = None

        return BehaviorStatus.RUNNING

    def _action_avoid(self) -> BehaviorStatus:
        """Navigate around obstacle."""
        self._set_state(NavigationState.AVOIDING)

        # Track obstacle avoidance for metrics
        self._obstacles_avoided += 1

        ir_left, ir_right = self._get_ir_with_stuck_detection()

        if ir_left and ir_right:
            # Obstacle directly ahead - back up and turn
            self.robot.backward(speed=11)
            time.sleep(0.3)
            self.robot.turn_right(speed=11)
            time.sleep(0.3)
        elif ir_left:
            # Obstacle on left - turn right
            self.robot.set_speed(self.navigation_speed, self.navigation_speed // 2)
        elif ir_right:
            # Obstacle on right - turn left
            self.robot.set_speed(self.navigation_speed // 2, self.navigation_speed)
        else:
            # Vision-based obstacle - determine which side
            obstacle_side = self._get_obstacle_side()
            if obstacle_side == "left":
                self.robot.set_speed(self.navigation_speed, self.navigation_speed // 2)
            elif obstacle_side == "right":
                self.robot.set_speed(self.navigation_speed // 2, self.navigation_speed)
            else:
                # Path seems clear now
                return BehaviorStatus.SUCCESS

        return BehaviorStatus.RUNNING

    def _action_steer(self) -> BehaviorStatus:
        """Steer toward target marker using proportional control."""
        self._set_state(NavigationState.NAVIGATING)

        # Reset stuck detector since we're actively navigating (not stuck)
        self._stuck_detector.report_successful_motion()

        marker = self._find_target_marker()
        if marker is None:
            # Marker momentarily lost but we're still locked - go straight
            if self._target_lock:
                self.logger.debug("Target locked but not visible - continuing straight")
                self.robot.forward(speed=self.navigation_speed)
                return BehaviorStatus.SUCCESS
            self.logger.debug("Steer: No target marker found")
            return BehaviorStatus.FAILURE

        # Check if using cached (stale) marker - coast forward at reduced speed
        current_time = time.time()
        using_cache = (self._cached_marker is not None and
                       marker == self._cached_marker and
                       current_time - self._cached_marker_time > 0.1)

        if using_cache:
            # Stop and wait for re-detection (1 second grace period)
            self.robot.stop()
            self.logger.debug("Marker lost - stopping for re-detection")
            return BehaviorStatus.SUCCESS

        # Calculate steering for fresh detection
        frame_center_x = self.frame_width // 2
        marker_x = marker.center[0]

        # Error from center (-frame_width/2 to +frame_width/2)
        error = marker_x - frame_center_x

        # Proportional steering
        turn_factor = (error / frame_center_x) * self.STEERING_GAIN

        # Adaptive speed based on collision threat
        threat, min_ttc, should_stop = self._check_collision_threat()
        effective_speed = self.navigation_speed
        if threat == ThreatLevel.CAUTION:
            effective_speed = int(self.navigation_speed * self.CAUTION_SPEED_FACTOR)
            self.logger.debug(f"CAUTION: Reducing speed to {effective_speed}")
        elif threat == ThreatLevel.DANGER:
            # DANGER should have been caught by _check_obstacle_in_path
            # but handle it here as fallback - use very slow speed
            effective_speed = int(self.navigation_speed * 0.3)
            self.logger.debug(f"DANGER: Reducing speed to {effective_speed}")

        left_speed = effective_speed - turn_factor
        right_speed = effective_speed + turn_factor

        # Clamp speeds
        left_speed = max(-100, min(100, int(left_speed)))
        right_speed = max(-100, min(100, int(right_speed)))

        self.logger.info(f"Navigating to marker {marker.marker_id}: dist={marker.distance_estimate:.0f}cm, "
                        f"threat={threat.value}, error={error:.0f}px, speeds=({left_speed}, {right_speed})")

        self.robot.set_speed(left_speed, right_speed)
        return BehaviorStatus.SUCCESS

    def _action_reached(self) -> BehaviorStatus:
        """Target reached - stop ALL movement and flash LEDs to signal success."""
        # Stop all movement immediately
        self.robot.stop()
        self.robot.set_speed(0, 0)
        self._set_state(NavigationState.REACHED)

        # Record final distance for metrics
        marker = self._find_target_marker()
        if marker is not None:
            self._final_distance_cm = marker.distance_estimate

        self.logger.info("TARGET REACHED within 50cm! Stopping all movement.")

        # Flash LEDs on and off to signal success
        self.robot.leds_flash_success(flashes=10, delay=0.25)

        # Ensure robot is stopped after flashing
        self.robot.stop()
        self.robot.set_speed(0, 0)

        # Stay in reached state - user must restart
        with self._lock:
            self._running = False
        self._target_lock = False  # Reset target lock
        self._cached_marker = None  # Clear marker cache
        return BehaviorStatus.SUCCESS

    # Helper Functions

    def _find_target_marker(self):
        """Find target marker with caching for intermittent detection."""
        vision = self.shared_state.get_vision_result()
        current_time = time.time()

        if vision.aruco_markers:
            detected_ids = [m.marker_id for m in vision.aruco_markers]
            self.logger.debug(f"Detected markers: {detected_ids}, looking for: {self.target_marker_id}")

        # Check current detections first
        for marker in vision.aruco_markers:
            if marker.marker_id == self.target_marker_id:
                # Update cache on successful detection
                self._cached_marker = marker
                self._cached_marker_time = current_time
                return marker

        # Use cached marker if recent (1 second grace period)
        if self._cached_marker is not None:
            age = current_time - self._cached_marker_time
            if age < 1.0:
                self.logger.debug(f"Using cached marker (age={age*1000:.0f}ms)")
                return self._cached_marker
            else:
                # Cache expired
                self._cached_marker = None

        return None

    def _get_obstacle_side(self) -> str:
        """Determine which side the obstacle is on based on vision."""
        vision = self.shared_state.get_vision_result()
        frame_center_x = self.frame_width // 2

        if not vision.object_detections:
            return "none"

        # Find closest obstacle
        closest = None
        closest_depth = float('inf')

        for idx, detection in enumerate(vision.object_detections):
            if idx in vision.depth_estimates:
                depth = vision.depth_estimates[idx].distance_m
                if depth < closest_depth:
                    closest_depth = depth
                    closest = detection

        if closest is None:
            return "none"

        # Determine side
        x1, y1, x2, y2 = closest.bbox
        obstacle_center_x = (x1 + x2) // 2

        if obstacle_center_x < frame_center_x:
            return "left"
        else:
            return "right"

    def _check_forward_obstacle_contour(self) -> tuple:
        """
        Check for obstacles using contour-based depth estimation.

        Returns:
            (obstacle_detected, obstacle_side, distance_m)
        """
        try:
            vision = self.shared_state.get_vision_result()
            if vision.frame is None:
                return (False, "center", float('inf'))

            frame = vision.frame
            detections, _ = self._obstacle_detector.detect(frame, return_metrics=False)

            if not detections:
                return (False, "center", float('inf'))

            # Find closest obstacle in center region of frame
            frame_w = frame.shape[1]
            frame_h = frame.shape[0]
            center_left = frame_w // 3
            center_right = 2 * frame_w // 3

            closest_dist = float('inf')
            closest_side = "center"

            for det in detections:
                x1, y1, x2, y2 = det.bbox
                center_x = (x1 + x2) / 2

                # Only consider obstacles that overlap with center path
                if x1 < center_right and x2 > center_left:
                    dist = self._obstacle_detector.estimate_distance(det.bbox, frame_h)
                    if dist < closest_dist:
                        closest_dist = dist
                        closest_side = "left" if center_x < frame_w / 2 else "right"

            obstacle_detected = closest_dist < self.PROACTIVE_AVOID_DISTANCE
            return (obstacle_detected, closest_side, closest_dist)

        except Exception as e:
            self.logger.debug(f"Contour obstacle check error: {e}")
            return (False, "center", float('inf'))

    def _get_levy_duration(self, base_min: float, base_max: float) -> float:
        """
        Get Levy flight duration for more efficient random search.

        Levy flights are optimal for searching unknown environments:
        - 70% short steps (local exploration)
        - 25% medium steps (area coverage)
        - 5% long steps (break out of local area)
        """
        r = random.random()
        if r < self.LEVY_SHORT_PROB:
            # Short step (70%)
            return random.uniform(base_min, base_min + (base_max - base_min) * 0.3)
        elif r < self.LEVY_SHORT_PROB + self.LEVY_MEDIUM_PROB:
            # Medium step (25%)
            return random.uniform(base_min + (base_max - base_min) * 0.3, base_max)
        else:
            # Long exploration burst (5%)
            return random.uniform(base_max, base_max * self.LEVY_LONG_MULTIPLIER)

    def _get_arc_turn_speeds(self, direction: str, intensity: float = 0.8) -> tuple:
        """
        Get differential wheel speeds for smooth arc turns.

        Args:
            direction: "left" or "right"
            intensity: 0.0 = gentle curve, 1.0 = sharp turn

        Returns:
            (left_speed, right_speed)
        """
        base = self.search_speed
        slow_factor = 1 - intensity

        if direction == "left":
            return (int(base * slow_factor), int(base))
        else:
            return (int(base), int(base * slow_factor))

    def _choose_turn_direction(self, ir_left: bool, ir_right: bool) -> str:
        """
        Choose turn direction based on IR sensors and exploration bias.
        """
        # If IR sensor triggered, turn away from obstacle
        if ir_left and not ir_right:
            return "right"
        elif ir_right and not ir_left:
            return "left"
        elif ir_left and ir_right:
            # Both triggered - use exploration bias or random
            bias_dir, bias_strength = self._exploration.get_unexplored_bias()
            if bias_strength > self.EXPLORATION_BIAS_THRESHOLD:
                return bias_dir if bias_dir != "none" else random.choice(["left", "right"])
            return random.choice(["left", "right"])

        # No obstacle - use exploration bias
        bias_dir, bias_strength = self._exploration.get_unexplored_bias()
        if bias_strength > self.EXPLORATION_BIAS_THRESHOLD and bias_dir != "none":
            return bias_dir

        # Fall back to random
        return random.choice(["left", "right"])

    def _execute_recovery(self, action: str):
        """
        Execute stuck recovery maneuver (non-blocking version).

        Uses short movements without blocking sleeps to avoid deadline misses.

        Args:
            action: "reset_ir", "backup_spin", "escape_corner", or "break_pattern"
        """
        # Track stuck event for metrics
        self._stuck_events += 1

        self.logger.info(f"Executing recovery action: {action}")

        if action == "reset_ir":
            self.robot.reset_ir_sensors()

        elif action == "backup_spin":
            # Quick backup - will continue in next tick
            self.robot.backward(speed=20)
            # Set phase to continue turning after this
            self._walk_phase = SearchPhase.TURN
            self._walk_phase_duration = 0.8  # Longer turn to spin around
            self._walk_turn_direction = random.choice(["left", "right"])

        elif action == "escape_corner":
            # Backup briefly then turn
            self.robot.backward(speed=20)
            self._walk_phase = SearchPhase.TURN
            self._walk_phase_duration = 0.6
            bias_dir, _ = self._exploration.get_unexplored_bias()
            self._walk_turn_direction = bias_dir if bias_dir != "none" else "right"

        elif action == "break_pattern":
            # Just set a longer turn duration
            self._walk_phase = SearchPhase.TURN
            self._walk_phase_duration = 1.0
            self._walk_turn_direction = random.choice(["left", "right"])
            # Reset exploration memory
            self._exploration.reset()

        self._walk_phase_start = time.time()
        self._stuck_detector.report_successful_motion()

        # Track successful recovery for metrics
        self._stuck_recoveries_successful += 1

    def set_target_marker(self, marker_id: int):
        """Change target marker ID."""
        self.target_marker_id = marker_id

    def get_status(self) -> dict:
        """Get current navigation status including exploration metrics."""
        marker = self._find_target_marker()
        ir_left, ir_right = self.robot.get_ir_obstacles()

        # Determine search mode
        if self._use_boustrophedon_search:
            search_mode = 'boustrophedon'
        elif self._use_spiral_search:
            search_mode = 'spiral'
        else:
            search_mode = 'random_walk'

        status = {
            'state': self.state.value,
            'running': self.is_running(),
            'target_marker_id': self.target_marker_id,
            'target_visible': marker is not None,
            'target_distance': marker.distance_estimate if marker else None,
            'ir_left': ir_left,
            'ir_right': ir_right,
            # Exploration metrics
            'search_phase': self._walk_phase.value,
            'exploration_coverage': self._exploration.get_coverage(),
            'stuck_level': self._stuck_detector.stuck_level,
            'stuck_type': self._stuck_detector.stuck_type,
            'estimated_heading_deg': np.degrees(self._exploration.heading),
            # Search mode
            'search_mode': search_mode,
        }

        # Add pattern progress based on search mode
        if self._use_boustrophedon_search:
            status['boustrophedon_progress'] = self._boustrophedon_generator.get_progress()
        elif self._use_spiral_search:
            status['spiral_progress'] = self._spiral_generator.get_progress()

        # Add collision prediction info
        threat, min_ttc, _ = self._check_collision_threat()
        status['collision_threat'] = threat.value
        status['collision_ttc'] = min_ttc

        return status

    def reset_search(self):
        """Reset search state for a new search session."""
        self._exploration.reset()
        self._stuck_detector.reset()
        self._spiral_generator.reset()
        self._boustrophedon_generator.reset()
        self._saved_pattern_state = {}
        # Start with appropriate phase based on search mode
        if self._use_boustrophedon_search:
            self._walk_phase = SearchPhase.FORWARD
        elif self._use_spiral_search:
            self._walk_phase = SearchPhase.SPIRAL_FORWARD
        else:
            self._walk_phase = SearchPhase.WAIT
        self._walk_phase_start = 0.0
        self._walk_phase_duration = self.WAIT_DURATION
        self._avoid_triggered = False
        self._recovery_action = None

    def get_navigation_metrics(self) -> dict:
        """
        Get navigation metrics for performance evaluation.

        Returns:
            Dictionary containing:
            - obstacles_avoided: Count of successful obstacle avoidances
            - collisions: Count of collision events
            - target_first_detected_time: Timestamp when target was first seen
            - stuck_events: Count of stuck detections
            - stuck_recoveries_successful: Count of successful stuck recoveries
            - final_distance_cm: Final distance from marker when reached
            - start_time: When navigation started
        """
        return {
            'obstacles_avoided': self._obstacles_avoided,
            'collisions': self._collision_count,
            'target_first_detected_time': self._target_first_detected_time,
            'stuck_events': self._stuck_events,
            'stuck_recoveries_successful': self._stuck_recoveries_successful,
            'final_distance_cm': self._final_distance_cm,
            'start_time': self._start_time
        }
