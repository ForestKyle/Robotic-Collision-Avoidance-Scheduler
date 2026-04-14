"""
Behavior implementations for the robot behavior tree.

Each behavior is designed to work with binary ST188 IR sensors.
"""

import time
import random
from navigation.behavior_tree import BehaviorNode, BehaviorStatus, Sequence, Condition, Action


class ManualControlBehavior(BehaviorNode):
    """
    Manual control behavior - highest priority.

    Returns SUCCESS if user is manually controlling (any keys pressed).
    Returns FAILURE if no manual input.
    """

    def __init__(self, get_pressed_keys_fn):
        """
        Args:
            get_pressed_keys_fn: Function that returns set of pressed keys
        """
        super().__init__("ManualControl")
        self.get_pressed_keys = get_pressed_keys_fn

    def tick(self) -> BehaviorStatus:
        """Check if manual control is active."""
        pressed_keys = self.get_pressed_keys()
        if pressed_keys:
            # User is controlling manually
            self.status = BehaviorStatus.SUCCESS
        else:
            # No manual input
            self.status = BehaviorStatus.FAILURE
        return self.status


class ObstacleAvoidanceBehavior(BehaviorNode):
    """
    Obstacle avoidance behavior.

    If ANY IR sensor detects obstacle:
    1. Back up briefly
    2. Turn away from obstacle
    3. Return SUCCESS

    Otherwise returns FAILURE.
    """

    def __init__(self, get_ir_fn, set_motors_fn):
        """
        Args:
            get_ir_fn: Function that returns (left_ir, right_ir) tuple of bools
            set_motors_fn: Function to set motor speeds (left, right)
        """
        super().__init__("ObstacleAvoidance")
        self.get_ir = get_ir_fn
        self.set_motors = set_motors_fn
        self.state = "check"  # States: check, backing, turning
        self.state_start_time = 0
        self.turn_direction = 1  # 1 for right, -1 for left

    def tick(self) -> BehaviorStatus:
        """Execute obstacle avoidance."""
        left_ir, right_ir = self.get_ir()

        if self.state == "check":
            # Check if ANY sensor detects obstacle
            if left_ir or right_ir:
                # Obstacle detected!
                self.state = "backing"
                self.state_start_time = time.time()
                self.set_motors(-37, -37)  # Back up (75%)

                # Decide turn direction based on which sensor triggered
                if left_ir and right_ir:
                    # Both sensors - random turn
                    self.turn_direction = random.choice([-1, 1])
                elif left_ir:
                    # Left sensor - turn right
                    self.turn_direction = 1
                else:
                    # Right sensor - turn left
                    self.turn_direction = -1

                self.status = BehaviorStatus.RUNNING
            else:
                # No obstacle
                self.status = BehaviorStatus.FAILURE

        elif self.state == "backing":
            # Back up for 0.5 seconds
            if time.time() - self.state_start_time > 0.5:
                # Done backing up, start turning
                self.state = "turning"
                self.state_start_time = time.time()
                # Turn in place (75%)
                self.set_motors(self.turn_direction * 52, -self.turn_direction * 52)
            self.status = BehaviorStatus.RUNNING

        elif self.state == "turning":
            # Turn for 0.4 seconds
            if time.time() - self.state_start_time > 0.4:
                # Done turning
                self.state = "check"
                self.status = BehaviorStatus.SUCCESS
            else:
                self.status = BehaviorStatus.RUNNING

        return self.status

    def reset(self):
        """Reset to initial state."""
        super().reset()
        self.state = "check"


class WallFollowingBehavior(BehaviorNode):
    """
    Wall following behavior - disabled for now.

    This behavior is skipped in favor of simpler obstacle avoidance.
    Always returns FAILURE so selector moves to next behavior.
    """

    def __init__(self, get_ir_fn, set_motors_fn, base_speed: int = 50):
        """
        Args:
            get_ir_fn: Function that returns (left_ir, right_ir) tuple
            set_motors_fn: Function to set motor speeds
            base_speed: Base forward speed
        """
        super().__init__("WallFollowing")
        self.get_ir = get_ir_fn
        self.set_motors = set_motors_fn
        self.base_speed = base_speed

    def tick(self) -> BehaviorStatus:
        """Wall following disabled - always returns FAILURE."""
        # Skip wall following for now - just use obstacle avoidance + exploration
        self.status = BehaviorStatus.FAILURE
        return self.status


class RandomExplorationBehavior(BehaviorNode):
    """
    Random exploration behavior (default/fallback).

    Simply moves forward. Obstacle avoidance will handle turning.
    Always returns SUCCESS (default behavior).
    """

    def __init__(self, get_ir_fn, set_motors_fn, forward_speed: int = 50):
        """
        Args:
            get_ir_fn: Function that returns (left_ir, right_ir) tuple
            set_motors_fn: Function to set motor speeds
            forward_speed: Forward movement speed
        """
        super().__init__("RandomExploration")
        self.get_ir = get_ir_fn
        self.set_motors = set_motors_fn
        self.forward_speed = forward_speed

    def tick(self) -> BehaviorStatus:
        """Execute random exploration - just move forward."""
        # Simple: just move forward
        # Obstacle avoidance behavior will handle stopping/turning when needed
        self.set_motors(self.forward_speed, self.forward_speed)

        # Always returns SUCCESS (default behavior)
        self.status = BehaviorStatus.SUCCESS
        return self.status
