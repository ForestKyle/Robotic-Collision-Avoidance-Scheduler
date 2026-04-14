"""
Behavior Tree implementation for robot control.

A behavior tree is a hierarchical structure that controls decision-making.
Nodes return SUCCESS, FAILURE, or RUNNING states.
"""

import logging
from enum import Enum
from typing import List, Optional

# Set up logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


class BehaviorStatus(Enum):
    """Behavior execution status."""
    SUCCESS = 1
    FAILURE = 2
    RUNNING = 3


class BehaviorNode:
    """Base class for all behavior tree nodes."""

    def __init__(self, name: str = "BehaviorNode"):
        self.name = name
        self.status = BehaviorStatus.FAILURE

    def tick(self) -> BehaviorStatus:
        """
        Execute this node's behavior.

        Returns:
            BehaviorStatus indicating result
        """
        raise NotImplementedError("Subclasses must implement tick()")

    def reset(self):
        """Reset the node to initial state."""
        self.status = BehaviorStatus.FAILURE


class Selector(BehaviorNode):
    """
    Selector (OR) node - tries children in order until one succeeds.

    Returns SUCCESS if any child succeeds.
    Returns FAILURE if all children fail.
    Returns RUNNING if a child is running.
    """

    def __init__(self, name: str = "Selector", children: Optional[List[BehaviorNode]] = None):
        super().__init__(name)
        self.children = children or []

    def add_child(self, child: BehaviorNode):
        """Add a child node."""
        self.children.append(child)

    def tick(self) -> BehaviorStatus:
        """Try each child until one succeeds."""
        logger.debug(f"[{self.name}] Executing Selector with {len(self.children)} children")

        for i, child in enumerate(self.children):
            logger.debug(f"[{self.name}] Ticking child {i}: {child.name}")
            status = child.tick()
            logger.debug(f"[{self.name}] Child {i} ({child.name}) returned {status.name}")

            if status == BehaviorStatus.SUCCESS:
                logger.info(f"[{self.name}] Selector returning SUCCESS (child {i}: {child.name})")
                self.status = BehaviorStatus.SUCCESS
                return self.status
            elif status == BehaviorStatus.RUNNING:
                logger.debug(f"[{self.name}] Selector returning RUNNING (child {i}: {child.name})")
                self.status = BehaviorStatus.RUNNING
                return self.status
            # Continue to next child if FAILURE

        # All children failed
        logger.debug(f"[{self.name}] Selector returning FAILURE (all children failed)")
        self.status = BehaviorStatus.FAILURE
        return self.status

    def reset(self):
        """Reset this node and all children."""
        super().reset()
        for child in self.children:
            child.reset()


class Sequence(BehaviorNode):
    """
    Sequence (AND) node - runs children in order until one fails.

    Returns SUCCESS if all children succeed.
    Returns FAILURE if any child fails.
    Returns RUNNING if a child is running.
    """

    def __init__(self, name: str = "Sequence", children: Optional[List[BehaviorNode]] = None):
        super().__init__(name)
        self.children = children or []
        self.current_child_index = 0

    def add_child(self, child: BehaviorNode):
        """Add a child node."""
        self.children.append(child)

    def tick(self) -> BehaviorStatus:
        """Run children in sequence until one fails."""
        logger.debug(f"[{self.name}] Executing Sequence, current_child={self.current_child_index}/{len(self.children)}")

        while self.current_child_index < len(self.children):
            child = self.children[self.current_child_index]
            logger.debug(f"[{self.name}] Ticking child {self.current_child_index}: {child.name}")
            status = child.tick()
            logger.debug(f"[{self.name}] Child {self.current_child_index} ({child.name}) returned {status.name}")

            if status == BehaviorStatus.FAILURE:
                logger.info(f"[{self.name}] Sequence returning FAILURE (child {self.current_child_index}: {child.name})")
                self.current_child_index = 0  # Reset for next time
                self.status = BehaviorStatus.FAILURE
                return self.status
            elif status == BehaviorStatus.RUNNING:
                logger.debug(f"[{self.name}] Sequence returning RUNNING (child {self.current_child_index}: {child.name})")
                self.status = BehaviorStatus.RUNNING
                return self.status

            # SUCCESS - move to next child
            logger.debug(f"[{self.name}] Child succeeded, moving to next child")
            self.current_child_index += 1

        # All children succeeded
        logger.info(f"[{self.name}] Sequence returning SUCCESS (all children succeeded)")
        self.current_child_index = 0  # Reset for next time
        self.status = BehaviorStatus.SUCCESS
        return self.status

    def reset(self):
        """Reset this node and all children."""
        super().reset()
        self.current_child_index = 0
        for child in self.children:
            child.reset()


class Condition(BehaviorNode):
    """
    Condition node - evaluates a condition function.

    Returns SUCCESS if condition is True.
    Returns FAILURE if condition is False.
    """

    def __init__(self, name: str, condition_fn):
        """
        Args:
            name: Name of this condition
            condition_fn: Callable that returns bool
        """
        super().__init__(name)
        self.condition_fn = condition_fn

    def tick(self) -> BehaviorStatus:
        """Evaluate the condition."""
        result = self.condition_fn()
        self.status = BehaviorStatus.SUCCESS if result else BehaviorStatus.FAILURE
        logger.debug(f"[{self.name}] Condition evaluated: {result} -> {self.status.name}")
        return self.status


class Action(BehaviorNode):
    """
    Action node - performs an action.

    Returns status from action function.
    """

    def __init__(self, name: str, action_fn):
        """
        Args:
            name: Name of this action
            action_fn: Callable that returns BehaviorStatus
        """
        super().__init__(name)
        self.action_fn = action_fn

    def tick(self) -> BehaviorStatus:
        """Execute the action."""
        logger.debug(f"[{self.name}] Executing action")
        self.status = self.action_fn()
        logger.debug(f"[{self.name}] Action returned {self.status.name}")
        return self.status


class Inverter(BehaviorNode):
    """
    Inverter (NOT) node - inverts child's result.

    Returns SUCCESS if child fails.
    Returns FAILURE if child succeeds.
    Returns RUNNING if child is running.
    """

    def __init__(self, name: str, child: BehaviorNode):
        super().__init__(name)
        self.child = child

    def tick(self) -> BehaviorStatus:
        """Invert the child's status."""
        logger.debug(f"[{self.name}] Inverting child: {self.child.name}")
        status = self.child.tick()

        if status == BehaviorStatus.SUCCESS:
            self.status = BehaviorStatus.FAILURE
            logger.debug(f"[{self.name}] Inverting SUCCESS -> FAILURE")
        elif status == BehaviorStatus.FAILURE:
            self.status = BehaviorStatus.SUCCESS
            logger.debug(f"[{self.name}] Inverting FAILURE -> SUCCESS")
        else:  # RUNNING
            self.status = BehaviorStatus.RUNNING
            logger.debug(f"[{self.name}] RUNNING stays RUNNING")

        return self.status

    def reset(self):
        """Reset this node and child."""
        super().reset()
        self.child.reset()
