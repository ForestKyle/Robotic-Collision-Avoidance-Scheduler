"""
Behavior Tree implementation for robot control.

A behavior tree is a hierarchical structure that controls decision-making.
Nodes return SUCCESS, FAILURE, or RUNNING states.
"""

from enum import Enum
from typing import List, Optional, Callable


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
        for child in self.children:
            status = child.tick()

            if status == BehaviorStatus.SUCCESS:
                self.status = BehaviorStatus.SUCCESS
                return self.status
            elif status == BehaviorStatus.RUNNING:
                self.status = BehaviorStatus.RUNNING
                return self.status

        # All children failed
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
        while self.current_child_index < len(self.children):
            child = self.children[self.current_child_index]
            status = child.tick()

            if status == BehaviorStatus.FAILURE:
                self.current_child_index = 0  # Reset for next time
                self.status = BehaviorStatus.FAILURE
                return self.status
            elif status == BehaviorStatus.RUNNING:
                self.status = BehaviorStatus.RUNNING
                return self.status

            # SUCCESS - move to next child
            self.current_child_index += 1

        # All children succeeded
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

    def __init__(self, name: str, condition_fn: Callable[[], bool]):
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
        return self.status


class Action(BehaviorNode):
    """
    Action node - performs an action.

    Returns status from action function.
    """

    def __init__(self, name: str, action_fn: Callable[[], BehaviorStatus]):
        """
        Args:
            name: Name of this action
            action_fn: Callable that returns BehaviorStatus
        """
        super().__init__(name)
        self.action_fn = action_fn

    def tick(self) -> BehaviorStatus:
        """Execute the action."""
        self.status = self.action_fn()
        return self.status


class Inverter(BehaviorNode):
    """
    Inverter (NOT) node - inverts child's result.

    SUCCESS -> FAILURE
    FAILURE -> SUCCESS
    RUNNING -> RUNNING
    """

    def __init__(self, name: str = "Inverter", child: Optional[BehaviorNode] = None):
        super().__init__(name)
        self.child = child

    def tick(self) -> BehaviorStatus:
        """Invert child's result."""
        if self.child is None:
            self.status = BehaviorStatus.FAILURE
            return self.status

        status = self.child.tick()

        if status == BehaviorStatus.SUCCESS:
            self.status = BehaviorStatus.FAILURE
        elif status == BehaviorStatus.FAILURE:
            self.status = BehaviorStatus.SUCCESS
        else:
            self.status = BehaviorStatus.RUNNING

        return self.status

    def reset(self):
        """Reset this node and child."""
        super().reset()
        if self.child:
            self.child.reset()


class Repeater(BehaviorNode):
    """
    Repeater node - repeats child N times or until failure.
    """

    def __init__(self, name: str = "Repeater", child: Optional[BehaviorNode] = None,
                 repeat_count: int = -1):
        """
        Args:
            name: Node name
            child: Child node to repeat
            repeat_count: Number of times to repeat (-1 for infinite)
        """
        super().__init__(name)
        self.child = child
        self.repeat_count = repeat_count
        self.current_count = 0

    def tick(self) -> BehaviorStatus:
        """Repeat child execution."""
        if self.child is None:
            self.status = BehaviorStatus.FAILURE
            return self.status

        status = self.child.tick()

        if status == BehaviorStatus.RUNNING:
            self.status = BehaviorStatus.RUNNING
            return self.status

        if status == BehaviorStatus.FAILURE:
            self.current_count = 0
            self.status = BehaviorStatus.FAILURE
            return self.status

        # Child succeeded
        self.current_count += 1

        if self.repeat_count > 0 and self.current_count >= self.repeat_count:
            self.current_count = 0
            self.status = BehaviorStatus.SUCCESS
            return self.status

        # Continue repeating
        self.child.reset()
        self.status = BehaviorStatus.RUNNING
        return self.status

    def reset(self):
        """Reset this node and child."""
        super().reset()
        self.current_count = 0
        if self.child:
            self.child.reset()
