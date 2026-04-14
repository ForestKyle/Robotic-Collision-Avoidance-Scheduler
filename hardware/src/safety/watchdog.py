"""
Watchdog Timer for robot safety.

Monitors system health and triggers emergency stop if not periodically reset.
Supports multi-task monitoring with per-task deadline tracking and health status.
"""

import time
import threading
from typing import Callable, Optional, Dict
from enum import Enum
from dataclasses import dataclass, field
import logging

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


class TaskCriticality(Enum):
    """Task criticality levels for watchdog monitoring."""
    CRITICAL = "critical"  # Must never fail (Sensors, Motor)
    HIGH = "high"  # Can miss occasionally but not repeatedly (Vision)
    MEDIUM = "medium"  # Can degrade gracefully (BehaviorTree)


class TaskHealthStatus(Enum):
    """Health status of a monitored task."""
    HEALTHY = "healthy"  # Task operating normally
    DEGRADED = "degraded"  # Task experiencing issues but still functional
    FAILED = "failed"  # Task has failed, emergency action required


@dataclass
class TaskMonitoringState:
    """
    State for monitoring a single task.

    Attributes:
        name: Task identifier
        criticality: Criticality level
        max_consecutive_misses: Maximum allowed consecutive deadline misses
        consecutive_misses: Current consecutive deadline miss count
        total_misses: Total number of deadline misses
        total_executions: Total number of task executions
        longest_miss_streak: Longest streak of consecutive misses
        last_heartbeat: Timestamp of last successful execution
        health_status: Current health status
        enabled: Whether monitoring is enabled for this task
    """
    name: str
    criticality: TaskCriticality
    max_consecutive_misses: int
    consecutive_misses: int = 0
    total_misses: int = 0
    total_executions: int = 0
    longest_miss_streak: int = 0
    last_heartbeat: float = 0.0
    health_status: TaskHealthStatus = TaskHealthStatus.HEALTHY
    enabled: bool = True


@dataclass
class WatchdogStatistics:
    """
    Statistics for watchdog monitoring.

    Attributes:
        start_time: Time when watchdog was initialized
        last_emergency_stop: Time of last emergency stop (0 if never triggered)
        total_emergency_stops: Total number of emergency stops triggered
        vision_fallback_active: Whether vision fallback mode is active
        monitored_tasks: Number of tasks being monitored
        failed_tasks: List of currently failed task names
    """
    start_time: float = 0.0
    last_emergency_stop: float = 0.0
    total_emergency_stops: int = 0
    vision_fallback_active: bool = False
    monitored_tasks: int = 0
    failed_tasks: list = field(default_factory=list)

    def get_uptime(self) -> float:
        """Get system uptime in seconds."""
        if self.start_time == 0.0:
            return 0.0
        return time.time() - self.start_time

    def get_time_since_last_emergency(self) -> float:
        """Get time since last emergency stop in seconds."""
        if self.last_emergency_stop == 0.0:
            return float('inf')
        return time.time() - self.last_emergency_stop


class Watchdog:
    """
    Watchdog timer for detecting system failures.

    Must be periodically "petted" to indicate system is healthy.
    If timeout expires without being pet, triggers emergency action.

    Now includes multi-task monitoring with deadline tracking,
    vision fallback support, and comprehensive health monitoring.
    """

    def __init__(self, timeout: float = 2.0, callback: Optional[Callable] = None):
        """
        Initialize watchdog timer.

        Args:
            timeout: Timeout in seconds before triggering
            callback: Function to call when watchdog triggers
        """
        logger.info(f"[WATCHDOG] Initializing watchdog timer: timeout={timeout}s, "
                   f"callback={'set' if callback else 'not set'}")

        self.timeout = timeout
        self.callback = callback
        self.last_pet_time = time.time()
        self.enabled = True
        self.triggered = False

        # Multi-task monitoring
        self._lock = threading.Lock()
        self._monitored_tasks: Dict[str, TaskMonitoringState] = {}
        self._statistics = WatchdogStatistics(start_time=time.time())

        # Vision fallback mode
        self._vision_fallback_enabled = False
        self._ir_only_mode = False
        self._vision_fallback_count: int = 0

        # Pet timestamp tracking for metrics
        self._pet_timestamps: list = []
        self._max_pet_timestamps: int = 1000

        logger.info(f"[WATCHDOG] Watchdog initialized and enabled")

    def pet(self):
        """Reset the watchdog timer (indicate system is healthy)."""
        current_time = time.time()
        time_since_last_pet = current_time - self.last_pet_time
        logger.debug(f"[WATCHDOG] Pet called (time_since_last={time_since_last_pet*1000:.2f}ms, "
                   f"timestamp={current_time:.6f})")
        self.last_pet_time = current_time
        self.triggered = False

        # Track pet timestamps for metrics
        self._pet_timestamps.append(current_time)
        if len(self._pet_timestamps) > self._max_pet_timestamps:
            self._pet_timestamps.pop(0)

    def check(self) -> bool:
        """
        Check if watchdog has timed out.

        Returns:
            True if timeout exceeded (watchdog triggered)
        """
        if not self.enabled:
            logger.debug(f"[WATCHDOG] Check called but watchdog is disabled")
            return False

        elapsed = time.time() - self.last_pet_time
        time_remaining = self.timeout - elapsed

        logger.debug(f"[WATCHDOG] Timeout check: elapsed={elapsed:.3f}s, "
                   f"timeout={self.timeout}s, remaining={time_remaining:.3f}s")

        if elapsed > self.timeout and not self.triggered:
            logger.critical(f"[WATCHDOG] ========== TIMEOUT DETECTED ==========")
            logger.critical(f"[WATCHDOG] Watchdog timed out! Elapsed: {elapsed:.3f}s > Timeout: {self.timeout}s")
            self.triggered = True
            if self.callback:
                logger.info(f"[WATCHDOG] Invoking timeout callback...")
                self.callback()
                logger.info(f"[WATCHDOG] Timeout callback completed")
            else:
                logger.warning(f"[WATCHDOG] No callback registered for timeout!")
            return True

        return self.triggered

    def reset(self):
        """Reset watchdog to initial state."""
        self.last_pet_time = time.time()
        self.triggered = False

    def enable(self):
        """Enable watchdog monitoring."""
        self.enabled = True
        self.reset()

    def disable(self):
        """Disable watchdog monitoring."""
        self.enabled = False
        self.triggered = False

    def set_timeout(self, timeout: float):
        """
        Set watchdog timeout.

        Args:
            timeout: New timeout in seconds
        """
        self.timeout = timeout

    def set_callback(self, callback: Callable):
        """
        Set callback function for watchdog trigger.

        Args:
            callback: Function to call when triggered
        """
        self.callback = callback

    def get_time_remaining(self) -> float:
        """
        Get time remaining until timeout.

        Returns:
            Seconds remaining (negative if already triggered)
        """
        elapsed = time.time() - self.last_pet_time
        return self.timeout - elapsed

    def is_triggered(self) -> bool:
        """Check if watchdog is currently triggered."""
        return self.triggered

    # Multi-task monitoring methods

    def register_task(self, task_name: str, criticality: TaskCriticality,
                     max_consecutive_misses: int = 3) -> bool:
        """
        Register a task for deadline monitoring.

        Args:
            task_name: Unique task identifier
            criticality: Task criticality level (CRITICAL, HIGH, MEDIUM)
            max_consecutive_misses: Maximum allowed consecutive deadline misses

        Returns:
            True if task registered successfully, False if already registered
        """
        with self._lock:
            if task_name in self._monitored_tasks:
                logger.warning(f"[WATCHDOG] Task '{task_name}' already registered, ignoring")
                return False

            logger.info(f"[WATCHDOG] Registering task: name='{task_name}', "
                       f"criticality={criticality.value}, max_consecutive_misses={max_consecutive_misses}")

            self._monitored_tasks[task_name] = TaskMonitoringState(
                name=task_name,
                criticality=criticality,
                max_consecutive_misses=max_consecutive_misses,
                last_heartbeat=time.time()
            )

            self._statistics.monitored_tasks = len(self._monitored_tasks)
            logger.debug(f"[WATCHDOG] Total monitored tasks: {self._statistics.monitored_tasks}")
            return True

    def unregister_task(self, task_name: str) -> bool:
        """
        Unregister a task from monitoring.

        Args:
            task_name: Task identifier to remove

        Returns:
            True if task was unregistered, False if not found
        """
        with self._lock:
            if task_name not in self._monitored_tasks:
                return False

            del self._monitored_tasks[task_name]
            self._statistics.monitored_tasks = len(self._monitored_tasks)

            # Update failed tasks list
            if task_name in self._statistics.failed_tasks:
                self._statistics.failed_tasks.remove(task_name)

            return True

    def report_task_execution(self, task_name: str, execution_time: float,
                             deadline: float) -> bool:
        """
        Report successful task execution.

        Args:
            task_name: Task identifier
            execution_time: Actual execution time in milliseconds
            deadline: Task deadline in milliseconds

        Returns:
            True if deadline was met, False if deadline was missed
        """
        deadline_met = execution_time <= deadline

        with self._lock:
            if task_name not in self._monitored_tasks:
                logger.debug(f"[WATCHDOG] Execution report for unregistered task '{task_name}', ignoring")
                return deadline_met

            task_state = self._monitored_tasks[task_name]
            task_state.total_executions += 1
            task_state.last_heartbeat = time.time()

            logger.debug(f"[WATCHDOG] Task '{task_name}' execution report: "
                       f"exec_time={execution_time:.2f}ms, deadline={deadline}ms, "
                       f"met={deadline_met}, executions={task_state.total_executions}")

            if deadline_met:
                # Reset consecutive misses on success
                if task_state.consecutive_misses > 0:
                    logger.info(f"[WATCHDOG] Task '{task_name}' recovered: "
                              f"consecutive_misses reset from {task_state.consecutive_misses} to 0")
                task_state.consecutive_misses = 0
                old_health = task_state.health_status
                task_state.health_status = TaskHealthStatus.HEALTHY

                if old_health != TaskHealthStatus.HEALTHY:
                    logger.info(f"[WATCHDOG] Task '{task_name}' health status: "
                              f"{old_health.value} -> {TaskHealthStatus.HEALTHY.value}")

                # Remove from failed tasks if present
                if task_name in self._statistics.failed_tasks:
                    self._statistics.failed_tasks.remove(task_name)
                    logger.info(f"[WATCHDOG] Task '{task_name}' removed from failed tasks list")
            else:
                # Report as deadline miss
                logger.debug(f"[WATCHDOG] Deadline miss detected for '{task_name}', reporting...")
                self.report_deadline_miss(task_name)

        return deadline_met

    def report_deadline_miss(self, task_name: str):
        """
        Report a deadline miss for a task.

        Args:
            task_name: Task identifier that missed its deadline
        """
        with self._lock:
            if task_name not in self._monitored_tasks:
                logger.warning(f"[WATCHDOG] Deadline miss reported for unregistered task '{task_name}'")
                return

            task_state = self._monitored_tasks[task_name]

            if not task_state.enabled:
                logger.debug(f"[WATCHDOG] Deadline miss for disabled task '{task_name}', ignoring")
                return

            task_state.consecutive_misses += 1
            task_state.total_misses += 1

            logger.warning(f"[WATCHDOG] DEADLINE MISS: Task '{task_name}' missed deadline "
                         f"(consecutive={task_state.consecutive_misses}, "
                         f"total={task_state.total_misses}/{task_state.total_executions})")

            # Update longest miss streak
            if task_state.consecutive_misses > task_state.longest_miss_streak:
                task_state.longest_miss_streak = task_state.consecutive_misses
                logger.info(f"[WATCHDOG] NEW RECORD: Task '{task_name}' longest miss streak: "
                          f"{task_state.longest_miss_streak}")

            # Update health status based on consecutive misses
            old_health = task_state.health_status

            if task_state.consecutive_misses >= task_state.max_consecutive_misses:
                task_state.health_status = TaskHealthStatus.FAILED
                logger.error(f"[WATCHDOG] Task '{task_name}' FAILED: "
                           f"{task_state.consecutive_misses} consecutive misses >= "
                           f"threshold {task_state.max_consecutive_misses}")

                if task_name not in self._statistics.failed_tasks:
                    self._statistics.failed_tasks.append(task_name)
                    logger.error(f"[WATCHDOG] Task '{task_name}' added to failed tasks list")

                # Trigger emergency actions based on criticality
                logger.error(f"[WATCHDOG] Handling task failure for '{task_name}' "
                           f"(criticality={task_state.criticality.value})")
                self._handle_task_failure(task_name, task_state)
            elif task_state.consecutive_misses > task_state.max_consecutive_misses // 2:
                task_state.health_status = TaskHealthStatus.DEGRADED
                if old_health != TaskHealthStatus.DEGRADED:
                    logger.warning(f"[WATCHDOG] Task '{task_name}' health: "
                                 f"{old_health.value} -> DEGRADED "
                                 f"({task_state.consecutive_misses} consecutive misses)")
            else:
                task_state.health_status = TaskHealthStatus.HEALTHY

            if old_health != task_state.health_status:
                logger.info(f"[WATCHDOG] Task '{task_name}' health status changed: "
                          f"{old_health.value} -> {task_state.health_status.value}")

    def _handle_task_failure(self, task_name: str, task_state: TaskMonitoringState):
        """
        Handle task failure based on criticality level.

        Args:
            task_name: Name of the failed task
            task_state: Task monitoring state
        """
        logger.critical(f"[WATCHDOG] ========== TASK FAILURE HANDLER ==========")
        logger.critical(f"[WATCHDOG] Task: {task_name}")
        logger.critical(f"[WATCHDOG] Criticality: {task_state.criticality.value}")
        logger.critical(f"[WATCHDOG] Consecutive misses: {task_state.consecutive_misses}")
        logger.critical(f"[WATCHDOG] Total misses: {task_state.total_misses}/{task_state.total_executions}")

        # CRITICAL tasks: Immediate emergency stop
        if task_state.criticality == TaskCriticality.CRITICAL:
            logger.critical(f"[WATCHDOG] CRITICAL task failed - triggering emergency stop")
            self._trigger_emergency_stop(
                f"CRITICAL task '{task_name}' failed after "
                f"{task_state.consecutive_misses} consecutive deadline misses"
            )

        # HIGH criticality (Vision): Try fallback mode
        elif task_state.criticality == TaskCriticality.HIGH:
            if task_name.lower() == "vision" or "vision" in task_name.lower():
                logger.warning(f"[WATCHDOG] HIGH criticality vision task failed")
                if not self._vision_fallback_enabled:
                    logger.warning(f"[WATCHDOG] Attempting vision fallback mode (IR-only navigation)")
                    self.enable_vision_fallback_mode()
                else:
                    logger.error(f"[WATCHDOG] Vision already in fallback mode, checking IR sensors...")
                    # Vision already in fallback, check if IR is also failing
                    self._check_total_navigation_failure()
            else:
                # Non-vision HIGH criticality task
                logger.critical(f"[WATCHDOG] HIGH criticality non-vision task failed - triggering emergency stop")
                self._trigger_emergency_stop(
                    f"HIGH criticality task '{task_name}' failed after "
                    f"{task_state.consecutive_misses} consecutive deadline misses"
                )

        # MEDIUM tasks: Log warning but continue
        elif task_state.criticality == TaskCriticality.MEDIUM:
            logger.warning(f"[WATCHDOG] MEDIUM criticality task '{task_name}' degraded "
                         f"({task_state.consecutive_misses} consecutive misses) - continuing operation")

    def _check_total_navigation_failure(self):
        """Check if both vision and IR navigation have failed."""
        logger.warning(f"[WATCHDOG] Checking for total navigation failure...")

        # Check if IR sensors are also failing
        ir_failed = False
        failed_ir_tasks = []
        with self._lock:
            for task_name, task_state in self._monitored_tasks.items():
                if "sensor" in task_name.lower() or "ir" in task_name.lower():
                    logger.debug(f"[WATCHDOG] Checking IR task '{task_name}': health={task_state.health_status.value}")
                    if task_state.health_status == TaskHealthStatus.FAILED:
                        ir_failed = True
                        failed_ir_tasks.append(task_name)

        if ir_failed:
            logger.critical(f"[WATCHDOG] TOTAL NAVIGATION FAILURE DETECTED!")
            logger.critical(f"[WATCHDOG] Failed vision AND IR tasks: {failed_ir_tasks}")
            self._trigger_emergency_stop(
                "Total navigation failure: Both vision and IR sensors failed"
            )
        else:
            logger.info(f"[WATCHDOG] IR sensors still operational - fallback mode active")

    def _trigger_emergency_stop(self, reason: str):
        """
        Trigger emergency stop.

        Args:
            reason: Reason for emergency stop
        """
        logger.critical(f"[WATCHDOG] ==========================================")
        logger.critical(f"[WATCHDOG] EMERGENCY STOP TRIGGERED!")
        logger.critical(f"[WATCHDOG] ==========================================")
        logger.critical(f"[WATCHDOG] Reason: {reason}")
        logger.critical(f"[WATCHDOG] Timestamp: {time.time():.6f}")

        self._statistics.total_emergency_stops += 1
        self._statistics.last_emergency_stop = time.time()

        logger.critical(f"[WATCHDOG] Total emergency stops: {self._statistics.total_emergency_stops}")
        logger.critical(f"[WATCHDOG] System uptime: {self._statistics.get_uptime():.2f}s")
        logger.critical(f"[WATCHDOG] Failed tasks: {self._statistics.failed_tasks}")

        # Log all task states
        logger.critical(f"[WATCHDOG] Current task states:")
        for task_name, task_state in self._monitored_tasks.items():
            logger.critical(f"[WATCHDOG]   {task_name}: health={task_state.health_status.value}, "
                          f"consecutive_misses={task_state.consecutive_misses}, "
                          f"total_misses={task_state.total_misses}/{task_state.total_executions}")

        self.triggered = True
        if self.callback:
            logger.critical(f"[WATCHDOG] Invoking emergency stop callback...")
            self.callback()
            logger.critical(f"[WATCHDOG] Emergency stop callback completed")
        else:
            logger.critical(f"[WATCHDOG] WARNING: No emergency stop callback registered!")

        logger.critical(f"[WATCHDOG] ==========================================")

    def get_task_health_status(self, task_name: str) -> Optional[TaskHealthStatus]:
        """
        Get current health status of a task.

        Args:
            task_name: Task identifier

        Returns:
            TaskHealthStatus if task is registered, None otherwise
        """
        with self._lock:
            if task_name not in self._monitored_tasks:
                return None
            return self._monitored_tasks[task_name].health_status

    def get_task_state(self, task_name: str) -> Optional[TaskMonitoringState]:
        """
        Get complete monitoring state for a task.

        Args:
            task_name: Task identifier

        Returns:
            Copy of TaskMonitoringState if task is registered, None otherwise
        """
        with self._lock:
            if task_name not in self._monitored_tasks:
                return None

            state = self._monitored_tasks[task_name]
            # Return a copy to prevent external modification
            return TaskMonitoringState(
                name=state.name,
                criticality=state.criticality,
                max_consecutive_misses=state.max_consecutive_misses,
                consecutive_misses=state.consecutive_misses,
                total_misses=state.total_misses,
                total_executions=state.total_executions,
                longest_miss_streak=state.longest_miss_streak,
                last_heartbeat=state.last_heartbeat,
                health_status=state.health_status,
                enabled=state.enabled
            )

    def enable_vision_fallback_mode(self):
        """
        Enable vision fallback mode - switch to IR-only navigation.

        Disables vision processing and relies solely on IR sensors.
        """
        if self._vision_fallback_enabled:
            logger.debug(f"[WATCHDOG] Vision fallback mode already enabled, ignoring")
            return

        logger.warning(f"[WATCHDOG] ========== ENABLING VISION FALLBACK MODE ==========")
        logger.warning(f"[WATCHDOG] Switching to IR-only navigation")
        logger.warning(f"[WATCHDOG] Vision processing will be disabled")

        self._vision_fallback_enabled = True
        self._ir_only_mode = True
        self._statistics.vision_fallback_active = True
        self._vision_fallback_count += 1

        # Disable vision task monitoring
        disabled_tasks = []
        with self._lock:
            for task_name, task_state in self._monitored_tasks.items():
                if "vision" in task_name.lower():
                    task_state.enabled = False
                    disabled_tasks.append(task_name)
                    logger.info(f"[WATCHDOG] Disabled monitoring for vision task: '{task_name}'")

        logger.warning(f"[WATCHDOG] Vision fallback mode active - {len(disabled_tasks)} tasks disabled")
        logger.warning(f"[WATCHDOG] Disabled tasks: {disabled_tasks}")
        logger.warning(f"[WATCHDOG] ==========================================")

    def disable_vision_fallback_mode(self):
        """Disable vision fallback mode and re-enable vision processing."""
        if not self._vision_fallback_enabled:
            logger.debug(f"[WATCHDOG] Vision fallback mode not enabled, ignoring disable request")
            return

        logger.info(f"[WATCHDOG] ========== DISABLING VISION FALLBACK MODE ==========")
        logger.info(f"[WATCHDOG] Re-enabling vision processing")

        self._vision_fallback_enabled = False
        self._ir_only_mode = False
        self._statistics.vision_fallback_active = False

        # Re-enable vision task monitoring
        enabled_tasks = []
        with self._lock:
            for task_name, task_state in self._monitored_tasks.items():
                if "vision" in task_name.lower():
                    task_state.enabled = True
                    task_state.consecutive_misses = 0
                    task_state.health_status = TaskHealthStatus.HEALTHY
                    enabled_tasks.append(task_name)
                    logger.info(f"[WATCHDOG] Re-enabled monitoring for vision task: '{task_name}' "
                              f"(reset counters and health)")

        logger.info(f"[WATCHDOG] Vision fallback mode disabled - {len(enabled_tasks)} tasks re-enabled")
        logger.info(f"[WATCHDOG] Re-enabled tasks: {enabled_tasks}")
        logger.info(f"[WATCHDOG] ==========================================")

    def is_vision_fallback_active(self) -> bool:
        """Check if vision fallback mode is currently active."""
        return self._vision_fallback_enabled

    def get_statistics(self) -> WatchdogStatistics:
        """
        Get watchdog statistics.

        Returns:
            Copy of current WatchdogStatistics
        """
        with self._lock:
            # Create a copy
            return WatchdogStatistics(
                start_time=self._statistics.start_time,
                last_emergency_stop=self._statistics.last_emergency_stop,
                total_emergency_stops=self._statistics.total_emergency_stops,
                vision_fallback_active=self._statistics.vision_fallback_active,
                monitored_tasks=self._statistics.monitored_tasks,
                failed_tasks=self._statistics.failed_tasks.copy()
            )

    def get_all_task_states(self) -> Dict[str, TaskMonitoringState]:
        """
        Get monitoring state for all registered tasks.

        Returns:
            Dictionary mapping task names to their monitoring states (copies)
        """
        with self._lock:
            result = {}
            for task_name, state in self._monitored_tasks.items():
                result[task_name] = TaskMonitoringState(
                    name=state.name,
                    criticality=state.criticality,
                    max_consecutive_misses=state.max_consecutive_misses,
                    consecutive_misses=state.consecutive_misses,
                    total_misses=state.total_misses,
                    total_executions=state.total_executions,
                    longest_miss_streak=state.longest_miss_streak,
                    last_heartbeat=state.last_heartbeat,
                    health_status=state.health_status,
                    enabled=state.enabled
                )
            return result

    def reset_statistics(self):
        """Reset all statistics (does not affect task monitoring state)."""
        with self._lock:
            self._statistics = WatchdogStatistics(start_time=time.time())

    def reset_task_statistics(self, task_name: str) -> bool:
        """
        Reset statistics for a specific task.

        Args:
            task_name: Task identifier

        Returns:
            True if task statistics were reset, False if task not found
        """
        with self._lock:
            if task_name not in self._monitored_tasks:
                return False

            state = self._monitored_tasks[task_name]
            state.consecutive_misses = 0
            state.total_misses = 0
            state.total_executions = 0
            state.longest_miss_streak = 0
            state.health_status = TaskHealthStatus.HEALTHY

            # Remove from failed tasks if present
            if task_name in self._statistics.failed_tasks:
                self._statistics.failed_tasks.remove(task_name)

            return True

    def get_pet_timestamps(self) -> list:
        """
        Get list of watchdog pet timestamps.

        Returns:
            List of timestamps (seconds since epoch) when pet() was called.
            Limited to most recent 1000 entries.
        """
        return self._pet_timestamps.copy()

    def get_vision_fallback_count(self) -> int:
        """
        Get the number of times vision fallback mode was triggered.

        Returns:
            Count of vision fallback activations.
        """
        return self._vision_fallback_count
