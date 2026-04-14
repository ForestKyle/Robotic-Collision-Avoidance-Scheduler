"""
Rate-Monotonic Scheduler (RMS) for real-time task scheduling.

Implements fixed-priority preemptive scheduling where tasks with
shorter periods get higher priorities.
"""

import time
import threading
import heapq
from dataclasses import dataclass, field
from typing import Callable, Optional
import math
import logging

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


@dataclass
class Task:
    """
    Real-time task definition.

    Attributes:
        name: Task identifier
        period: Time between task releases (ms)
        wcet: Worst-case execution time (ms)
        callback: Function to execute
        deadline: Relative deadline (ms), defaults to period
    """
    name: str
    period: float  # ms
    wcet: float  # ms
    callback: Callable
    deadline: Optional[float] = None  # ms, defaults to period

    # Runtime state
    priority: int = 0
    next_release: float = 0
    executions: int = 0
    missed_deadlines: int = 0
    total_response_time: float = 0
    max_response_time: float = 0
    min_response_time: float = float('inf')
    last_execution_time: float = 0
    last_start_time: float = 0
    wcet_violations: int = 0

    def __post_init__(self):
        if self.deadline is None:
            self.deadline = self.period

    def __lt__(self, other):
        # For heap: lower priority number = higher priority
        return self.priority < other.priority


@dataclass
class TaskMetrics:
    """Metrics for a single task."""
    name: str
    period: float
    wcet: float
    deadline: float
    executions: int
    missed_deadlines: int
    avg_response_time: float
    max_response_time: float
    min_response_time: float
    last_execution_time: float
    utilization: float
    wcet_violations: int


@dataclass
class SchedulerMetrics:
    """Overall scheduler metrics."""
    total_utilization: float
    utilization_bound: float
    schedulable: bool
    tasks: list
    hyperperiod: float
    elapsed_time: float


class RMScheduler:
    """
    Rate-Monotonic Scheduler.

    Assigns priorities based on task periods (shorter period = higher priority).
    Uses a separate thread to manage task scheduling.
    """

    def __init__(self):
        self.tasks: dict[str, Task] = {}
        self.running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._start_time = 0

    def add_task(self, name: str, period: float, wcet: float,
                 callback: Callable, deadline: Optional[float] = None) -> Task:
        """
        Add a task to the scheduler.

        Args:
            name: Unique task identifier
            period: Task period in milliseconds
            wcet: Worst-case execution time in milliseconds
            callback: Function to call when task executes
            deadline: Relative deadline in ms (defaults to period)

        Returns:
            The created Task object
        """
        task = Task(name=name, period=period, wcet=wcet,
                    callback=callback, deadline=deadline)

        logger.info(f"[RMS] Registering task: name='{name}', period={period}ms, "
                   f"wcet={wcet}ms, deadline={task.deadline}ms")

        with self._lock:
            self.tasks[name] = task
            self._assign_priorities()

        logger.debug(f"[RMS] Task '{name}' assigned priority={task.priority} "
                    f"(lower number = higher priority)")
        logger.debug(f"[RMS] Total tasks registered: {len(self.tasks)}")

        return task

    def remove_task(self, name: str):
        """Remove a task from the scheduler."""
        with self._lock:
            if name in self.tasks:
                logger.info(f"[RMS] Removing task: '{name}'")
                del self.tasks[name]
                self._assign_priorities()
                logger.debug(f"[RMS] Total tasks remaining: {len(self.tasks)}")

    def _assign_priorities(self):
        """Assign priorities based on period (RMS: shorter period = higher priority)."""
        sorted_tasks = sorted(self.tasks.values(), key=lambda t: t.period)
        logger.debug(f"[RMS] Assigning priorities (RMS: shorter period = higher priority):")
        for i, task in enumerate(sorted_tasks):
            old_priority = task.priority
            task.priority = i
            if old_priority != i:
                logger.debug(f"[RMS]   Task '{task.name}': priority {old_priority} -> {i} "
                           f"(period={task.period}ms)")

    def _lcm(self, a: int, b: int) -> int:
        """Compute least common multiple."""
        return abs(a * b) // math.gcd(a, b)

    def get_hyperperiod(self) -> float:
        """Calculate the hyperperiod (LCM of all task periods)."""
        if not self.tasks:
            return 0

        periods = [int(t.period) for t in self.tasks.values()]
        result = periods[0]
        for p in periods[1:]:
            result = self._lcm(result, p)

        logger.debug(f"[RMS] Hyperperiod calculated: {result}ms (LCM of periods: {periods})")
        return float(result)

    def get_utilization(self) -> float:
        """Calculate total CPU utilization."""
        return sum(t.wcet / t.period for t in self.tasks.values())

    def get_utilization_bound(self) -> float:
        """
        Calculate Liu & Layland utilization bound.

        For n tasks: U <= n * (2^(1/n) - 1)
        """
        n = len(self.tasks)
        if n == 0:
            return 1.0
        return n * (2 ** (1 / n) - 1)

    def is_schedulable(self) -> bool:
        """
        Check if task set is schedulable using utilization bound test.

        Note: This is a sufficient but not necessary condition.
        """
        utilization = self.get_utilization()
        bound = self.get_utilization_bound()
        schedulable = utilization <= bound

        logger.info(f"[RMS] Schedulability analysis:")
        logger.info(f"[RMS]   Total utilization: {utilization:.4f} ({utilization*100:.2f}%)")
        logger.info(f"[RMS]   Liu & Layland bound: {bound:.4f} ({bound*100:.2f}%)")
        logger.info(f"[RMS]   Schedulable: {schedulable}")

        if not schedulable:
            logger.warning(f"[RMS] WARNING: Task set may not be schedulable! "
                         f"Utilization ({utilization:.4f}) exceeds bound ({bound:.4f})")

        # Log per-task utilization
        logger.debug(f"[RMS] Per-task utilization:")
        for task in sorted(self.tasks.values(), key=lambda t: t.priority):
            task_util = task.wcet / task.period
            logger.debug(f"[RMS]   {task.name}: {task_util:.4f} ({task_util*100:.2f}%) "
                        f"[priority={task.priority}]")

        return schedulable

    def start(self):
        """Start the scheduler."""
        if self.running:
            logger.warning(f"[RMS] Scheduler already running, ignoring start request")
            return

        logger.info(f"[RMS] ========== STARTING RMS SCHEDULER ==========")
        logger.info(f"[RMS] Total tasks: {len(self.tasks)}")

        self.running = True
        self._start_time = time.time()

        # Initialize task release times
        with self._lock:
            logger.debug(f"[RMS] Initializing task release times:")
            for task in self.tasks.values():
                task.next_release = self._start_time
                task.executions = 0
                task.missed_deadlines = 0
                task.total_response_time = 0
                task.max_response_time = 0
                task.min_response_time = float('inf')
                task.wcet_violations = 0
                logger.debug(f"[RMS]   {task.name}: next_release={self._start_time:.6f}s")

        # Perform schedulability check
        self.is_schedulable()

        self._thread = threading.Thread(target=self._scheduler_loop, daemon=True)
        self._thread.start()
        logger.info(f"[RMS] Scheduler thread started")

    def stop(self):
        """Stop the scheduler."""
        logger.info(f"[RMS] ========== STOPPING RMS SCHEDULER ==========")
        self.running = False
        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None
            logger.info(f"[RMS] Scheduler thread stopped")

        # Log final statistics
        with self._lock:
            logger.info(f"[RMS] Final execution statistics:")
            for task in sorted(self.tasks.values(), key=lambda t: t.priority):
                logger.info(f"[RMS]   {task.name}: executions={task.executions}, "
                          f"missed_deadlines={task.missed_deadlines}, "
                          f"avg_response={task.total_response_time/max(1, task.executions):.2f}ms")

    def _scheduler_loop(self):
        """Main scheduler loop."""
        logger.debug(f"[RMS] Scheduler loop started")
        loop_count = 0

        while self.running:
            current_time = time.time()
            loop_count += 1

            # Find highest priority ready task
            ready_task = None
            with self._lock:
                # Check all tasks in priority order
                ready_tasks = []
                for task in self.tasks.values():
                    if current_time >= task.next_release:
                        ready_tasks.append(task)

                if ready_tasks:
                    # Select highest priority (lowest priority number)
                    ready_task = min(ready_tasks, key=lambda t: t.priority)
                    time_since_release = (current_time - ready_task.next_release) * 1000
                    logger.debug(f"[RMS] [Loop {loop_count}] Dispatching task '{ready_task.name}' "
                               f"(priority={ready_task.priority}, "
                               f"delay={time_since_release:.2f}ms since release)")

            if ready_task:
                self._execute_task(ready_task, current_time)
            else:
                # Sleep until next task release
                with self._lock:
                    if self.tasks:
                        next_release = min(t.next_release for t in self.tasks.values())
                        sleep_time = max(0, next_release - time.time())
                        if sleep_time > 0:
                            if sleep_time > 0.01:  # Only log longer sleeps
                                logger.debug(f"[RMS] [Loop {loop_count}] No ready tasks, "
                                           f"sleeping {sleep_time*1000:.2f}ms until next release")
                            time.sleep(min(sleep_time, 0.001))
                    else:
                        time.sleep(0.001)

        logger.debug(f"[RMS] Scheduler loop exiting after {loop_count} iterations")

    def _execute_task(self, task: Task, release_time: float):
        """Execute a task and update its metrics."""
        task.last_start_time = time.time()
        logger.debug(f"[RMS] --> START execution: '{task.name}' at {task.last_start_time:.6f}s")

        # Execute task callback
        try:
            task.callback()
        except Exception as e:
            logger.error(f"[RMS] ERROR in task '{task.name}': {e}", exc_info=True)

        # Calculate execution time
        end_time = time.time()
        execution_time = (end_time - task.last_start_time) * 1000  # ms
        response_time = (end_time - release_time) * 1000  # ms

        logger.debug(f"[RMS] <-- END execution: '{task.name}' at {end_time:.6f}s "
                   f"(exec_time={execution_time:.2f}ms, response_time={response_time:.2f}ms)")

        # Update task state
        with self._lock:
            task.executions += 1
            task.last_execution_time = execution_time
            task.total_response_time += response_time
            old_max = task.max_response_time
            task.max_response_time = max(task.max_response_time, response_time)
            task.min_response_time = min(task.min_response_time, response_time)

            # Log state change
            avg_response = task.total_response_time / task.executions
            logger.debug(f"[RMS] Task '{task.name}' state: executions={task.executions}, "
                       f"avg_response={avg_response:.2f}ms, max_response={task.max_response_time:.2f}ms")

            if task.max_response_time > old_max:
                logger.info(f"[RMS] NEW MAX response time for '{task.name}': {task.max_response_time:.2f}ms")

            # Check for deadline miss
            deadline_miss = response_time > task.deadline
            if deadline_miss:
                task.missed_deadlines += 1
                miss_amount = response_time - task.deadline
                logger.warning(f"[RMS] DEADLINE MISS: Task '{task.name}' missed deadline by {miss_amount:.2f}ms "
                             f"(response={response_time:.2f}ms > deadline={task.deadline}ms) "
                             f"[Total misses: {task.missed_deadlines}/{task.executions}]")

            # Calculate CPU utilization and check for WCET violation
            task_utilization = (execution_time / task.period) * 100
            if execution_time > task.wcet:
                task.wcet_violations += 1
                logger.warning(f"[RMS] Task '{task.name}' exceeded WCET: {execution_time:.2f}ms > {task.wcet}ms "
                             f"(utilization spike: {task_utilization:.1f}%) "
                             f"[Total WCET violations: {task.wcet_violations}]")
            else:
                logger.debug(f"[RMS] Task '{task.name}' utilization: {task_utilization:.1f}% "
                           f"({execution_time:.2f}ms / {task.period}ms)")

            # Schedule next release
            old_next_release = task.next_release
            task.next_release = release_time + task.period / 1000
            logger.debug(f"[RMS] Task '{task.name}' next release: {old_next_release:.6f}s -> "
                       f"{task.next_release:.6f}s (period={task.period}ms)")

    def get_metrics(self) -> SchedulerMetrics:
        """Get current scheduler metrics."""
        with self._lock:
            task_metrics = []
            for task in self.tasks.values():
                avg_response = (task.total_response_time / task.executions
                                if task.executions > 0 else 0)
                utilization = task.wcet / task.period

                task_metrics.append(TaskMetrics(
                    name=task.name,
                    period=task.period,
                    wcet=task.wcet,
                    deadline=task.deadline,
                    executions=task.executions,
                    missed_deadlines=task.missed_deadlines,
                    avg_response_time=avg_response,
                    max_response_time=task.max_response_time,
                    min_response_time=task.min_response_time,
                    last_execution_time=task.last_execution_time,
                    utilization=utilization,
                    wcet_violations=task.wcet_violations
                ))

            elapsed = time.time() - self._start_time if self._start_time else 0

            return SchedulerMetrics(
                total_utilization=self.get_utilization(),
                utilization_bound=self.get_utilization_bound(),
                schedulable=self.is_schedulable(),
                tasks=task_metrics,
                hyperperiod=self.get_hyperperiod(),
                elapsed_time=elapsed
            )

    def get_task_metrics(self, name: str) -> Optional[TaskMetrics]:
        """Get metrics for a specific task."""
        metrics = self.get_metrics()
        for task in metrics.tasks:
            if task.name == name:
                return task
        return None
