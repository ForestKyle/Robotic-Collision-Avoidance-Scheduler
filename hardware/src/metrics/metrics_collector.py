"""
Metrics collection and JSON export for system performance evaluation.

Collects metrics across four categories:
- Real-time scheduling (deadline misses, response times, WCET violations)
- Navigation performance (obstacle avoidance, target acquisition, goal timing)
- Vision pipeline (detection latency, ArUco detection rate)
- Safety mechanisms (watchdog intervals, emergency stops, fallback triggers)
"""

import json
import threading
import time
import statistics
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, List, Optional, Any
from pathlib import Path


@dataclass
class TaskSchedulingMetrics:
    """Per-task scheduling metrics."""
    name: str
    period_ms: float
    wcet_ms: float
    deadline_ms: float
    executions: int
    deadline_misses: int
    deadline_miss_rate: float
    wcet_violations: int
    response_time_min_ms: float
    response_time_max_ms: float
    response_time_avg_ms: float


@dataclass
class SchedulingMetrics:
    """Overall scheduling metrics."""
    tasks: Dict[str, TaskSchedulingMetrics]
    overall_deadline_miss_rate: float
    overall_wcet_violations: int
    theoretical_utilization: float
    actual_utilization: float
    utilization_bound: float
    scheduler_overhead_avg_ms: float
    scheduler_overhead_max_ms: float
    total_runtime_seconds: float


@dataclass
class NavigationMetrics:
    """Navigation performance metrics."""
    obstacles_avoided: int
    collisions: int
    avoidance_success_rate: float
    target_acquisition_time_seconds: Optional[float]
    time_to_goal_seconds: Optional[float]
    final_distance_cm: Optional[float]
    total_stuck_events: int
    stuck_recoveries_successful: int
    stuck_recovery_rate: float


@dataclass
class VisionMetrics:
    """Vision pipeline metrics."""
    detection_latency_min_ms: float
    detection_latency_max_ms: float
    detection_latency_avg_ms: float
    total_frames_processed: int
    frames_with_markers: int
    aruco_detection_rate: float


@dataclass
class SafetyMetrics:
    """Safety system metrics."""
    watchdog_pet_count: int
    watchdog_pet_interval_avg_ms: float
    watchdog_pet_interval_stddev_ms: float
    emergency_stop_count: int
    vision_fallback_trigger_count: int


@dataclass
class SystemMetrics:
    """Complete system metrics for JSON export."""
    timestamp: str
    runtime_seconds: float
    scheduling: SchedulingMetrics
    navigation: NavigationMetrics
    vision: VisionMetrics
    safety: SafetyMetrics


class MetricsCollector:
    """
    Centralized metrics collection and JSON export.

    Thread-safe collector that aggregates metrics from all subsystems
    and exports to JSON on shutdown.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._start_time = time.time()

        # Scheduler overhead tracking
        self._scheduler_overhead_samples: List[float] = []
        self._max_overhead_samples = 1000

        # Navigation tracking
        self._obstacles_avoided: int = 0
        self._collisions: int = 0
        self._target_first_detected_time: Optional[float] = None
        self._navigating_start_time: Optional[float] = None
        self._searching_start_time: Optional[float] = None
        self._reached_time: Optional[float] = None
        self._final_distance_cm: Optional[float] = None
        self._stuck_events: int = 0
        self._stuck_recoveries_successful: int = 0

        # Vision tracking
        self._frames_with_markers: int = 0

    # --- Recording methods ---

    def record_scheduler_overhead(self, overhead_ms: float):
        """Record scheduler loop overhead sample."""
        with self._lock:
            self._scheduler_overhead_samples.append(overhead_ms)
            if len(self._scheduler_overhead_samples) > self._max_overhead_samples:
                self._scheduler_overhead_samples.pop(0)

    def record_obstacle_avoided(self):
        """Record successful obstacle avoidance."""
        with self._lock:
            self._obstacles_avoided += 1

    def record_collision(self):
        """Record collision event."""
        with self._lock:
            self._collisions += 1

    def record_target_first_detected(self, timestamp: Optional[float] = None):
        """Record when target marker was first detected."""
        with self._lock:
            if self._target_first_detected_time is None:
                self._target_first_detected_time = timestamp or time.time()

    def record_navigation_state_change(self, new_state: str, timestamp: Optional[float] = None):
        """Record navigation state transition."""
        ts = timestamp or time.time()
        with self._lock:
            if new_state == "searching" and self._searching_start_time is None:
                self._searching_start_time = ts
            elif new_state == "navigating" and self._navigating_start_time is None:
                self._navigating_start_time = ts
            elif new_state == "reached" and self._reached_time is None:
                self._reached_time = ts

    def record_goal_reached(self, final_distance_cm: float):
        """Record goal reached with final distance."""
        with self._lock:
            self._final_distance_cm = final_distance_cm
            if self._reached_time is None:
                self._reached_time = time.time()

    def record_stuck_event(self):
        """Record stuck detection event."""
        with self._lock:
            self._stuck_events += 1

    def record_stuck_recovery(self, successful: bool):
        """Record stuck recovery attempt result."""
        with self._lock:
            if successful:
                self._stuck_recoveries_successful += 1

    def record_frame_with_markers(self):
        """Record a frame where ArUco markers were detected."""
        with self._lock:
            self._frames_with_markers += 1

    # --- Export method ---

    def export_to_json(
        self,
        filepath: str,
        scheduler=None,
        watchdog=None,
        shared_state=None,
        navigator=None,
        vision_task=None
    ) -> bool:
        """
        Export all metrics to JSON file.

        Args:
            filepath: Output file path
            scheduler: RMScheduler instance for scheduling metrics
            watchdog: Watchdog instance for safety metrics
            shared_state: SharedState instance for vision stats
            navigator: AutonomousNavigator instance for navigation metrics
            vision_task: VisionPerceptionTask instance (optional)

        Returns:
            True if export succeeded, False otherwise
        """
        try:
            runtime = time.time() - self._start_time

            # Build scheduling metrics
            scheduling = self._build_scheduling_metrics(scheduler, runtime)

            # Build navigation metrics
            navigation = self._build_navigation_metrics(navigator)

            # Build vision metrics
            vision = self._build_vision_metrics(shared_state, vision_task)

            # Build safety metrics
            safety = self._build_safety_metrics(watchdog)

            # Create system metrics
            system_metrics = SystemMetrics(
                timestamp=datetime.now().isoformat(),
                runtime_seconds=round(runtime, 2),
                scheduling=scheduling,
                navigation=navigation,
                vision=vision,
                safety=safety
            )

            # Convert to dict and write JSON
            metrics_dict = self._dataclass_to_dict(system_metrics)

            output_path = Path(filepath)
            with open(output_path, 'w') as f:
                json.dump(metrics_dict, f, indent=2)

            return True

        except Exception as e:
            import logging
            logging.getLogger(__name__).error(f"Failed to export metrics: {e}")
            return False

    def _build_scheduling_metrics(self, scheduler, runtime: float) -> SchedulingMetrics:
        """Build scheduling metrics from RMScheduler."""
        tasks_metrics = {}
        total_deadline_misses = 0
        total_executions = 0
        total_wcet_violations = 0
        actual_utilization = 0.0
        utilization_bound = 0.0

        if scheduler is not None:
            try:
                scheduler_metrics = scheduler.get_metrics()
                utilization_bound = scheduler_metrics.utilization_bound
                actual_utilization = scheduler_metrics.total_utilization

                for task_metric in scheduler_metrics.tasks:
                    # Calculate average response time
                    avg_rt = 0.0
                    if task_metric.executions > 0:
                        avg_rt = task_metric.avg_response_time

                    # Get min response time (added field)
                    min_rt = getattr(task_metric, 'min_response_time', 0.0)
                    if min_rt == float('inf'):
                        min_rt = 0.0

                    # Get WCET violations (added field)
                    wcet_violations = getattr(task_metric, 'wcet_violations', 0)

                    # Calculate deadline miss rate
                    miss_rate = 0.0
                    if task_metric.executions > 0:
                        miss_rate = task_metric.missed_deadlines / task_metric.executions

                    tasks_metrics[task_metric.name] = TaskSchedulingMetrics(
                        name=task_metric.name,
                        period_ms=task_metric.period,
                        wcet_ms=task_metric.wcet,
                        deadline_ms=task_metric.deadline,
                        executions=task_metric.executions,
                        deadline_misses=task_metric.missed_deadlines,
                        deadline_miss_rate=round(miss_rate, 6),
                        wcet_violations=wcet_violations,
                        response_time_min_ms=round(min_rt, 3),
                        response_time_max_ms=round(task_metric.max_response_time, 3),
                        response_time_avg_ms=round(avg_rt, 3)
                    )

                    total_deadline_misses += task_metric.missed_deadlines
                    total_executions += task_metric.executions
                    total_wcet_violations += wcet_violations

            except Exception:
                pass

        # Calculate overall deadline miss rate
        overall_miss_rate = 0.0
        if total_executions > 0:
            overall_miss_rate = total_deadline_misses / total_executions

        # Calculate scheduler overhead stats
        overhead_avg = 0.0
        overhead_max = 0.0
        with self._lock:
            if self._scheduler_overhead_samples:
                overhead_avg = statistics.mean(self._scheduler_overhead_samples)
                overhead_max = max(self._scheduler_overhead_samples)

        return SchedulingMetrics(
            tasks=tasks_metrics,
            overall_deadline_miss_rate=round(overall_miss_rate, 6),
            overall_wcet_violations=total_wcet_violations,
            theoretical_utilization=0.677,  # 5-task Liu-Layland bound approximation
            actual_utilization=round(actual_utilization, 4),
            utilization_bound=round(utilization_bound, 4),
            scheduler_overhead_avg_ms=round(overhead_avg, 4),
            scheduler_overhead_max_ms=round(overhead_max, 4),
            total_runtime_seconds=round(runtime, 2)
        )

    def _build_navigation_metrics(self, navigator) -> NavigationMetrics:
        """Build navigation metrics from AutonomousNavigator."""
        with self._lock:
            obstacles_avoided = self._obstacles_avoided
            collisions = self._collisions
            target_first_detected = self._target_first_detected_time
            navigating_start = self._navigating_start_time
            searching_start = self._searching_start_time
            reached_time = self._reached_time
            final_distance = self._final_distance_cm
            stuck_events = self._stuck_events
            stuck_recoveries = self._stuck_recoveries_successful

        # Try to get metrics from navigator if available
        if navigator is not None:
            try:
                nav_metrics = navigator.get_navigation_metrics()
                obstacles_avoided = nav_metrics.get('obstacles_avoided', obstacles_avoided)
                collisions = nav_metrics.get('collisions', collisions)
                stuck_events = nav_metrics.get('stuck_events', stuck_events)
                stuck_recoveries = nav_metrics.get('stuck_recoveries_successful', stuck_recoveries)
                if nav_metrics.get('final_distance_cm') is not None:
                    final_distance = nav_metrics['final_distance_cm']
            except (AttributeError, Exception):
                pass

        # Calculate avoidance success rate
        total_encounters = obstacles_avoided + collisions
        avoidance_rate = 1.0 if total_encounters == 0 else obstacles_avoided / total_encounters

        # Calculate target acquisition time
        target_acq_time = None
        if target_first_detected is not None and navigating_start is not None:
            target_acq_time = navigating_start - target_first_detected

        # Calculate time to goal
        time_to_goal = None
        start_time = searching_start or self._start_time
        if reached_time is not None:
            time_to_goal = reached_time - start_time

        # Calculate stuck recovery rate
        stuck_recovery_rate = 1.0 if stuck_events == 0 else stuck_recoveries / stuck_events

        return NavigationMetrics(
            obstacles_avoided=obstacles_avoided,
            collisions=collisions,
            avoidance_success_rate=round(avoidance_rate, 4),
            target_acquisition_time_seconds=round(target_acq_time, 3) if target_acq_time else None,
            time_to_goal_seconds=round(time_to_goal, 3) if time_to_goal else None,
            final_distance_cm=round(final_distance, 2) if final_distance else None,
            total_stuck_events=stuck_events,
            stuck_recoveries_successful=stuck_recoveries,
            stuck_recovery_rate=round(stuck_recovery_rate, 4)
        )

    def _build_vision_metrics(self, shared_state, vision_task) -> VisionMetrics:
        """Build vision metrics from SharedState and VisionTask."""
        total_frames = 0
        latency_min = 0.0
        latency_max = 0.0
        latency_avg = 0.0

        if shared_state is not None:
            try:
                stats = shared_state.get_vision_stats()
                total_frames = stats.total_frames
                latency_min = stats.min_processing_time_ms
                latency_max = stats.max_processing_time_ms
                latency_avg = stats.avg_processing_time_ms

                # Handle inf for min if no frames processed
                if latency_min == float('inf'):
                    latency_min = 0.0
            except (AttributeError, Exception):
                pass

        # Get frames with markers
        with self._lock:
            frames_with_markers = self._frames_with_markers

        # Try to get from vision_task if available
        if vision_task is not None:
            try:
                frames_with_markers = vision_task.get_frames_with_markers()
            except (AttributeError, Exception):
                pass

        # Calculate detection rate
        detection_rate = 0.0
        if total_frames > 0:
            detection_rate = frames_with_markers / total_frames

        return VisionMetrics(
            detection_latency_min_ms=round(latency_min, 3),
            detection_latency_max_ms=round(latency_max, 3),
            detection_latency_avg_ms=round(latency_avg, 3),
            total_frames_processed=total_frames,
            frames_with_markers=frames_with_markers,
            aruco_detection_rate=round(detection_rate, 4)
        )

    def _build_safety_metrics(self, watchdog) -> SafetyMetrics:
        """Build safety metrics from Watchdog."""
        pet_count = 0
        pet_interval_avg = 0.0
        pet_interval_stddev = 0.0
        emergency_stops = 0
        vision_fallback_count = 0

        if watchdog is not None:
            try:
                # Get pet timestamps
                pet_timestamps = watchdog.get_pet_timestamps()
                pet_count = len(pet_timestamps)

                # Calculate interval statistics
                if len(pet_timestamps) >= 2:
                    intervals = []
                    for i in range(1, len(pet_timestamps)):
                        interval_ms = (pet_timestamps[i] - pet_timestamps[i-1]) * 1000
                        intervals.append(interval_ms)

                    if intervals:
                        pet_interval_avg = statistics.mean(intervals)
                        if len(intervals) >= 2:
                            pet_interval_stddev = statistics.stdev(intervals)

                # Get emergency stop count
                stats = watchdog.get_statistics()
                emergency_stops = stats.total_emergency_stops

                # Get vision fallback count
                vision_fallback_count = watchdog.get_vision_fallback_count()

            except (AttributeError, Exception):
                pass

        return SafetyMetrics(
            watchdog_pet_count=pet_count,
            watchdog_pet_interval_avg_ms=round(pet_interval_avg, 3),
            watchdog_pet_interval_stddev_ms=round(pet_interval_stddev, 3),
            emergency_stop_count=emergency_stops,
            vision_fallback_trigger_count=vision_fallback_count
        )

    def _dataclass_to_dict(self, obj: Any) -> Any:
        """Recursively convert dataclasses to dictionaries."""
        if hasattr(obj, '__dataclass_fields__'):
            result = {}
            for field_name in obj.__dataclass_fields__:
                value = getattr(obj, field_name)
                result[field_name] = self._dataclass_to_dict(value)
            return result
        elif isinstance(obj, dict):
            return {k: self._dataclass_to_dict(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self._dataclass_to_dict(item) for item in obj]
        else:
            return obj


# Global singleton instance
_metrics_collector: Optional[MetricsCollector] = None


def get_metrics_collector() -> MetricsCollector:
    """Get global MetricsCollector instance (singleton)."""
    global _metrics_collector
    if _metrics_collector is None:
        _metrics_collector = MetricsCollector()
    return _metrics_collector
