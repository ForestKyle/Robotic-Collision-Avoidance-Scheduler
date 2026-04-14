"""
Visual debugging tools for real-time system monitoring.

Provides multiple debugging visualizers that can be enabled/disabled independently:
1. RealTimeMonitor - Live terminal dashboard with ASCII art
2. SchedulerVisualizer - RMS task timeline with Gantt-style visualization
3. StateLogger - Record all state for replay/analysis
4. PerformanceProfiler - System performance dashboard with plots
5. ErrorVisualizer - Show errors on camera feed
6. DebugOverlay - Add internal state to camera widget

All visualizers are designed to have minimal performance impact when disabled.
"""

import time
import threading
import json
import collections
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional, Deque
from enum import Enum
import numpy as np

# Optional imports for visualization
try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class SystemSnapshot:
    """Complete system state snapshot for logging."""
    timestamp: float

    # Robot state
    robot_x: float = 0.0
    robot_y: float = 0.0
    robot_theta: float = 0.0
    robot_vx: float = 0.0
    robot_vy: float = 0.0
    motor_left: int = 0
    motor_right: int = 0

    # Sensor data
    ir_left: bool = False
    ir_right: bool = False

    # Vision data
    object_detections: List[Dict] = field(default_factory=list)
    aruco_markers: List[Dict] = field(default_factory=list)
    depth_estimates: Dict[int, float] = field(default_factory=dict)

    # Decision/behavior
    current_behavior: str = "unknown"
    behavior_status: str = "unknown"

    # Performance
    vision_fps: float = 0.0
    vision_time_ms: float = 0.0
    cpu_usage: float = 0.0

    # Errors/warnings
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass
class TaskExecutionRecord:
    """Record of a single task execution."""
    task_name: str
    start_time: float
    end_time: float
    execution_time_ms: float
    deadline_ms: float
    deadline_met: bool
    period_ms: float


@dataclass
class PerformanceRecord:
    """Performance metrics at a point in time."""
    timestamp: float
    task_name: str
    execution_time_ms: float
    wcet_ms: float
    deadline_ms: float
    cpu_usage: float = 0.0
    memory_mb: float = 0.0


# =============================================================================
# 1. RealTimeMonitor - Live Terminal Dashboard
# =============================================================================

class RealTimeMonitor:
    """
    Live terminal dashboard with ASCII art display.

    Shows:
    - ASCII art robot status
    - Task execution timeline (Gantt-style in terminal)
    - CPU utilization bar graph
    - Sensor readings (live updates)
    - Detection counts
    - Motor speeds
    - Latest errors/warnings
    """

    def __init__(self, enabled: bool = True, update_rate_hz: float = 2.0):
        """
        Initialize real-time monitor.

        Args:
            enabled: Whether monitoring is enabled
            update_rate_hz: Screen update rate in Hz
        """
        self.enabled = enabled
        self.update_rate_hz = update_rate_hz
        self._lock = threading.Lock()

        # State data
        self.robot_state = {
            'x': 0.0, 'y': 0.0, 'theta': 0.0,
            'motor_left': 0, 'motor_right': 0
        }
        self.sensor_state = {
            'ir_left': False, 'ir_right': False,
            'object_count': 0, 'marker_count': 0
        }
        self.task_executions: Deque[TaskExecutionRecord] = collections.deque(maxlen=50)
        self.cpu_usage = 0.0
        self.errors: Deque[str] = collections.deque(maxlen=10)
        self.warnings: Deque[str] = collections.deque(maxlen=10)

        # Monitor thread
        self._thread: Optional[threading.Thread] = None
        self._running = False

    def start(self):
        """Start the monitoring thread."""
        if not self.enabled or self._running:
            return

        self._running = True
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop the monitoring thread."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _monitor_loop(self):
        """Main monitoring loop - updates terminal display."""
        while self._running:
            self._render_dashboard()
            time.sleep(1.0 / self.update_rate_hz)

    def _render_dashboard(self):
        """Render the dashboard to terminal."""
        if not self.enabled:
            return

        with self._lock:
            # Clear screen (ANSI escape code)
            print("\033[2J\033[H", end='')

            # Title
            print("=" * 80)
            print(" " * 25 + "REAL-TIME SYSTEM MONITOR")
            print("=" * 80)
            print()

            # Robot status ASCII art
            self._render_robot_ascii()
            print()

            # Sensor readings
            self._render_sensors()
            print()

            # Task timeline
            self._render_task_timeline()
            print()

            # CPU utilization
            self._render_cpu_bar()
            print()

            # Errors and warnings
            self._render_errors_warnings()
            print()

    def _render_robot_ascii(self):
        """Render ASCII art robot with motor speeds."""
        left_speed = self.robot_state['motor_left']
        right_speed = self.robot_state['motor_right']

        # Simple robot representation
        print("    ROBOT STATUS")
        print("    ┌─────────┐")
        print(f"    │ L:{left_speed:4d}  │  Motors")
        print(f"    │ R:{right_speed:4d}  │")
        print("    └─────────┘")

        # Position
        x, y, theta = self.robot_state['x'], self.robot_state['y'], self.robot_state['theta']
        print(f"    Pos: ({x:.1f}, {y:.1f})  θ: {np.rad2deg(theta):.1f}°")

    def _render_sensors(self):
        """Render sensor status."""
        ir_l = "■" if self.sensor_state['ir_left'] else "□"
        ir_r = "■" if self.sensor_state['ir_right'] else "□"

        print(f"    SENSORS: IR_L:{ir_l}  IR_R:{ir_r}  " +
              f"Objects:{self.sensor_state['object_count']}  " +
              f"Markers:{self.sensor_state['marker_count']}")

    def _render_task_timeline(self):
        """Render recent task executions as Gantt-style timeline."""
        print("    TASK TIMELINE (last 20):")

        # Get recent executions
        recent = list(self.task_executions)[-20:]
        if not recent:
            print("      (no task data)")
            return

        # Group by task name
        tasks = {}
        for record in recent:
            if record.task_name not in tasks:
                tasks[record.task_name] = []
            tasks[record.task_name].append(record)

        # Render each task
        for task_name, executions in tasks.items():
            # Count deadline misses
            misses = sum(1 for e in executions if not e.deadline_met)
            miss_rate = (misses / len(executions)) * 100 if executions else 0

            # Render bar
            status = "✓" if misses == 0 else f"✗{misses}"
            bar = self._create_timeline_bar(executions)
            print(f"      {task_name:15s} [{bar}] {status} ({miss_rate:.0f}% miss)")

    def _create_timeline_bar(self, executions: List[TaskExecutionRecord], width: int = 30) -> str:
        """Create ASCII timeline bar for task executions."""
        bar = [' '] * width

        if not executions:
            return ''.join(bar)

        # Map executions to bar positions
        time_span = executions[-1].end_time - executions[0].start_time
        if time_span <= 0:
            time_span = 1.0

        for execution in executions:
            # Calculate position in bar
            relative_time = execution.end_time - executions[0].start_time
            pos = int((relative_time / time_span) * (width - 1))
            pos = min(pos, width - 1)

            # Mark deadline miss with X, success with |
            bar[pos] = 'X' if not execution.deadline_met else '|'

        return ''.join(bar)

    def _render_cpu_bar(self):
        """Render CPU utilization as ASCII bar graph."""
        cpu = self.cpu_usage
        bar_width = 50
        filled = int((cpu / 100.0) * bar_width)
        empty = bar_width - filled

        bar = "█" * filled + "░" * empty
        print(f"    CPU: [{bar}] {cpu:.1f}%")

    def _render_errors_warnings(self):
        """Render latest errors and warnings."""
        print("    ERRORS:")
        if self.errors:
            for error in list(self.errors)[-5:]:
                print(f"      ✗ {error}")
        else:
            print("      (none)")

        print("    WARNINGS:")
        if self.warnings:
            for warning in list(self.warnings)[-3:]:
                print(f"      ! {warning}")
        else:
            print("      (none)")

    # Public update methods

    def update_robot_state(self, x: float, y: float, theta: float,
                          motor_left: int, motor_right: int):
        """Update robot state."""
        if not self.enabled:
            return
        with self._lock:
            self.robot_state.update({
                'x': x, 'y': y, 'theta': theta,
                'motor_left': motor_left, 'motor_right': motor_right
            })

    def update_sensors(self, ir_left: bool, ir_right: bool,
                      object_count: int, marker_count: int):
        """Update sensor readings."""
        if not self.enabled:
            return
        with self._lock:
            self.sensor_state.update({
                'ir_left': ir_left, 'ir_right': ir_right,
                'object_count': object_count, 'marker_count': marker_count
            })

    def add_task_execution(self, task_name: str, start_time: float, end_time: float,
                          deadline_ms: float, period_ms: float):
        """Add task execution record."""
        if not self.enabled:
            return

        execution_time_ms = (end_time - start_time) * 1000
        deadline_met = execution_time_ms <= deadline_ms

        record = TaskExecutionRecord(
            task_name=task_name,
            start_time=start_time,
            end_time=end_time,
            execution_time_ms=execution_time_ms,
            deadline_ms=deadline_ms,
            deadline_met=deadline_met,
            period_ms=period_ms
        )

        with self._lock:
            self.task_executions.append(record)

    def update_cpu_usage(self, usage: float):
        """Update CPU usage percentage."""
        if not self.enabled:
            return
        with self._lock:
            self.cpu_usage = usage

    def add_error(self, error: str):
        """Add error message."""
        if not self.enabled:
            return
        with self._lock:
            self.errors.append(f"[{time.strftime('%H:%M:%S')}] {error}")

    def add_warning(self, warning: str):
        """Add warning message."""
        if not self.enabled:
            return
        with self._lock:
            self.warnings.append(f"[{time.strftime('%H:%M:%S')}] {warning}")


# =============================================================================
# 2. SchedulerVisualizer - RMS Task Timeline
# =============================================================================

class SchedulerVisualizer:
    """
    Visualize RMS task timeline as Gantt chart.

    Shows:
    - Task periods and execution
    - Deadline misses highlighted in red
    - Idle time
    - Hyperperiod
    - Save to image file
    """

    def __init__(self, enabled: bool = True):
        """Initialize scheduler visualizer."""
        self.enabled = enabled
        self._lock = threading.Lock()

        # Task execution history
        self.executions: List[TaskExecutionRecord] = []
        self.task_info: Dict[str, Dict] = {}  # Task metadata

        # Time window for visualization
        self.window_start = 0.0
        self.window_duration = 5.0  # seconds

    def set_task_info(self, task_name: str, period_ms: float, wcet_ms: float, deadline_ms: float):
        """Register task information."""
        if not self.enabled:
            return
        with self._lock:
            self.task_info[task_name] = {
                'period_ms': period_ms,
                'wcet_ms': wcet_ms,
                'deadline_ms': deadline_ms
            }

    def add_execution(self, task_name: str, start_time: float, end_time: float,
                     deadline_met: bool):
        """Add task execution to history."""
        if not self.enabled:
            return

        execution_time_ms = (end_time - start_time) * 1000

        # Get task info
        info = self.task_info.get(task_name, {
            'period_ms': 100,
            'wcet_ms': 50,
            'deadline_ms': 100
        })

        record = TaskExecutionRecord(
            task_name=task_name,
            start_time=start_time,
            end_time=end_time,
            execution_time_ms=execution_time_ms,
            deadline_ms=info['deadline_ms'],
            deadline_met=deadline_met,
            period_ms=info['period_ms']
        )

        with self._lock:
            self.executions.append(record)

            # Keep only recent history (last 1000 executions)
            if len(self.executions) > 1000:
                self.executions = self.executions[-1000:]

    def plot_timeline(self, output_path: str, window_duration: float = 5.0):
        """
        Plot task timeline and save to file.

        Args:
            output_path: Path to save image file
            window_duration: Time window to visualize (seconds)
        """
        if not self.enabled or not MATPLOTLIB_AVAILABLE:
            print("SchedulerVisualizer: matplotlib not available")
            return

        with self._lock:
            if not self.executions:
                print("SchedulerVisualizer: No execution data")
                return

            # Get recent window
            latest_time = self.executions[-1].end_time
            start_time = latest_time - window_duration

            # Filter executions in window
            window_execs = [e for e in self.executions
                           if e.end_time >= start_time]

            if not window_execs:
                print("SchedulerVisualizer: No executions in window")
                return

            # Create figure
            fig, ax = plt.subplots(figsize=(14, 6))

            # Get unique tasks
            tasks = sorted(set(e.task_name for e in window_execs))
            task_to_y = {task: i for i, task in enumerate(tasks)}

            # Plot each execution
            for execution in window_execs:
                y = task_to_y[execution.task_name]
                start = execution.start_time - start_time
                duration = execution.end_time - execution.start_time

                # Color: red for deadline miss, green for success
                color = 'red' if not execution.deadline_met else 'green'
                alpha = 0.7 if not execution.deadline_met else 0.5

                # Draw execution bar
                rect = Rectangle((start, y - 0.4), duration, 0.8,
                               facecolor=color, alpha=alpha, edgecolor='black')
                ax.add_patch(rect)

            # Plot deadline markers
            for execution in window_execs:
                if not execution.deadline_met:
                    y = task_to_y[execution.task_name]
                    deadline_time = execution.start_time + execution.deadline_ms / 1000
                    x = deadline_time - start_time
                    ax.plot([x, x], [y - 0.5, y + 0.5], 'r--', linewidth=2)

            # Format plot
            ax.set_yticks(range(len(tasks)))
            ax.set_yticklabels(tasks)
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Task')
            ax.set_title(f'RMS Task Timeline (last {window_duration}s)')
            ax.set_xlim(0, window_duration)
            ax.set_ylim(-0.5, len(tasks) - 0.5)
            ax.grid(True, alpha=0.3)

            # Add legend
            from matplotlib.patches import Patch
            legend_elements = [
                Patch(facecolor='green', alpha=0.5, label='Success'),
                Patch(facecolor='red', alpha=0.7, label='Deadline Miss')
            ]
            ax.legend(handles=legend_elements, loc='upper right')

            plt.tight_layout()
            plt.savefig(output_path, dpi=150)
            plt.close(fig)

            print(f"SchedulerVisualizer: Saved timeline to {output_path}")

    def get_statistics(self) -> Dict[str, Any]:
        """Get scheduler statistics."""
        if not self.enabled:
            return {}

        with self._lock:
            if not self.executions:
                return {}

            stats = {}

            # Per-task statistics
            for task_name in set(e.task_name for e in self.executions):
                task_execs = [e for e in self.executions if e.task_name == task_name]

                total = len(task_execs)
                misses = sum(1 for e in task_execs if not e.deadline_met)
                avg_time = np.mean([e.execution_time_ms for e in task_execs])
                max_time = max(e.execution_time_ms for e in task_execs)

                stats[task_name] = {
                    'total_executions': total,
                    'deadline_misses': misses,
                    'miss_rate': (misses / total) * 100 if total > 0 else 0,
                    'avg_execution_time_ms': avg_time,
                    'max_execution_time_ms': max_time
                }

            return stats


# =============================================================================
# 3. StateLogger - Record All State for Replay
# =============================================================================

class StateLogger:
    """
    Record complete system state for replay and analysis.

    Captures:
    - Robot state every frame
    - All sensor inputs
    - All detections
    - All decisions
    - Save to JSON for replay/analysis
    """

    def __init__(self, enabled: bool = True, max_snapshots: int = 10000):
        """
        Initialize state logger.

        Args:
            enabled: Whether logging is enabled
            max_snapshots: Maximum number of snapshots to keep in memory
        """
        self.enabled = enabled
        self.max_snapshots = max_snapshots
        self._lock = threading.Lock()

        self.snapshots: Deque[SystemSnapshot] = collections.deque(maxlen=max_snapshots)
        self.session_start = time.time()

    def log_snapshot(self, snapshot: SystemSnapshot):
        """
        Log a system snapshot.

        Args:
            snapshot: SystemSnapshot to record
        """
        if not self.enabled:
            return

        with self._lock:
            self.snapshots.append(snapshot)

    def save_to_json(self, output_path: str):
        """
        Save all snapshots to JSON file.

        Args:
            output_path: Path to output JSON file
        """
        if not self.enabled:
            print("StateLogger: Logging disabled")
            return

        with self._lock:
            data = {
                'session_start': self.session_start,
                'session_duration': time.time() - self.session_start,
                'snapshot_count': len(self.snapshots),
                'snapshots': [asdict(s) for s in self.snapshots]
            }

            with open(output_path, 'w') as f:
                json.dump(data, f, indent=2)

            print(f"StateLogger: Saved {len(self.snapshots)} snapshots to {output_path}")

    def load_from_json(self, input_path: str):
        """
        Load snapshots from JSON file.

        Args:
            input_path: Path to input JSON file
        """
        with open(input_path, 'r') as f:
            data = json.load(f)

        with self._lock:
            self.session_start = data['session_start']
            self.snapshots.clear()

            for snap_dict in data['snapshots']:
                snapshot = SystemSnapshot(**snap_dict)
                self.snapshots.append(snapshot)

        print(f"StateLogger: Loaded {len(self.snapshots)} snapshots from {input_path}")

    def get_snapshots(self, start_time: Optional[float] = None,
                     end_time: Optional[float] = None) -> List[SystemSnapshot]:
        """
        Get snapshots within time range.

        Args:
            start_time: Start timestamp (None for beginning)
            end_time: End timestamp (None for end)

        Returns:
            List of snapshots in range
        """
        with self._lock:
            result = list(self.snapshots)

        if start_time is not None:
            result = [s for s in result if s.timestamp >= start_time]
        if end_time is not None:
            result = [s for s in result if s.timestamp <= end_time]

        return result

    def clear(self):
        """Clear all logged snapshots."""
        with self._lock:
            self.snapshots.clear()
            self.session_start = time.time()


# =============================================================================
# 4. PerformanceProfiler - System Performance Dashboard
# =============================================================================

class PerformanceProfiler:
    """
    System performance profiler and dashboard.

    Tracks and plots:
    - Execution times over time
    - Histogram of task times
    - WCET tracking with violations
    - Memory usage over time
    - FPS graph
    """

    def __init__(self, enabled: bool = True, history_size: int = 1000):
        """
        Initialize performance profiler.

        Args:
            enabled: Whether profiling is enabled
            history_size: Number of records to keep
        """
        self.enabled = enabled
        self.history_size = history_size
        self._lock = threading.Lock()

        # Performance records
        self.records: Dict[str, Deque[PerformanceRecord]] = {}

        # FPS tracking
        self.fps_history: Deque[tuple] = collections.deque(maxlen=history_size)

    def add_record(self, task_name: str, execution_time_ms: float,
                  wcet_ms: float, deadline_ms: float,
                  cpu_usage: float = 0.0, memory_mb: float = 0.0):
        """
        Add performance record for a task.

        Args:
            task_name: Task identifier
            execution_time_ms: Actual execution time
            wcet_ms: Worst-case execution time threshold
            deadline_ms: Task deadline
            cpu_usage: CPU usage percentage
            memory_mb: Memory usage in MB
        """
        if not self.enabled:
            return

        record = PerformanceRecord(
            timestamp=time.time(),
            task_name=task_name,
            execution_time_ms=execution_time_ms,
            wcet_ms=wcet_ms,
            deadline_ms=deadline_ms,
            cpu_usage=cpu_usage,
            memory_mb=memory_mb
        )

        with self._lock:
            if task_name not in self.records:
                self.records[task_name] = collections.deque(maxlen=self.history_size)
            self.records[task_name].append(record)

    def add_fps_sample(self, fps: float, timestamp: Optional[float] = None):
        """Add FPS sample."""
        if not self.enabled:
            return

        if timestamp is None:
            timestamp = time.time()

        with self._lock:
            self.fps_history.append((timestamp, fps))

    def plot_execution_times(self, output_path: str, task_name: Optional[str] = None):
        """
        Plot execution times over time.

        Args:
            output_path: Path to save plot
            task_name: Specific task to plot (None for all tasks)
        """
        if not self.enabled or not MATPLOTLIB_AVAILABLE:
            print("PerformanceProfiler: matplotlib not available")
            return

        with self._lock:
            if not self.records:
                print("PerformanceProfiler: No performance data")
                return

            fig, ax = plt.subplots(figsize=(12, 6))

            # Plot specific task or all tasks
            tasks_to_plot = [task_name] if task_name else list(self.records.keys())

            for task in tasks_to_plot:
                if task not in self.records:
                    continue

                records = list(self.records[task])
                if not records:
                    continue

                times = [r.timestamp - records[0].timestamp for r in records]
                exec_times = [r.execution_time_ms for r in records]

                ax.plot(times, exec_times, label=task, marker='o', markersize=2)

                # Plot WCET threshold
                if records[0].wcet_ms > 0:
                    ax.axhline(y=records[0].wcet_ms, color='red',
                             linestyle='--', alpha=0.5, label=f'{task} WCET')

            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Execution Time (ms)')
            ax.set_title('Task Execution Times Over Time')
            ax.legend()
            ax.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(output_path, dpi=150)
            plt.close(fig)

            print(f"PerformanceProfiler: Saved execution time plot to {output_path}")

    def plot_histogram(self, output_path: str, task_name: str):
        """
        Plot histogram of task execution times.

        Args:
            output_path: Path to save plot
            task_name: Task to plot histogram for
        """
        if not self.enabled or not MATPLOTLIB_AVAILABLE:
            print("PerformanceProfiler: matplotlib not available")
            return

        with self._lock:
            if task_name not in self.records:
                print(f"PerformanceProfiler: No data for task '{task_name}'")
                return

            records = list(self.records[task_name])
            if not records:
                return

            exec_times = [r.execution_time_ms for r in records]
            wcet = records[0].wcet_ms

            fig, ax = plt.subplots(figsize=(10, 6))

            ax.hist(exec_times, bins=30, alpha=0.7, color='blue', edgecolor='black')

            if wcet > 0:
                ax.axvline(x=wcet, color='red', linestyle='--',
                          linewidth=2, label=f'WCET ({wcet:.1f}ms)')

            ax.set_xlabel('Execution Time (ms)')
            ax.set_ylabel('Frequency')
            ax.set_title(f'Execution Time Distribution - {task_name}')
            ax.legend()
            ax.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(output_path, dpi=150)
            plt.close(fig)

            print(f"PerformanceProfiler: Saved histogram to {output_path}")

    def plot_fps(self, output_path: str):
        """
        Plot FPS over time.

        Args:
            output_path: Path to save plot
        """
        if not self.enabled or not MATPLOTLIB_AVAILABLE:
            print("PerformanceProfiler: matplotlib not available")
            return

        with self._lock:
            if not self.fps_history:
                print("PerformanceProfiler: No FPS data")
                return

            fps_data = list(self.fps_history)
            times = [t - fps_data[0][0] for t, _ in fps_data]
            fps_values = [fps for _, fps in fps_data]

            fig, ax = plt.subplots(figsize=(12, 6))

            ax.plot(times, fps_values, color='green', linewidth=2)
            ax.fill_between(times, fps_values, alpha=0.3, color='green')

            ax.set_xlabel('Time (s)')
            ax.set_ylabel('FPS')
            ax.set_title('System FPS Over Time')
            ax.grid(True, alpha=0.3)

            # Add statistics
            avg_fps = np.mean(fps_values)
            ax.axhline(y=avg_fps, color='blue', linestyle='--',
                      label=f'Average: {avg_fps:.1f} FPS')
            ax.legend()

            plt.tight_layout()
            plt.savefig(output_path, dpi=150)
            plt.close(fig)

            print(f"PerformanceProfiler: Saved FPS plot to {output_path}")

    def get_wcet_violations(self, task_name: str) -> List[PerformanceRecord]:
        """
        Get all WCET violations for a task.

        Args:
            task_name: Task to check

        Returns:
            List of records where execution time exceeded WCET
        """
        with self._lock:
            if task_name not in self.records:
                return []

            violations = [r for r in self.records[task_name]
                         if r.execution_time_ms > r.wcet_ms]

            return violations


# =============================================================================
# 5. ErrorVisualizer - Show Errors on Camera Feed
# =============================================================================

class ErrorVisualizer:
    """
    Visualize errors and warnings on camera feed.

    Features:
    - Draw error messages on video
    - Flash red border on error
    - Show sensor disagreements visually
    - Highlight failed detections
    """

    def __init__(self, enabled: bool = True):
        """Initialize error visualizer."""
        self.enabled = enabled
        self._lock = threading.Lock()

        # Error state
        self.errors: Deque[tuple] = collections.deque(maxlen=5)  # (message, timestamp)
        self.warnings: Deque[tuple] = collections.deque(maxlen=3)
        self.sensor_disagreement = False
        self.last_error_time = 0.0

        # Flash effect
        self.flash_duration = 1.0  # seconds

    def add_error(self, message: str):
        """Add error message."""
        if not self.enabled:
            return
        with self._lock:
            self.errors.append((message, time.time()))
            self.last_error_time = time.time()

    def add_warning(self, message: str):
        """Add warning message."""
        if not self.enabled:
            return
        with self._lock:
            self.warnings.append((message, time.time()))

    def set_sensor_disagreement(self, disagreement: bool):
        """Set sensor disagreement flag."""
        if not self.enabled:
            return
        with self._lock:
            self.sensor_disagreement = disagreement

    def draw_on_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Draw error visualization on camera frame.

        Args:
            frame: Input frame (BGR format)

        Returns:
            Frame with error overlay
        """
        if not self.enabled or not CV2_AVAILABLE:
            return frame

        with self._lock:
            current_time = time.time()

            # Flash red border on recent error
            if current_time - self.last_error_time < self.flash_duration:
                # Draw thick red border
                cv2.rectangle(frame, (0, 0), (frame.shape[1]-1, frame.shape[0]-1),
                            (0, 0, 255), 10)

            # Draw error messages
            y_offset = 30
            for message, timestamp in list(self.errors):
                age = current_time - timestamp
                if age < 5.0:  # Show for 5 seconds
                    alpha = max(0.3, 1.0 - age / 5.0)
                    self._draw_text_with_bg(
                        frame, f"ERROR: {message}", (10, y_offset),
                        color=(0, 0, 255), alpha=alpha
                    )
                    y_offset += 30

            # Draw warning messages
            for message, timestamp in list(self.warnings):
                age = current_time - timestamp
                if age < 3.0:  # Show for 3 seconds
                    alpha = max(0.3, 1.0 - age / 3.0)
                    self._draw_text_with_bg(
                        frame, f"WARNING: {message}", (10, y_offset),
                        color=(0, 165, 255), alpha=alpha
                    )
                    y_offset += 30

            # Show sensor disagreement
            if self.sensor_disagreement:
                h, w = frame.shape[:2]
                self._draw_text_with_bg(
                    frame, "SENSOR DISAGREEMENT",
                    (w // 2 - 150, h - 30),
                    color=(0, 255, 255), alpha=0.8, scale=0.7
                )

        return frame

    def _draw_text_with_bg(self, frame, text, pos, color=(255, 255, 255),
                          alpha=1.0, scale=0.6):
        """Draw text with semi-transparent background."""
        if not CV2_AVAILABLE:
            return

        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = 2

        # Get text size
        (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)

        x, y = pos

        # Draw semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (x - 5, y - text_h - 5),
            (x + text_w + 5, y + baseline + 5),
            (0, 0, 0),
            -1
        )

        # Blend background
        cv2.addWeighted(overlay, alpha * 0.7, frame, 1 - alpha * 0.7, 0, frame)

        # Draw text
        cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


# =============================================================================
# 6. DebugOverlay - Add Internal State to Camera Widget
# =============================================================================

class DebugOverlay:
    """
    Add debug overlay showing all internal state on camera frame.

    Shows:
    - Behavior tree current node
    - Kalman filter state estimate
    - Potential fields vectors
    - Sensor readings
    - Task timing bars
    """

    def __init__(self, enabled: bool = True):
        """Initialize debug overlay."""
        self.enabled = enabled
        self._lock = threading.Lock()

        # State data
        self.behavior_node = "unknown"
        self.behavior_status = "unknown"
        self.kalman_state = None  # (x, y, vx, vy, theta)
        self.kalman_covariance = None
        self.potential_field_force = None  # (fx, fy)
        self.sensor_data = {}
        self.task_timings = {}  # task_name -> (execution_ms, deadline_ms)

    def set_behavior_state(self, node: str, status: str):
        """Set current behavior tree state."""
        if not self.enabled:
            return
        with self._lock:
            self.behavior_node = node
            self.behavior_status = status

    def set_kalman_state(self, x: float, y: float, vx: float, vy: float,
                        theta: float, covariance: Optional[np.ndarray] = None):
        """Set Kalman filter state estimate."""
        if not self.enabled:
            return
        with self._lock:
            self.kalman_state = (x, y, vx, vy, theta)
            self.kalman_covariance = covariance

    def set_potential_field(self, fx: float, fy: float):
        """Set potential field force vector."""
        if not self.enabled:
            return
        with self._lock:
            self.potential_field_force = (fx, fy)

    def set_sensor_data(self, sensor_name: str, value: Any):
        """Set sensor reading."""
        if not self.enabled:
            return
        with self._lock:
            self.sensor_data[sensor_name] = value

    def set_task_timing(self, task_name: str, execution_ms: float, deadline_ms: float):
        """Set task timing information."""
        if not self.enabled:
            return
        with self._lock:
            self.task_timings[task_name] = (execution_ms, deadline_ms)

    def draw_on_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Draw debug overlay on camera frame.

        Args:
            frame: Input frame (BGR format)

        Returns:
            Frame with debug overlay
        """
        if not self.enabled or not CV2_AVAILABLE:
            return frame

        with self._lock:
            h, w = frame.shape[:2]

            # Left panel - Behavior and Kalman
            self._draw_behavior_panel(frame)
            self._draw_kalman_panel(frame)

            # Bottom panel - Task timing bars
            self._draw_task_timings(frame)

            # Center - Potential field vector
            if self.potential_field_force:
                self._draw_potential_field_vector(frame)

        return frame

    def _draw_behavior_panel(self, frame):
        """Draw behavior tree state."""
        y_offset = h = frame.shape[0]
        y_offset = 60

        self._draw_text_bg(frame, "BEHAVIOR TREE", (10, y_offset),
                          color=(255, 255, 0), scale=0.5)
        y_offset += 25

        self._draw_text_bg(frame, f"Node: {self.behavior_node}", (10, y_offset),
                          scale=0.4)
        y_offset += 20

        status_color = (0, 255, 0) if self.behavior_status == "SUCCESS" else (0, 165, 255)
        self._draw_text_bg(frame, f"Status: {self.behavior_status}", (10, y_offset),
                          color=status_color, scale=0.4)

    def _draw_kalman_panel(self, frame):
        """Draw Kalman filter state."""
        y_offset = 150

        self._draw_text_bg(frame, "KALMAN FILTER", (10, y_offset),
                          color=(255, 255, 0), scale=0.5)
        y_offset += 25

        if self.kalman_state:
            x, y, vx, vy, theta = self.kalman_state

            self._draw_text_bg(frame, f"Pos: ({x:.1f}, {y:.1f})", (10, y_offset),
                              scale=0.4)
            y_offset += 20

            self._draw_text_bg(frame, f"Vel: ({vx:.1f}, {vy:.1f})", (10, y_offset),
                              scale=0.4)
            y_offset += 20

            self._draw_text_bg(frame, f"Heading: {np.rad2deg(theta):.1f}deg",
                              (10, y_offset), scale=0.4)

            # Draw uncertainty ellipse if covariance available
            if self.kalman_covariance is not None:
                uncertainty = np.sqrt(self.kalman_covariance[0, 0] +
                                    self.kalman_covariance[1, 1])
                y_offset += 20
                self._draw_text_bg(frame, f"Uncertainty: {uncertainty:.1f}cm",
                                  (10, y_offset), scale=0.4)

    def _draw_task_timings(self, frame):
        """Draw task timing bars at bottom."""
        h, w = frame.shape[:2]
        y_start = h - 100

        self._draw_text_bg(frame, "TASK TIMINGS", (10, y_start),
                          color=(255, 255, 0), scale=0.5)

        y_offset = y_start + 25
        for task_name, (exec_ms, deadline_ms) in self.task_timings.items():
            # Draw timing bar
            bar_width = 200
            bar_height = 15

            # Background bar
            cv2.rectangle(frame, (10, y_offset), (10 + bar_width, y_offset + bar_height),
                        (50, 50, 50), -1)

            # Filled bar (execution time)
            fill_width = int((exec_ms / deadline_ms) * bar_width)
            fill_width = min(fill_width, bar_width)

            color = (0, 255, 0) if exec_ms <= deadline_ms else (0, 0, 255)
            cv2.rectangle(frame, (10, y_offset), (10 + fill_width, y_offset + bar_height),
                        color, -1)

            # Label
            label = f"{task_name}: {exec_ms:.1f}/{deadline_ms:.1f}ms"
            self._draw_text_bg(frame, label, (220, y_offset + 12), scale=0.35)

            y_offset += 20

    def _draw_potential_field_vector(self, frame):
        """Draw potential field force vector at center."""
        if not self.potential_field_force:
            return

        h, w = frame.shape[:2]
        center_x, center_y = w // 2, h // 2

        fx, fy = self.potential_field_force
        magnitude = np.sqrt(fx**2 + fy**2)

        if magnitude > 0.1:
            # Scale for visualization
            scale = 50
            end_x = int(center_x + fx / magnitude * scale)
            end_y = int(center_y - fy / magnitude * scale)  # Flip y

            # Draw arrow
            cv2.arrowedLine(frame, (center_x, center_y), (end_x, end_y),
                          (255, 255, 0), 3, tipLength=0.3)

            # Draw magnitude
            self._draw_text_bg(frame, f"Force: {magnitude:.1f}",
                              (center_x + 10, center_y - 10),
                              color=(255, 255, 0), scale=0.5)

    def _draw_text_bg(self, frame, text, pos, color=(255, 255, 255),
                     scale=0.5, thickness=1):
        """Draw text with background."""
        if not CV2_AVAILABLE:
            return

        font = cv2.FONT_HERSHEY_SIMPLEX
        (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)

        x, y = pos

        # Background
        cv2.rectangle(frame, (x - 3, y - text_h - 3),
                     (x + text_w + 3, y + baseline + 3),
                     (0, 0, 0), -1)

        # Text
        cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


# =============================================================================
# Main Debug Manager
# =============================================================================

class DebugManager:
    """
    Central manager for all debug visualizers.

    Provides unified interface to enable/disable and configure all debug tools.
    """

    def __init__(self):
        """Initialize debug manager with all visualizers."""
        self.real_time_monitor = RealTimeMonitor(enabled=False)
        self.scheduler_visualizer = SchedulerVisualizer(enabled=False)
        self.state_logger = StateLogger(enabled=False)
        self.performance_profiler = PerformanceProfiler(enabled=False)
        self.error_visualizer = ErrorVisualizer(enabled=False)
        self.debug_overlay = DebugOverlay(enabled=False)

    def enable_all(self):
        """Enable all debug visualizers."""
        self.real_time_monitor.enabled = True
        self.scheduler_visualizer.enabled = True
        self.state_logger.enabled = True
        self.performance_profiler.enabled = True
        self.error_visualizer.enabled = True
        self.debug_overlay.enabled = True

        # Start monitoring
        self.real_time_monitor.start()

    def disable_all(self):
        """Disable all debug visualizers."""
        self.real_time_monitor.enabled = False
        self.scheduler_visualizer.enabled = False
        self.state_logger.enabled = False
        self.performance_profiler.enabled = False
        self.error_visualizer.enabled = False
        self.debug_overlay.enabled = False

        # Stop monitoring
        self.real_time_monitor.stop()

    def enable_terminal_monitor(self, update_rate_hz: float = 2.0):
        """Enable terminal monitor with specified update rate."""
        self.real_time_monitor.enabled = True
        self.real_time_monitor.update_rate_hz = update_rate_hz
        self.real_time_monitor.start()

    def enable_logging(self, max_snapshots: int = 10000):
        """Enable state logging."""
        self.state_logger.enabled = True
        self.state_logger.max_snapshots = max_snapshots

    def save_session(self, output_dir: str):
        """
        Save all debug data to output directory.

        Args:
            output_dir: Directory to save files
        """
        import os
        os.makedirs(output_dir, exist_ok=True)

        # Save state log
        if self.state_logger.enabled:
            self.state_logger.save_to_json(os.path.join(output_dir, 'state_log.json'))

        # Save scheduler timeline
        if self.scheduler_visualizer.enabled:
            self.scheduler_visualizer.plot_timeline(
                os.path.join(output_dir, 'scheduler_timeline.png')
            )

        # Save performance plots
        if self.performance_profiler.enabled:
            self.performance_profiler.plot_fps(
                os.path.join(output_dir, 'fps_plot.png')
            )

            # Plot for each tracked task
            for task_name in self.performance_profiler.records.keys():
                self.performance_profiler.plot_execution_times(
                    os.path.join(output_dir, f'exec_time_{task_name}.png'),
                    task_name=task_name
                )
                self.performance_profiler.plot_histogram(
                    os.path.join(output_dir, f'histogram_{task_name}.png'),
                    task_name=task_name
                )

        print(f"DebugManager: Session data saved to {output_dir}")


# Example usage
if __name__ == "__main__":
    # Create debug manager
    debug = DebugManager()

    # Enable specific visualizers
    debug.enable_terminal_monitor(update_rate_hz=2.0)
    debug.enable_logging(max_snapshots=5000)
    debug.performance_profiler.enabled = True

    # Simulate some updates
    for i in range(10):
        # Update robot state
        debug.real_time_monitor.update_robot_state(
            x=i * 10.0, y=i * 5.0, theta=0.1 * i,
            motor_left=50, motor_right=50
        )

        # Update sensors
        debug.real_time_monitor.update_sensors(
            ir_left=i % 2 == 0, ir_right=False,
            object_count=i % 3, marker_count=1
        )

        # Add task execution
        debug.real_time_monitor.add_task_execution(
            task_name="VisionTask",
            start_time=time.time(),
            end_time=time.time() + 0.015,
            deadline_ms=20.0,
            period_ms=33.0
        )

        time.sleep(0.5)

    # Save session
    debug.save_session("/tmp/debug_session")

    # Clean up
    debug.disable_all()
