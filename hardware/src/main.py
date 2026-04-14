#!/usr/bin/env python3
"""
TUI (Text User Interface) entry point for the robot using Textual.

Provides a terminal-based interface with:
- Camera display using block characters
- Real-time metrics and status panels
- WASD keyboard control
- Power profile selection

Usage:
    python main_tui.py [--profile balanced] [--target-marker 0] [--camera-mode block]
"""

import argparse
import os
import sys
import threading
import queue
from typing import Optional

# Add src directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Header, Footer, Static
from rich.table import Table
from rich.text import Text

# Import textual_image BEFORE app runs (terminal detection happens at import)
try:
    from textual_image.widget import Image as TextualImage
    TEXTUAL_IMAGE_AVAILABLE = True
except ImportError:
    TEXTUAL_IMAGE_AVAILABLE = False
    TextualImage = None

try:
    from PIL import Image as PILImage
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    PILImage = None

from config import PowerProfile, get_config
from shared_state import SharedState
from camera_headless import HeadlessCamera, MockCamera
from tui.camera_renderer import get_best_renderer

# Optional imports
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

try:
    from control.robot import Robot
    ROBOT_AVAILABLE = True
except ImportError:
    ROBOT_AVAILABLE = False
    Robot = None

try:
    from navigation.autonomous_navigator import AutonomousNavigator
    NAVIGATOR_AVAILABLE = True
except ImportError:
    NAVIGATOR_AVAILABLE = False
    AutonomousNavigator = None

try:
    from scheduler.rms import RMScheduler
    SCHEDULER_AVAILABLE = True
except ImportError:
    SCHEDULER_AVAILABLE = False
    RMScheduler = None

try:
    from safety.watchdog import Watchdog
    WATCHDOG_AVAILABLE = True
except ImportError:
    WATCHDOG_AVAILABLE = False
    Watchdog = None

try:
    from navigation.behavior_tree import Selector
    from navigation.behaviors import (ManualControlBehavior, ObstacleAvoidanceBehavior,
                                       WallFollowingBehavior, RandomExplorationBehavior)
    BEHAVIOR_TREE_AVAILABLE = True
except ImportError:
    BEHAVIOR_TREE_AVAILABLE = False
    Selector = None

try:
    from scheduler.vision_task import VisionPerceptionTask, VisionTaskConfig
    VISION_TASK_AVAILABLE = True
except ImportError:
    VISION_TASK_AVAILABLE = False
    VisionPerceptionTask = None
    VisionTaskConfig = None

try:
    from metrics.metrics_collector import MetricsCollector
    METRICS_AVAILABLE = True
except ImportError:
    METRICS_AVAILABLE = False
    MetricsCollector = None


# ============================================================================
# Custom Widgets
# ============================================================================

def _estimate_contour_depth(bbox, frame_height):
    """
    Estimate distance using contour-based heuristics.

    Larger bbox + lower in frame = closer.
    Matches ObstacleDetector.estimate_distance() logic.
    """
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    area = width * height

    if area <= 0:
        return 0

    # Distance based on area (larger = closer)
    # area ~50000 = very close (~0.2m), area ~500 = far (~2m)
    area_factor = min(area / 50000, 1.0)

    # Position factor (bottom of frame = closer)
    y_center = (y1 + y2) / 2
    position_factor = y_center / frame_height

    # Combine factors: more area + lower position = closer
    combined = (area_factor * 0.7) + (position_factor * 0.3)

    # Convert to distance: combined 1.0 = 0.2m, combined 0.0 = 2.5m
    distance_m = 2.5 - (combined * 2.3)
    distance_m = max(0.1, min(distance_m, 3.0))

    return distance_m


def draw_overlays(frame, shared_state):
    """Draw detection overlays on frame (depth heatmap, threat boxes, ArUco markers)."""
    import cv2
    from vision.collision_predictor import ThreatLevel, THREAT_COLORS_BGR

    if frame is None or shared_state is None:
        return frame

    frame = frame.copy()  # Don't modify original
    h, w = frame.shape[:2]

    try:
        vision = shared_state.get_vision_result()

        # Step 1: Apply depth heatmap overlay (if available)
        if vision.depth_map is not None:
            try:
                # Blend depth heatmap with original frame
                alpha = 0.35  # Transparency (lower = more original image visible)
                if vision.depth_map.shape[:2] == frame.shape[:2]:
                    frame = cv2.addWeighted(frame, 1 - alpha, vision.depth_map, alpha, 0)
                else:
                    # Resize depth map if dimensions don't match
                    resized_depth = cv2.resize(vision.depth_map, (w, h))
                    frame = cv2.addWeighted(frame, 1 - alpha, resized_depth, alpha, 0)
            except Exception:
                pass  # Skip heatmap on error

        # Step 2: Draw collision predictions with threat-colored boxes
        if vision.collision_predictions:
            for pred in vision.collision_predictions:
                x1, y1, x2, y2 = pred.bbox
                color = THREAT_COLORS_BGR.get(pred.threat_level, (0, 0, 255))

                # Thickness varies by threat level
                thickness = 2
                if pred.threat_level == ThreatLevel.CAUTION:
                    thickness = 2
                elif pred.threat_level == ThreatLevel.DANGER:
                    thickness = 3
                elif pred.threat_level == ThreatLevel.CRITICAL:
                    thickness = 4

                # Draw bounding box with threat color
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

                # Draw label with distance and TTC
                label = pred.label_text
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                label_y = min(y2 + 18, h - 5)

                # Label background with threat color
                cv2.rectangle(frame, (x1, label_y - 15),
                             (x1 + label_size[0] + 6, label_y + 3), color, -1)
                # Text color: black for light colors, white for dark colors
                text_color = (0, 0, 0) if pred.threat_level in [ThreatLevel.SAFE, ThreatLevel.CAUTION] else (255, 255, 255)
                cv2.putText(frame, label, (x1 + 3, label_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)

        # Fallback: Draw basic boxes if no collision predictions
        elif vision.object_detections:
            for idx, det in enumerate(vision.object_detections):
                x1, y1, x2, y2 = det.bbox

                # Get depth estimate
                depth_m = 0
                if vision.depth_estimates and idx in vision.depth_estimates:
                    depth_info = vision.depth_estimates[idx]
                    if depth_info is not None:
                        if hasattr(depth_info, 'distance_m'):
                            depth_m = depth_info.distance_m
                        elif isinstance(depth_info, dict):
                            depth_m = depth_info.get('distance_m', 0) or depth_info.get('distance_cm', 0) / 100

                if depth_m <= 0:
                    depth_m = _estimate_contour_depth((x1, y1, x2, y2), h)

                # Simple distance-based coloring
                if depth_m < 0.5:
                    color = (0, 0, 255)  # Red - critical
                elif depth_m < 1.0:
                    color = (0, 165, 255)  # Orange - danger
                elif depth_m < 1.5:
                    color = (0, 255, 255)  # Yellow - caution
                else:
                    color = (0, 255, 0)  # Green - safe

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                depth_text = f"{depth_m:.2f}m"
                label_size, _ = cv2.getTextSize(depth_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                label_y = min(y2 + 18, h - 5)
                cv2.rectangle(frame, (x1, label_y - 15), (x1 + label_size[0] + 6, label_y + 3), color, -1)
                cv2.putText(frame, depth_text, (x1 + 3, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # Step 3: Draw ArUco markers (unchanged)
        if vision.aruco_markers:
            for marker in vision.aruco_markers:
                # Draw marker outline (green)
                if hasattr(marker, 'corners') and marker.corners is not None:
                    try:
                        corners = marker.corners.reshape(-1, 2).astype(int)
                        cv2.polylines(frame, [corners], True, (0, 255, 0), 3)
                    except Exception:
                        pass

                # Draw marker ID and distance
                cx, cy = int(marker.center[0]), int(marker.center[1])

                # ID label above marker
                label = f"ID:{marker.marker_id}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (cx - 25, cy - 35), (cx - 25 + label_size[0] + 6, cy - 15), (0, 255, 0), -1)
                cv2.putText(frame, label, (cx - 22, cy - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

                # Distance label below marker
                if marker.distance_estimate > 0:
                    dist_label = f"{marker.distance_estimate:.0f}cm"
                    cv2.rectangle(frame, (cx - 25, cy + 15), (cx - 25 + 60, cy + 35), (0, 255, 0), -1)
                    cv2.putText(frame, dist_label, (cx - 22, cy + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

    except Exception as e:
        # Draw error indicator
        cv2.putText(frame, f"Overlay err", (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

    return frame


class CameraWidgetBlock(Static):
    """Camera display widget using block characters."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.renderer = None
        self.camera = None
        self.shared_state = None

    def render(self) -> Text:
        if self.camera is None:
            return Text("[Camera not initialized]", style="red")

        frame, _ = self.camera.get_frame()
        if frame is None:
            count = getattr(self.camera, 'frame_count', 0)
            return Text(f"[Waiting for frame... count={count}]", style="yellow")

        if self.renderer is None:
            return Text("[Renderer not available]", style="red")

        # Draw overlays on frame
        frame = draw_overlays(frame, self.shared_state)

        if hasattr(self.renderer, 'render_rich'):
            return self.renderer.render_rich(frame)

        return Text("[Renderer error]", style="red")


class CameraWidgetKitty(Vertical):
    """Camera display widget using Kitty graphics protocol via textual-image."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.camera = None
        self.shared_state = None
        self._image_widget = None

    def compose(self) -> ComposeResult:
        if TEXTUAL_IMAGE_AVAILABLE:
            self._image_widget = TextualImage()
            yield self._image_widget
        else:
            yield Static("[textual-image not installed - run: pip install textual-image[textual]]")

    def update_frame(self, frame) -> None:
        """Update the displayed frame."""
        if not TEXTUAL_IMAGE_AVAILABLE or not PIL_AVAILABLE:
            return
        if self._image_widget is None:
            return
        if frame is None:
            return

        try:
            import cv2
            # Draw overlays on frame
            frame = draw_overlays(frame, self.shared_state)
            # Convert BGR (OpenCV) to RGB (PIL)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Convert to PIL Image
            pil_image = PILImage.fromarray(frame_rgb)
            # Update the textual-image widget
            self._image_widget.image = pil_image
        except Exception:
            pass


class CameraWidgetOff(Static):
    """Placeholder when camera display is off."""

    def render(self) -> Text:
        return Text("[Camera display off - press 'c' to enable]", style="dim")


class MetricsWidget(Static):
    """Metrics display widget."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.shared_state = None
        self.config = None

    def render(self) -> Table:
        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_column("Metric", style="dim")
        table.add_column("Value")

        if self.shared_state is None:
            table.add_row("Status", "[red]Not initialized[/red]")
            return table

        power_metrics = self.shared_state.get_power_metrics()
        vision_stats = self.shared_state.get_vision_stats()

        # CPU usage
        if PSUTIL_AVAILABLE:
            cpu = psutil.cpu_percent()
        else:
            cpu = power_metrics.cpu_usage_percent

        fps = power_metrics.frame_rate_actual
        proc_time = power_metrics.avg_frame_process_ms
        runtime = power_metrics.runtime_seconds
        misses = vision_stats.deadline_misses

        mins = int(runtime // 60)
        secs = int(runtime % 60)

        table.add_row("FPS", f"{fps:.1f}")
        table.add_row("CPU", f"{cpu:.0f}%")
        table.add_row("Process", f"{proc_time:.1f} ms")
        table.add_row("Misses", str(misses))
        table.add_row("Runtime", f"{mins}m {secs}s")

        if self.config:
            table.add_row("LED", f"{self.config.hardware.led_brightness}/255")

        return table


class NavigationWidget(Static):
    """Navigation status widget."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.navigator = None
        self.target_marker = 0

    def render(self) -> Table:
        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_column("Key", style="dim")
        table.add_column("Value")

        if self.navigator:
            try:
                status = self.navigator.get_status()
                state = status.get('state', 'idle').upper()

                # Color code states
                state_colors = {
                    'IDLE': 'dim',
                    'SEARCHING': 'blue',
                    'NAVIGATING': 'yellow',
                    'AVOIDING': 'red',
                    'REACHED': 'green bold'
                }
                state_color = state_colors.get(state, 'white')
                state_display = f"[{state_color}]{state}[/{state_color}]"

                phase = status.get('search_phase', 'wait').upper()
                target_visible = status.get('target_visible', False)
                distance = status.get('target_distance')
                coverage = status.get('exploration_coverage', 0) * 100
                heading = status.get('estimated_heading_deg', 0)

                table.add_row("State", state_display)
                table.add_row("Target", f"ID {self.target_marker}")
                table.add_row("Phase", phase)

                if target_visible:
                    table.add_row("Visible", "[green bold]FOUND![/green bold]")
                    if distance is not None:
                        table.add_row("Distance", f"{distance:.0f}cm")
                else:
                    table.add_row("Visible", "[red]No[/red]")
                    table.add_row("Distance", "--")

                table.add_row("Coverage", f"{coverage:.0f}%")
                table.add_row("Heading", f"{heading:.0f}°")

            except Exception:
                table.add_row("State", "[red]ERROR[/red]")
                table.add_row("Target", f"ID {self.target_marker}")
        else:
            table.add_row("State", "[dim]NO NAV[/dim]")
            table.add_row("Target", f"ID {self.target_marker}")

        return table


class SensorsWidget(Static):
    """Sensors status widget with IR and motor values."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.robot = None
        self.shared_state = None
        self.watchdog = None
        self.tui = None  # Reference to main TUI for motor values
        self.navigator = None  # Reference to navigator

    def render(self) -> Table:
        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_column("Sensor", style="dim")
        table.add_column("Status")

        # IR sensors
        if self.robot and hasattr(self.robot, 'get_ir_obstacles'):
            try:
                left, right = self.robot.get_ir_obstacles()
                left_status = "[red]BLOCKED[/red]" if left else "[green]CLEAR[/green]"
                right_status = "[red]BLOCKED[/red]" if right else "[green]CLEAR[/green]"
            except Exception:
                left_status = right_status = "[dim]N/A[/dim]"
        else:
            left_status = right_status = "[dim]N/A[/dim]"

        table.add_row("IR", f"L:{left_status} R:{right_status}")

        # Motor values - show actual L/R speeds
        if self.tui:
            left_pct = int(abs(self.tui.current_left) / 255 * 100)
            right_pct = int(abs(self.tui.current_right) / 255 * 100)
            table.add_row("Motors", f"L:{left_pct}% R:{right_pct}%")

            # Power multiplier
            if self.tui.power_multiplier > 1.0:
                table.add_row("Power", f"[yellow bold]BOOST {self.tui.power_multiplier:.0f}x[/yellow bold]")
            else:
                table.add_row("Power", "[dim]Normal 1x[/dim]")
        else:
            table.add_row("Motors", "[dim]N/A[/dim]")

        # Watchdog status
        if self.watchdog:
            if self.watchdog.is_triggered():
                table.add_row("Watchdog", "[red bold]TRIGGERED![/red bold]")
            else:
                remaining = self.watchdog.get_time_remaining()
                table.add_row("Watchdog", f"[green]OK[/green] ({remaining:.1f}s)")
        else:
            table.add_row("Watchdog", "[green]OK[/green]")

        return table


class ControlsWidget(Static):
    """Manual controls display widget."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._paused = True
        self._manual_mode = False
        self._last_key = ""

    def render(self) -> Text:
        text = Text()

        # Mode indicator
        if self._paused:
            text.append("  [PAUSED]\n\n", style="bold yellow")
        elif self._manual_mode:
            text.append("  [MANUAL]\n\n", style="bold green")
        else:
            text.append("  [AUTO]\n\n", style="bold blue")

        # Control keys
        w_style = "bold reverse" if self._last_key == 'w' else ""
        a_style = "bold reverse" if self._last_key == 'a' else ""
        s_style = "bold reverse" if self._last_key == 's' else ""
        d_style = "bold reverse" if self._last_key == 'd' else ""

        text.append("      [W] Forward\n", style=w_style)
        text.append("   [A]", style=a_style)
        text.append(" ← → ", style="dim")
        text.append("[D]\n", style=d_style)
        text.append("      [S] Back\n", style=s_style)
        text.append("      [X] ", style="")
        text.append("Stop", style="red")

        return text


class SchedulerWidget(Static):
    """Rate-Monotonic Scheduler metrics widget."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.scheduler = None
        self.shared_state = None

    def render(self) -> Table:
        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_column("Key", style="dim")
        table.add_column("Value")

        if self.scheduler:
            try:
                metrics = self.scheduler.get_metrics()
                util_pct = int(metrics.total_utilization * 100)
                bound_pct = int(metrics.utilization_bound * 100)

                # Progress bar for utilization
                filled = min(10, util_pct // 10)
                bar = "█" * filled + "░" * (10 - filled)
                bar_style = "green" if util_pct < 70 else ("yellow" if util_pct < 90 else "red")
                table.add_row("CPU", f"[{bar_style}]{bar}[/{bar_style}] {util_pct}%")
                table.add_row("Bound", f"{bound_pct}%")
                table.add_row("Hyperperiod", f"{metrics.hyperperiod:.0f}ms")

                sched_style = "green" if metrics.schedulable else "red"
                sched_text = "YES" if metrics.schedulable else "NO"
                table.add_row("Schedulable", f"[{sched_style}]{sched_text}[/{sched_style}]")
            except Exception:
                table.add_row("Status", "[yellow]Error reading[/yellow]")
        else:
            # Show expected RMS values (calculated from task periods)
            # U = sum(Ci/Pi) for typical execution times
            util_pct = 70  # Approximate
            bound_pct = 74  # Liu & Layland bound for 5 tasks
            bar = "███████░░░"
            table.add_row("CPU", f"[green]{bar}[/green] ~{util_pct}%")
            table.add_row("Bound", f"{bound_pct}%")
            table.add_row("Hyperperiod", "300ms")
            table.add_row("Schedulable", "[green]YES[/green]")

        return table


class TaskMetricsWidget(Static):
    """Per-task metrics table widget."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.scheduler = None
        self.shared_state = None

    def render(self) -> Table:
        table = Table(box=None, padding=(0, 0), expand=True)
        table.add_column("Task", style="cyan", width=8)
        table.add_column("Period", justify="right", width=6)
        table.add_column("Exec", justify="right", width=5)
        table.add_column("Miss", justify="right", width=4)
        table.add_column("RT", justify="right", width=6)

        if self.scheduler:
            try:
                metrics = self.scheduler.get_metrics()
                for task in metrics.tasks:
                    miss_style = "red" if task.missed_deadlines > 0 else "green"
                    table.add_row(
                        task.name[:8],
                        f"{task.period:.0f}",
                        str(task.executions),
                        f"[{miss_style}]{task.missed_deadlines}[/{miss_style}]",
                        f"{task.avg_response_time:.1f}"
                    )
            except Exception:
                table.add_row("[dim]Error[/dim]", "", "", "", "")
        else:
            # Show expected tasks without scheduler data
            # These match the RMS task configuration
            tasks = [
                ("Sensors", "10ms", "-", "[green]0[/green]", "-"),
                ("Motor", "20ms", "-", "[green]0[/green]", "-"),
                ("Behavior", "50ms", "-", "[green]0[/green]", "-"),
                ("Nav", "100ms", "-", "[green]0[/green]", "-"),
                ("Vision", "150ms", "-", "[green]0[/green]", "-"),
            ]
            for name, period, exec_count, misses, rt in tasks:
                table.add_row(name, period, exec_count, misses, rt)

        return table


class VisionStatsWidget(Static):
    """Enhanced detection confidence dashboard with threat levels and TTC."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.shared_state = None

    def render(self) -> Table:
        from vision.collision_predictor import ThreatLevel, THREAT_COLORS_RICH, get_overall_threat, get_min_ttc

        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_column("Key", style="dim", width=10)
        table.add_column("Value", width=18)

        if self.shared_state:
            try:
                stats = self.shared_state.get_vision_stats()
                result = self.shared_state.get_vision_result()
                power = self.shared_state.get_power_metrics()

                # Overall threat status (from collision predictions)
                if result.collision_predictions:
                    threat = get_overall_threat(result.collision_predictions)
                    threat_color = THREAT_COLORS_RICH.get(threat, "white")
                    table.add_row("Threat", f"[{threat_color} bold]{threat.value.upper()}[/{threat_color} bold]")
                else:
                    # Fallback to distance-based assessment
                    min_dist = self._get_min_distance(result)
                    if min_dist < 0.5:
                        table.add_row("Threat", "[red bold]CRITICAL[/red bold]")
                    elif min_dist < 1.0:
                        table.add_row("Threat", "[orange1 bold]DANGER[/orange1 bold]")
                    elif min_dist < 1.5:
                        table.add_row("Threat", "[yellow bold]CAUTION[/yellow bold]")
                    else:
                        table.add_row("Threat", "[green bold]SAFE[/green bold]")

                # Detection counts
                obj_count = len(result.object_detections) if result.object_detections else 0
                marker_count = len(result.aruco_markers) if result.aruco_markers else 0
                table.add_row("Detect", f"Obj:{obj_count} Mrk:{marker_count}")

                # Time-to-collision (if available)
                if result.collision_predictions:
                    min_ttc = get_min_ttc(result.collision_predictions)
                    if min_ttc is not None:
                        if min_ttc < 1.0:
                            ttc_style = "red bold"
                            ttc_text = "!!!"
                        elif min_ttc < 2.0:
                            ttc_style = "red"
                            ttc_text = f"{min_ttc:.1f}s"
                        elif min_ttc < 5.0:
                            ttc_style = "yellow"
                            ttc_text = f"{min_ttc:.1f}s"
                        else:
                            ttc_style = "green"
                            ttc_text = f"{min_ttc:.1f}s"
                        table.add_row("Min TTC", f"[{ttc_style}]{ttc_text}[/{ttc_style}]")
                    else:
                        table.add_row("Min TTC", "[dim]--[/dim]")

                # Top 3 detections with distance and confidence
                if result.collision_predictions:
                    for i, pred in enumerate(result.collision_predictions[:3]):
                        # Distance with threat color
                        dist_color = THREAT_COLORS_RICH.get(pred.threat_level, "white")

                        # Confidence bar (5 chars)
                        conf = pred.confidence
                        bar_filled = int(conf * 5)
                        conf_bar = "█" * bar_filled + "░" * (5 - bar_filled)

                        table.add_row(
                            f"#{i+1}",
                            f"[{dist_color}]{pred.distance_m:.1f}m[/{dist_color}] [{conf_bar}]"
                        )
                elif result.object_detections:
                    # Fallback without collision predictions
                    for i, det in enumerate(result.object_detections[:3]):
                        depth_m = self._get_detection_depth(result, i)
                        conf = det.confidence if hasattr(det, 'confidence') else 0.5

                        # Color based on distance
                        if depth_m < 0.5:
                            dist_color = "red"
                        elif depth_m < 1.0:
                            dist_color = "orange1"
                        elif depth_m < 1.5:
                            dist_color = "yellow"
                        else:
                            dist_color = "green"

                        bar_filled = int(conf * 5)
                        conf_bar = "█" * bar_filled + "░" * (5 - bar_filled)

                        table.add_row(
                            f"#{i+1}",
                            f"[{dist_color}]{depth_m:.1f}m[/{dist_color}] [{conf_bar}]"
                        )

                # Performance metrics (compact)
                table.add_row("FPS", f"{power.frame_rate_actual:.1f}")
                table.add_row("Time", f"{result.processing_time_ms:.0f}ms (avg:{stats.avg_processing_time_ms:.0f})")

            except Exception as e:
                table.add_row("Status", "[yellow]Error[/yellow]")
        else:
            table.add_row("Status", "[dim]Not initialized[/dim]")

        return table

    def _get_min_distance(self, result) -> float:
        """Get minimum distance from depth estimates."""
        min_dist = float('inf')
        if result.depth_estimates:
            for d in result.depth_estimates.values():
                if d and hasattr(d, 'distance_m'):
                    min_dist = min(min_dist, d.distance_m)
        return min_dist if min_dist != float('inf') else 3.0

    def _get_detection_depth(self, result, idx: int) -> float:
        """Get depth for a specific detection index."""
        if result.depth_estimates and idx in result.depth_estimates:
            d = result.depth_estimates[idx]
            if d and hasattr(d, 'distance_m'):
                return d.distance_m
        return 1.0  # Default


# ============================================================================
# Main Application
# ============================================================================

class RobotTUI(App):
    """Robot control TUI using Textual."""

    TITLE = "Robot Control TUI"

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("space", "toggle_pause", "Pause"),
        Binding("m", "toggle_manual", "Manual"),
        Binding("b", "toggle_autonomous", "Auto"),
        Binding("c", "cycle_camera", "Camera"),
        Binding("p", "cycle_profile", "Profile"),
        Binding("n", "start_navigation", "Nav"),
        Binding("N", "stop_navigation", "Stop Nav", show=False),
        Binding("w", "move('forward')", "Forward", show=False),
        Binding("s", "move('back')", "Back", show=False),
        Binding("a", "move('left')", "Left", show=False),
        Binding("d", "move('right')", "Right", show=False),
        Binding("x", "move('stop')", "Stop", show=False),
        Binding("up", "camera_up", "Cam Up", show=False),
        Binding("down", "camera_down", "Cam Down", show=False),
        Binding("left", "camera_left", "Cam Left", show=False),
        Binding("right", "camera_right", "Cam Right", show=False),
        Binding("r", "center_camera", "Center"),
        Binding("g", "toggle_power", "Power"),
        Binding("plus", "next_target", "+Target", show=False),
        Binding("minus", "prev_target", "-Target", show=False),
        Binding("equal", "next_target", "+Target", show=False),  # = key (shift+= for +)
        Binding("underscore", "prev_target", "-Target", show=False),  # - key
    ]

    CSS = """
    #main {
        height: 1fr;
    }

    #left-panel {
        width: 1fr;
        min-width: 28;
    }

    #center-panel {
        width: 2fr;
        min-width: 40;
    }

    #right-panel {
        width: 1fr;
        min-width: 28;
    }

    #camera {
        height: 1fr;
        border: solid green;
        border-title-color: green;
        border-title-align: center;
    }

    #camera-display {
        height: 1fr;
        width: 1fr;
    }

    #metrics {
        height: 10;
        border: solid blue;
        border-title-color: blue;
    }

    #scheduler {
        height: 7;
        border: solid cyan;
        border-title-color: cyan;
    }

    #task-metrics {
        height: 12;
        border: solid blue;
        border-title-color: blue;
    }

    #sensors {
        height: 8;
        border: solid magenta;
        border-title-color: magenta;
    }

    #controls {
        height: 1fr;
        border: solid red;
        border-title-color: red;
    }

    #navigation {
        height: 11;
        border: solid green;
        border-title-color: green;
    }

    #vision-stats {
        height: 14;
        border: solid yellow;
        border-title-color: yellow;
    }
    """

    def __init__(
        self,
        profile: PowerProfile = PowerProfile.BALANCED,
        target_marker: int = 0,
        camera_mode: str = "block",
        mock_hardware: bool = False,
    ):
        super().__init__()
        self.config = get_config(profile)
        self.target_marker = target_marker
        self.camera_mode = camera_mode
        self.mock_hardware = mock_hardware

        self.shared_state = SharedState()
        self._paused = True
        self._manual_mode = False
        self.autonomous_mode = False

        # Hardware components
        self.robot: Optional[Robot] = None
        self.camera: Optional[HeadlessCamera] = None
        self.navigator: Optional[AutonomousNavigator] = None
        self.scheduler: Optional[RMScheduler] = None
        self.renderer = None

        # Watchdog (2 second timeout)
        self.watchdog = None

        # Behavior tree
        self.behavior_tree = None
        self.current_behavior = "None"
        self.pressed_keys = set()
        self._key_timestamps = {}

        # Vision processing thread
        self._vision_thread = None
        self._vision_running = False
        self._vision_queue = queue.Queue(maxsize=1)
        self.vision_task = None

        # Camera pan/tilt
        self.camera_pan = 23
        self.camera_tilt = 130

        # Smooth acceleration
        self.target_left = 0
        self.target_right = 0
        self.current_left = 0
        self.current_right = 0
        self.acceleration_rate = 10

        # Motor power multiplier (1.0 = normal, 2.0 = boost)
        self.power_multiplier = 1.0

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal(id="main"):
            with Vertical(id="left-panel"):
                scheduler = SchedulerWidget(id="scheduler")
                scheduler.border_title = "RMS Scheduler"
                yield scheduler

                task_metrics = TaskMetricsWidget(id="task-metrics")
                task_metrics.border_title = "Task Metrics"
                yield task_metrics

                sensors = SensorsWidget(id="sensors")
                sensors.border_title = "Sensors"
                yield sensors

                controls = ControlsWidget(id="controls")
                controls.border_title = "Controls"
                yield controls

            with Vertical(id="center-panel"):
                # Camera widget placeholder - will be populated in on_mount
                camera_container = Vertical(id="camera")
                camera_container.border_title = "Camera Feed"
                yield camera_container

                metrics = MetricsWidget(id="metrics")
                metrics.border_title = "System Metrics"
                yield metrics

            with Vertical(id="right-panel"):
                navigation = NavigationWidget(id="navigation")
                navigation.border_title = "Navigation"
                yield navigation

                vision_stats = VisionStatsWidget(id="vision-stats")
                vision_stats.border_title = "Collision Detection"
                yield vision_stats
        yield Footer()

    async def on_mount(self) -> None:
        """Initialize hardware and start update loops."""
        # Initialize metrics collector
        if METRICS_AVAILABLE:
            self.metrics_collector = MetricsCollector()
        else:
            self.metrics_collector = None

        # Initialize renderer
        self._init_renderer()

        # Initialize watchdog
        self._init_watchdog()

        # Initialize hardware
        self._init_hardware()
        self._init_camera()
        self._init_navigator()

        # Initialize behavior tree
        self._setup_behavior_tree()

        # Initialize and start RMS scheduler (includes vision thread)
        self._init_scheduler()

        # Mount the appropriate camera widget
        await self._mount_camera_widget()

        metrics_widget = self.query_one("#metrics", MetricsWidget)
        metrics_widget.shared_state = self.shared_state
        metrics_widget.config = self.config

        scheduler_widget = self.query_one("#scheduler", SchedulerWidget)
        scheduler_widget.scheduler = self.scheduler

        task_metrics_widget = self.query_one("#task-metrics", TaskMetricsWidget)
        task_metrics_widget.scheduler = self.scheduler

        vision_stats_widget = self.query_one("#vision-stats", VisionStatsWidget)
        vision_stats_widget.shared_state = self.shared_state

        nav_widget = self.query_one("#navigation", NavigationWidget)
        nav_widget.navigator = self.navigator
        nav_widget.target_marker = self.target_marker

        sensors_widget = self.query_one("#sensors", SensorsWidget)
        sensors_widget.robot = self.robot
        sensors_widget.shared_state = self.shared_state
        sensors_widget.watchdog = self.watchdog
        sensors_widget.tui = self
        sensors_widget.navigator = self.navigator

        controls_widget = self.query_one("#controls", ControlsWidget)
        controls_widget._paused = self._paused
        controls_widget._manual_mode = self._manual_mode

        # Start update timers
        self.set_interval(0.1, self._refresh_camera)  # 10 FPS camera
        self.set_interval(0.5, self._refresh_status)  # 2 FPS status
        self.set_interval(0.05, self._check_manual_keys)  # 20 FPS key release check

    def _init_renderer(self):
        """Initialize camera renderer."""
        if self.camera_mode == "off":
            self.renderer = get_best_renderer("off")
        else:
            # Use console size for dynamic sizing
            self.renderer = get_best_renderer("block", console_width=self.size.width)

    def _init_watchdog(self):
        """Initialize watchdog timer."""
        if WATCHDOG_AVAILABLE:
            self.watchdog = Watchdog(timeout=2.0, callback=self._watchdog_triggered)

    def _watchdog_triggered(self):
        """Emergency stop callback when watchdog times out."""
        if self.robot:
            self.robot.stop()
        self.notify("⚠ WATCHDOG TRIGGERED - EMERGENCY STOP!", severity="error")

    def _vision_watchdog_triggered(self):
        """Callback when vision task fails repeatedly."""
        pass  # Silently ignore vision task failures

    def _setup_behavior_tree(self):
        """Initialize behavior tree with priority-based behaviors."""
        if not BEHAVIOR_TREE_AVAILABLE:
            return

        manual_control = ManualControlBehavior(
            get_pressed_keys_fn=lambda: self.pressed_keys
        )

        obstacle_avoidance = ObstacleAvoidanceBehavior(
            get_ir_fn=lambda: self.robot.get_ir_obstacles() if self.robot else (False, False),
            set_motors_fn=self._set_motors_direct
        )

        wall_following = WallFollowingBehavior(
            get_ir_fn=lambda: self.robot.get_ir_obstacles() if self.robot else (False, False),
            set_motors_fn=self._set_motors_direct,
            base_speed=50
        )

        random_exploration = RandomExplorationBehavior(
            get_ir_fn=lambda: self.robot.get_ir_obstacles() if self.robot else (False, False),
            set_motors_fn=self._set_motors_direct,
            forward_speed=50
        )

        # Priority: Manual > Obstacle > Wall > Random
        self.behavior_tree = Selector("RootSelector", [
            manual_control,
            obstacle_avoidance,
            wall_following,
            random_exploration
        ])

    def _set_motors_direct(self, left: int, right: int):
        """Direct motor control for behavior tree."""
        self.current_left = left
        self.current_right = right
        if self.robot:
            self.robot.set_speed(left, right)

    def _get_camera_frame(self):
        """Get frame for vision processing."""
        if self.camera:
            frame, _ = self.camera.get_frame()
            if frame is not None:
                self.shared_state.update_frame(frame)
            return frame
        return None

    def _trigger_vision_processing(self):
        """Scheduler callback - queue frame for async processing."""
        if self.camera:
            frame, ts = self.camera.get_frame()
            if frame is not None:
                try:
                    self._vision_queue.put_nowait((frame, ts))
                except queue.Full:
                    pass  # Skip if worker busy

    def _vision_worker(self):
        """Background thread for vision processing."""
        while self._vision_running:
            try:
                frame, timestamp = self._vision_queue.get(timeout=0.5)
                if frame is None:
                    continue
                if self.vision_task:
                    self.vision_task._queued_frame = frame
                    self.vision_task.execute()
                    self.vision_task._queued_frame = None
            except queue.Empty:
                continue
            except Exception:
                pass

    def _adjust_camera(self, delta_pan: int, delta_tilt: int):
        """Adjust camera position."""
        self.camera_pan = max(0, min(180, self.camera_pan + delta_pan))
        self.camera_tilt = max(0, min(180, self.camera_tilt + delta_tilt))
        if self.robot and hasattr(self.robot, 'set_camera_angle'):
            self.robot.set_camera_angle(self.camera_pan, self.camera_tilt)

    def _init_hardware(self):
        """Initialize robot hardware."""
        if not self.mock_hardware and ROBOT_AVAILABLE:
            try:
                self.robot = Robot()
                self.robot.set_led_brightness(self.config.hardware.led_brightness)
            except Exception as e:
                self.notify(f"Robot init failed: {e}", severity="error")
        else:
            self.notify("Running in mock mode", severity="warning")

    def _init_camera(self):
        """Initialize camera."""
        width = self.config.vision.resolution_width
        height = self.config.vision.resolution_height
        fps = self.config.vision.frame_rate_hz

        if self.mock_hardware:
            self.camera = MockCamera(width=width, height=height, target_fps=fps)
        else:
            self.camera = HeadlessCamera(width=width, height=height, target_fps=fps)

        self.camera.start()

    def _init_navigator(self):
        """Initialize autonomous navigator."""
        if not NAVIGATOR_AVAILABLE or self.robot is None:
            return

        self.navigator = AutonomousNavigator(
            robot=self.robot,
            shared_state=self.shared_state,
            target_marker_id=self.target_marker,
            frame_width=self.config.vision.resolution_width,
            navigation_speed=self.config.hardware.navigation_speed,
            search_speed=self.config.hardware.search_speed,
            random_walk_speed=self.config.hardware.random_walk_speed,
            on_state_change=self._on_navigation_state_change,
        )

    def _init_scheduler(self):
        """Initialize the Rate-Monotonic Scheduler with real-time tasks."""
        try:
            from scheduler.rms import RMScheduler
        except ImportError:
            self.notify("RMScheduler not available", severity="warning")
            return

        self.scheduler = RMScheduler()

        # Task: Sensor reading (highest priority - shortest period)
        def sensor_task():
            if self.robot:
                try:
                    self.robot.get_ir_obstacles()
                except Exception:
                    pass

        self.scheduler.add_task(
            name="Sensors",
            period=10,  # 10ms = 100Hz
            wcet=2,
            callback=sensor_task
        )

        # Task: Motor control with watchdog
        def motor_task():
            # Pet the watchdog
            if self.watchdog:
                self.watchdog.pet()
                if self.watchdog.check():
                    return  # Watchdog triggered

            # Smooth acceleration
            if self.current_left < self.target_left:
                self.current_left = min(self.current_left + self.acceleration_rate, self.target_left)
            elif self.current_left > self.target_left:
                self.current_left = max(self.current_left - self.acceleration_rate, self.target_left)

            if self.current_right < self.target_right:
                self.current_right = min(self.current_right + self.acceleration_rate, self.target_right)
            elif self.current_right > self.target_right:
                self.current_right = max(self.current_right - self.acceleration_rate, self.target_right)

            # Propagate motor speeds to vision task for accurate TTC calculation
            if self.vision_task:
                self.vision_task.update_motor_speeds(
                    int(self.current_left),
                    int(self.current_right)
                )

        self.scheduler.add_task(
            name="Motor",
            period=20,  # 20ms = 50Hz
            wcet=3,
            callback=motor_task
        )

        # Task: Behavior tree tick
        def behavior_task():
            if self._paused:
                return

            # If in autonomous mode, run behavior tree
            if self.autonomous_mode and not self._manual_mode:
                # Don't run behavior tree if navigator is active
                if self.navigator and self.navigator.is_running():
                    return
                if self.behavior_tree:
                    try:
                        self.behavior_tree.tick()
                        # Track active behavior
                        for child in self.behavior_tree.children:
                            if child.status.value == 1:  # SUCCESS
                                self.current_behavior = child.name
                                break
                    except Exception:
                        pass

        self.scheduler.add_task(
            name="Behavior",
            period=50,  # 50ms = 20Hz
            wcet=10,
            callback=behavior_task
        )

        # Task: Navigation planning
        def navigation_task():
            if not self._paused and self.navigator and self.navigator.is_running():
                try:
                    self.navigator.tick()
                except Exception:
                    pass

        self.scheduler.add_task(
            name="Navigation",
            period=100,  # 100ms = 10Hz
            wcet=15,
            callback=navigation_task
        )

        # Task: Vision processing - lightweight trigger
        # Create VisionTaskConfig and VisionPerceptionTask if available
        if VISION_TASK_AVAILABLE:
            vision_config = VisionTaskConfig(
                period_ms=150.0,
                wcet_ms=50.0,
                deadline_ms=150.0,
                object_confidence_threshold=0.3,
                aruco_marker_size_cm=10.0,
                enable_object_detection=True,
                enable_aruco_detection=True,
                enable_depth_estimation=True,
                enable_depth_map=False,
                max_consecutive_failures=3
            )

            self.vision_task = VisionPerceptionTask(
                config=vision_config,
                shared_state=self.shared_state,
                get_frame_callback=self._get_camera_frame,
                watchdog_callback=self._vision_watchdog_triggered
            )

            # Start vision worker thread
            self._vision_running = True
            self._vision_thread = threading.Thread(target=self._vision_worker, daemon=True)
            self._vision_thread.start()

            self.scheduler.add_task(
                name="Vision",
                period=150,  # 150ms = ~7Hz
                wcet=1,  # Trigger is fast - just queues frame
                callback=self._trigger_vision_processing
            )
        else:
            # Fallback: empty vision task
            self.scheduler.add_task(
                name="Vision",
                period=150,
                wcet=50,
                callback=lambda: None
            )

        # Start the scheduler
        self.scheduler.start()

    async def _mount_camera_widget(self):
        """Mount the appropriate camera widget based on current mode."""
        camera_container = self.query_one("#camera", Vertical)

        # Remove any existing camera widget (must await)
        await camera_container.remove_children()

        # Mount appropriate widget
        if self.camera_mode == "kitty":
            if TEXTUAL_IMAGE_AVAILABLE:
                widget = CameraWidgetKitty(id="camera-display")
                widget.camera = self.camera
                widget.shared_state = self.shared_state
                await camera_container.mount(widget)
            else:
                # Fallback to block mode if textual-image not installed
                self.notify("textual-image not installed, using block mode", severity="warning")
                self.camera_mode = "block"
                self.renderer = get_best_renderer("block", console_width=self.size.width)
                widget = CameraWidgetBlock(id="camera-display")
                widget.camera = self.camera
                widget.renderer = self.renderer
                widget.shared_state = self.shared_state
                await camera_container.mount(widget)
        elif self.camera_mode == "block":
            widget = CameraWidgetBlock(id="camera-display")
            widget.camera = self.camera
            widget.renderer = self.renderer
            widget.shared_state = self.shared_state
            await camera_container.mount(widget)
        else:  # off
            widget = CameraWidgetOff(id="camera-display")
            await camera_container.mount(widget)

    def _refresh_camera(self) -> None:
        """Refresh camera widget."""
        # Update frame in shared state
        frame = None
        if self.camera:
            frame, ts = self.camera.get_frame()
            if frame is not None:
                self.shared_state.update_frame(frame, ts)

        # Refresh camera display
        try:
            if self.camera_mode == "kitty":
                widget = self.query_one("#camera-display", CameraWidgetKitty)
                if frame is not None:
                    widget.update_frame(frame)
            elif self.camera_mode == "block":
                widget = self.query_one("#camera-display", CameraWidgetBlock)
                widget.refresh()
        except Exception:
            pass  # Widget might not be mounted yet

    def _refresh_status(self) -> None:
        """Refresh status widgets."""
        # Get vision stats for processing time
        vision_stats = self.shared_state.get_vision_stats()

        # Calculate motor duty cycle (0-255 -> 0.0-1.0)
        max_speed = 255
        left_duty = abs(self.current_left) / max_speed
        right_duty = abs(self.current_right) / max_speed
        avg_duty = (left_duty + right_duty) / 2

        # Update power metrics with all values to trigger FPS/runtime updates
        if PSUTIL_AVAILABLE:
            self.shared_state.update_power_metrics(
                cpu_usage=psutil.cpu_percent(),
                processing_time_ms=vision_stats.avg_processing_time_ms,
                motor_duty_cycle=avg_duty
            )
        else:
            self.shared_state.update_power_metrics(
                processing_time_ms=vision_stats.avg_processing_time_ms,
                motor_duty_cycle=avg_duty
            )

        self.query_one("#metrics", MetricsWidget).refresh()
        self.query_one("#scheduler", SchedulerWidget).refresh()
        self.query_one("#task-metrics", TaskMetricsWidget).refresh()
        self.query_one("#vision-stats", VisionStatsWidget).refresh()
        self.query_one("#navigation", NavigationWidget).refresh()
        self.query_one("#sensors", SensorsWidget).refresh()

    def _update_controls_widget(self, last_key: str = ""):
        """Update the controls widget state."""
        controls = self.query_one("#controls", ControlsWidget)
        controls._paused = self._paused
        controls._manual_mode = self._manual_mode
        controls._last_key = last_key
        controls.refresh()

    # ========================================================================
    # Actions
    # ========================================================================

    def action_toggle_pause(self) -> None:
        """Toggle pause state."""
        self._paused = not self._paused
        if self._paused:
            # Stopping - stop robot and navigator
            if self.robot:
                self.robot.stop()
            if self.navigator:
                self.navigator.stop()
        else:
            # Resuming - start navigator if in auto mode
            if not self._manual_mode and self.navigator:
                self.navigator.start()
        self._update_controls_widget()
        self.notify("Paused" if self._paused else "Running")

    def action_toggle_manual(self) -> None:
        """Toggle manual control mode."""
        self._manual_mode = not self._manual_mode
        if self._manual_mode:
            # Entering manual mode - stop navigator
            if self.robot:
                self.robot.stop()
            if self.navigator:
                self.navigator.stop()
        else:
            # Entering auto mode - start navigator if not paused
            if not self._paused and self.navigator:
                self.navigator.start()
        self._update_controls_widget()
        self.notify("Manual mode" if self._manual_mode else "Auto mode")

    async def action_cycle_camera(self) -> None:
        """Cycle camera display mode."""
        modes = ["block", "kitty", "off"]
        idx = modes.index(self.camera_mode) if self.camera_mode in modes else 0
        self.camera_mode = modes[(idx + 1) % len(modes)]

        # Reinitialize renderer for block mode
        if self.camera_mode == "block":
            self.renderer = get_best_renderer("block", console_width=self.size.width)

        # Remount the camera widget
        await self._mount_camera_widget()
        self.notify(f"Camera: {self.camera_mode}")

    def action_cycle_profile(self) -> None:
        """Cycle power profile."""
        profiles = list(PowerProfile)
        idx = profiles.index(self.config.profile)
        new_profile = profiles[(idx + 1) % len(profiles)]
        self.config = get_config(new_profile)

        # Apply to hardware
        if self.robot:
            self.robot.set_led_brightness(self.config.hardware.led_brightness)

        # Update metrics widget
        metrics = self.query_one("#metrics", MetricsWidget)
        metrics.config = self.config

        self.notify(f"Profile: {new_profile.value}")

    def action_toggle_power(self) -> None:
        """Toggle motor power between normal and boost."""
        if self.power_multiplier == 1.0:
            self.power_multiplier = 2.0
            self.notify("Power: BOOST (2x)")
        else:
            self.power_multiplier = 1.0
            self.notify("Power: Normal (1x)")

        # Update navigator speeds if running
        if self.navigator:
            base_nav = self.config.hardware.navigation_speed
            base_search = self.config.hardware.search_speed
            base_walk = self.config.hardware.random_walk_speed
            self.navigator.navigation_speed = int(base_nav * self.power_multiplier)
            self.navigator.search_speed = int(base_search * self.power_multiplier)
            self.navigator.random_walk_speed = int(base_walk * self.power_multiplier)

    def action_move(self, direction: str) -> None:
        """Handle WASD movement with combined key support."""
        if not self._manual_mode or self._paused:
            return

        if not self.robot:
            return

        import time
        now = time.time()

        # Map directions to keys
        key_map = {"forward": "w", "back": "s", "left": "a", "right": "d"}

        if direction == "stop":
            self.pressed_keys.clear()
            self._key_timestamps.clear()
            self.robot.stop()
        elif direction in key_map:
            key = key_map[direction]
            self.pressed_keys.add(key)
            if not hasattr(self, '_key_timestamps'):
                self._key_timestamps = {}
            self._key_timestamps[key] = now

        self._update_manual_motors()
        self._update_controls_widget()

    def _update_manual_motors(self) -> None:
        """Update motors based on currently held WASD keys."""
        if not self._manual_mode or self._paused or not self.robot:
            return

        speed = int(self.config.hardware.navigation_speed * self.power_multiplier)

        # Calculate left/right motor values from held keys
        left = right = 0

        if "w" in self.pressed_keys:
            left += speed
            right += speed
        if "s" in self.pressed_keys:
            left -= speed
            right -= speed
        if "a" in self.pressed_keys:
            left -= speed
            right += speed
        if "d" in self.pressed_keys:
            left += speed
            right -= speed

        # Clamp values to valid range
        left = max(-100, min(100, left))
        right = max(-100, min(100, right))

        if left == 0 and right == 0:
            self.robot.stop()
        else:
            self.robot.set_speed(left, right)

    def _check_manual_keys(self) -> None:
        """Periodically check for stale keys and update motors accordingly."""
        if not self._manual_mode or not self.robot:
            return

        import time
        now = time.time()

        # Clear stale keys (not pressed recently)
        if self._key_timestamps:
            stale_keys = [k for k, t in self._key_timestamps.items() if now - t > 0.15]
            if stale_keys:
                for k in stale_keys:
                    self.pressed_keys.discard(k)
                    del self._key_timestamps[k]
                # Update motors with remaining keys (or stop if none)
                self._update_manual_motors()

    def action_toggle_autonomous(self) -> None:
        """Toggle autonomous/behavior tree mode."""
        self.autonomous_mode = not self.autonomous_mode
        if self.autonomous_mode:
            if self.behavior_tree:
                self.behavior_tree.reset()
            if self.watchdog:
                self.watchdog.reset()
            self.notify("Autonomous mode ON")
        else:
            if self.robot:
                self.robot.stop()
            self.notify("Autonomous mode OFF")
        self._update_controls_widget()

    def action_start_navigation(self) -> None:
        """Start autonomous navigation."""
        if self.navigator:
            self.navigator.start()
            self.notify(f"Navigating to marker {self.target_marker}")

    def action_stop_navigation(self) -> None:
        """Stop autonomous navigation."""
        if self.navigator:
            self.navigator.stop()
        if self.robot:
            self.robot.stop()
        self.notify("Navigation stopped")

    def _on_navigation_state_change(self, state) -> None:
        """Handle navigation state changes."""
        from navigation.autonomous_navigator import NavigationState
        if state == NavigationState.REACHED:
            # Stop all movement
            if self.robot:
                self.robot.stop()
            self.target_left = 0
            self.target_right = 0
            self.current_left = 0
            self.current_right = 0
            # Show success message on TUI
            self.notify("TARGET REACHED! Robot within 50cm of marker.", severity="information")

    def action_next_target(self) -> None:
        """Increment target marker ID."""
        self.target_marker = min(49, self.target_marker + 1)
        if self.navigator:
            self.navigator.set_target_marker(self.target_marker)
        # Update navigation widget
        try:
            nav_widget = self.query_one("#navigation", NavigationWidget)
            nav_widget.target_marker = self.target_marker
        except Exception:
            pass
        self.notify(f"Target: {self.target_marker}")

    def action_prev_target(self) -> None:
        """Decrement target marker ID."""
        self.target_marker = max(0, self.target_marker - 1)
        if self.navigator:
            self.navigator.set_target_marker(self.target_marker)
        # Update navigation widget
        try:
            nav_widget = self.query_one("#navigation", NavigationWidget)
            nav_widget.target_marker = self.target_marker
        except Exception:
            pass
        self.notify(f"Target: {self.target_marker}")

    def action_camera_up(self) -> None:
        """Tilt camera up."""
        self._adjust_camera(0, 5)

    def action_camera_down(self) -> None:
        """Tilt camera down."""
        self._adjust_camera(0, -5)

    def action_camera_left(self) -> None:
        """Pan camera left."""
        self._adjust_camera(-5, 0)

    def action_camera_right(self) -> None:
        """Pan camera right."""
        self._adjust_camera(5, 0)

    def action_center_camera(self) -> None:
        """Center camera to default position."""
        self.camera_pan = 23
        self.camera_tilt = 130
        if self.robot and hasattr(self.robot, 'set_camera_angle'):
            self.robot.set_camera_angle(27, 123)
        self.notify("Camera centered")

    def on_unmount(self) -> None:
        """Cleanup on exit."""
        # Export metrics to JSON before shutdown
        if hasattr(self, 'metrics_collector') and self.metrics_collector is not None:
            vision_task = getattr(self, 'vision_task', None)
            success = self.metrics_collector.export_to_json(
                filepath="metrics_output.json",
                scheduler=getattr(self, 'scheduler', None),
                watchdog=getattr(self, 'watchdog', None),
                shared_state=getattr(self, 'shared_state', None),
                navigator=getattr(self, 'navigator', None),
                vision_task=vision_task
            )
            if success:
                print("Metrics exported to metrics_output.json")

        # Stop vision worker thread
        self._vision_running = False
        if self._vision_thread and self._vision_thread.is_alive():
            self._vision_thread.join(timeout=1.0)

        if self.scheduler:
            self.scheduler.stop()
        if self.navigator:
            self.navigator.stop()
        if self.camera:
            self.camera.stop()
        if self.robot:
            self.robot.stop()
            self.robot.leds_off()


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Robot TUI Control Interface")
    parser.add_argument(
        "--profile", "-p",
        choices=["performance", "balanced", "power_saver"],
        default="balanced",
        help="Power profile to use"
    )
    parser.add_argument(
        "--target-marker", "-t",
        type=int,
        default=0,
        help="Target ArUco marker ID"
    )
    parser.add_argument(
        "--camera-mode", "-c",
        choices=["block", "kitty", "off"],
        default="kitty",
        help="Camera display mode (kitty uses terminal graphics protocol)"
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use mock hardware for testing"
    )

    args = parser.parse_args()

    profile = PowerProfile(args.profile)

    app = RobotTUI(
        profile=profile,
        target_marker=args.target_marker,
        camera_mode=args.camera_mode,
        mock_hardware=args.mock,
    )

    app.run()


if __name__ == "__main__":
    main()
