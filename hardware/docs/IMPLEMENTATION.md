# Implementation Documentation

## CS1651 Final Project: Autonomous Robot Navigation System

This document describes the implementation of an autonomous robot navigation system for the AlphaBot2 platform (Raspberry Pi 4 + Pi Camera V2).

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Directory Structure](#directory-structure)
3. [Core Components](#core-components)
4. [Vision Pipeline](#vision-pipeline)
5. [Real-Time Scheduling](#real-time-scheduling)
6. [Navigation & Autonomy](#navigation--autonomy)
7. [Hardware Control](#hardware-control)
8. [Safety Systems](#safety-systems)
9. [System Data Flow](#system-data-flow)
10. [Key Design Patterns](#key-design-patterns)

---

## Project Overview

### System Architecture

The system combines four key subsystems:

- **Real-Time Scheduling**: Rate-Monotonic Scheduler (RMS) managing 5 concurrent tasks
- **Computer Vision**: ArUco marker detection, contour-based obstacle detection, monocular depth estimation
- **Behavior Tree**: Hierarchical decision-making for autonomous navigation
- **Safety Monitoring**: Watchdog timer with graceful degradation to IR-only navigation

### Hardware Platform

| Component | Specification |
|-----------|---------------|
| Computer | Raspberry Pi 4 |
| Camera | Pi Camera V2 (configurable 320x240 to 640x480) |
| Motors | 2x DC motors (differential drive) |
| Servos | Pan/Tilt via PCA9685 PWM controller |
| IR Sensors | 2x binary obstacle detectors (GPIO 16, 19) |
| LEDs | 4x WS2812 NeoPixels (status indication) |

---

## Directory Structure

```
src/
├── main.py                    # TUI application entry point
├── config.py                  # Power profile configuration
├── shared_state.py            # Thread-safe inter-task communication
├── camera_headless.py         # Camera capture without Qt dependencies
│
├── control/
│   ├── __init__.py
│   └── robot.py               # AlphaBot2 hardware control wrapper
│
├── vision/
│   ├── __init__.py
│   ├── aruco_detector.py      # ArUco marker detection for waypoints
│   ├── obstacle_detector.py   # Contour-based obstacle detection
│   └── depth_estimator.py     # Monocular depth estimation
│
├── navigation/
│   ├── __init__.py
│   ├── autonomous_navigator.py # Main navigation state machine
│   ├── behavior_tree.py       # Hierarchical decision-making engine
│   ├── behaviors.py           # Individual behavior implementations
│   ├── visual_behaviors.py    # Vision-based behaviors
│   ├── potential_fields.py    # Vector field navigation
│   └── logs/                  # Runtime logs
│
├── scheduler/
│   ├── __init__.py
│   ├── rms.py                 # Rate-Monotonic Scheduler
│   ├── wcet_analyzer.py       # WCET analysis tools
│   └── vision_task.py         # Vision processing task
│
├── safety/
│   ├── __init__.py
│   └── watchdog.py            # Safety monitor with fallback modes
│
├── tui/
│   ├── __init__.py
│   └── camera_renderer.py     # Terminal camera rendering
│
└── utils/
    ├── __init__.py
    ├── debug_logger.py        # Logging utilities
    └── debug_visualizer.py    # Debug visualization tools
```

---

## Core Components

### Main TUI (`main.py`)

The `RobotTUI` class implements a terminal-based interface using the Textual framework.

**Key Responsibilities:**
- Display camera feed (block/Kitty graphics modes), metrics, navigation status
- Hardware initialization (robot, camera, sensors)
- Manual WASD control and autonomous navigation modes
- Real-time scheduling of 5 concurrent tasks
- Async vision processing via background worker thread
- Safety watchdog (2-second timeout) with emergency stop

**Key Methods:**

| Method | Purpose |
|--------|---------|
| `on_mount()` | Initialize all hardware and start scheduler |
| `_init_scheduler()` | Create 5 real-time tasks (Sensors, Motor, Behavior, Navigation, Vision) |
| `_vision_worker()` | Background thread for async vision processing |
| `action_*()` | Keyboard command handlers (move, toggle mode, cycle profile) |

### Configuration (`config.py`)

Three power profiles with hardware and vision settings:

```python
PowerProfile.PERFORMANCE  # 10Hz @ 640x480, Full LED brightness, Max speeds
PowerProfile.BALANCED     # 5Hz @ 320x240, Adaptive framerate, Medium LED
PowerProfile.POWER_SAVER  # 3Hz @ 320x240, Servo idle disable, Low LED
```

**Key Classes:**

| Class | Purpose |
|-------|---------|
| `PowerProfile` | Enum: PERFORMANCE, BALANCED, POWER_SAVER |
| `VisionConfig` | Camera resolution, frame rate, detection settings |
| `HardwareConfig` | LED brightness, motor speeds, servo control |

### Shared State (`shared_state.py`)

Thread-safe centralized state for inter-task communication.

**Key Data Classes:**

```python
@dataclass
class VisionResult:
    detected_objects: List[Detection]
    markers: List[MarkerDetection]
    depth_estimates: List[DepthEstimate]
    processing_time_ms: float

@dataclass
class PerformanceStats:
    total_executions: int
    deadline_met_count: int
    deadline_miss_count: int
    wcet_ms: float
    average_exec_time_ms: float

@dataclass
class SharedState:
    vision_result: Optional[VisionResult]
    vision_stats: PerformanceStats
    power_metrics: PowerMetrics
    # Thread-safe access via locks
```

---

## Vision Pipeline

### ArUco Marker Detection (`vision/aruco_detector.py`)

Detects 10cm ArUco markers (IDs 0-49) for goal waypoint identification.

**Detection Result:**

```python
@dataclass
class MarkerDetection:
    marker_id: int              # 0-49
    corners: np.ndarray         # 4 corner points
    center: Tuple[float, float] # Pixel location
    distance_estimate: float    # cm (from marker size)
    rvec, tvec: Optional        # 3D pose (if calibrated)
    confidence: float           # 0-1 confidence score
```

**Algorithm:**
1. Convert to grayscale + CLAHE preprocessing
2. Detect markers using OpenCV ArUco API
3. Distance estimation: `distance = (marker_size_cm * focal_length) / pixel_size`
4. 3D pose via solvePnP (if calibration available)
5. Sort by distance (closest first)

**Performance:** ~5-15ms per frame

### Obstacle Detection (`vision/obstacle_detector.py`)

Fast edge-based obstacle detection using contours (no ML model required).

**Detection Result:**

```python
@dataclass
class Detection:
    class_id: int
    class_name: str              # Always "obstacle"
    confidence: float            # 0-1 (from contour solidity)
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
```

**Algorithm:**
1. Grayscale -> Gaussian blur -> Canny edge detection
2. Dilate edges to connect contours
3. Find contours with area filtering
4. Calculate solidity (area / hull_area) as confidence
5. Return top 10 obstacles sorted by size

**Distance Estimation:**

```python
area_factor = min(area / 50000, 1.0)           # Larger = closer
position_factor = y_center / frame_height      # Bottom = closer
distance = 2.5 - ((area_factor * 0.7 + pos * 0.3) * 2.3)  # 0.1-3m
```

**Performance:** ~10-20ms per frame

### Depth Estimation (`vision/depth_estimator.py`)

Monocular depth from object size using the pinhole camera model.

**Algorithm:**

```python
distance = (object_height_m * focal_length_px) / pixel_height
confidence = base_conf * detection_conf * distance_conf * uncertainty_factor
```

**Object Height Database (70+ classes):**

```python
OBJECT_HEIGHTS = {
    'person': 1.70,   # meters
    'chair': 0.90,
    'dog': 0.60,
    'car': 1.50,
    ...
}
```

**Distance Confidence:**
- Optimal range 0.5-3m: confidence = 1.0
- Outside range: linear falloff to 0.3
- Accounts for measurement uncertainty

**Performance:** ~5-10ms per frame

---

## Real-Time Scheduling

### Rate-Monotonic Scheduler (`scheduler/rms.py`)

Fixed-priority preemptive scheduling based on task periods.

**Scheduled Tasks:**

| Task | Period | WCET | Priority | Purpose |
|------|--------|------|----------|---------|
| Sensors | 10ms | 2ms | 0 (highest) | IR obstacle reading |
| Motor | 20ms | 3ms | 1 | Smooth motor acceleration |
| Behavior | 50ms | 10ms | 2 | Behavior tree tick |
| Navigation | 100ms | 15ms | 3 | Path planning & state machine |
| Vision | 150ms | 1ms | 4 (lowest) | Frame queue trigger |

**Schedulability Analysis:**

```
Utilization = Sum(WCET / Period)
            = 2/10 + 3/20 + 10/50 + 15/100 + 1/150
            = 0.20 + 0.15 + 0.20 + 0.15 + 0.007
            = 0.70 (70%)

RMS Bound (Liu-Layland) = n(2^(1/n) - 1) for n=5 = 0.74 (74%)

Result: System is schedulable (70% < 74%)
```

**Hyperperiod:** 300ms (LCM of all periods)

---

## Navigation & Autonomy

### Behavior Tree (`navigation/behavior_tree.py`)

Hierarchical decision-making with Selector/Sequence composition.

**Tree Structure:**

```
RootSelector
├── ManualControlBehavior (priority 1)
├── ObstacleAvoidanceBehavior (priority 2)
├── WallFollowingBehavior (priority 3)
└── RandomExplorationBehavior (priority 4)
```

**Node Types:**

| Type | Behavior |
|------|----------|
| Selector | Returns SUCCESS if ANY child succeeds (OR logic) |
| Sequence | Returns SUCCESS if ALL children succeed (AND logic) |
| Action | Executable behavior (motor control) |
| Condition | Decision node (check sensors) |

### Autonomous Navigator (`navigation/autonomous_navigator.py`)

State machine with LED feedback for visual debugging.

**Navigation States:**

| State | LED Color | Behavior |
|-------|-----------|----------|
| IDLE | Blue | Waiting for command |
| SEARCHING | Blue | Spiral/Levy walk exploration |
| NAVIGATING | Yellow | Moving toward detected marker |
| AVOIDING | Red | Obstacle detected, avoiding |
| REACHED | Green | Goal reached (< 50cm) |

**Search Strategies:**

1. **Spiral Search**: Expanding square spiral for systematic coverage
2. **Levy Walk**: Random walk with power-law step lengths (biased turns)
3. **Exploration Memory**: Grid-based dead reckoning (20x20 grid, 50cm cells)

**Key Features:**
- Integrates IR sensors + vision for obstacle detection
- Proactive avoidance when obstacles approaching
- Stuck recovery: random turn + forward attempt
- Heading estimation from motor commands

---

## Hardware Control

### Robot Control (`control/robot.py`)

AlphaBot2 hardware abstraction layer.

**Motor Control:**

```python
class Robot:
    forward(speed)      # speed: -100 to 100
    backward(speed)
    turn_left(speed)
    turn_right(speed)
    stop()
```

**Sensors:**

```python
get_ir_obstacles() -> (left_bool, right_bool)
```

**Camera Servos:**

```python
set_camera_angle(pan, tilt)  # 0-180 degrees each
```

**LED Status:**

| Method | Color | Meaning |
|--------|-------|---------|
| `leds_searching()` | Blue | Searching for markers |
| `leds_navigating()` | Yellow | Moving toward goal |
| `leds_avoiding()` | Red | Obstacle avoidance active |
| `leds_success()` | Green | Goal reached |

---

## Safety Systems

### Watchdog Timer (`safety/watchdog.py`)

Multi-level safety monitoring with graceful degradation.

**Features:**
- 2-second basic timeout with emergency stop callback
- Per-task deadline monitoring
- Health status tracking: HEALTHY, DEGRADED, FAILED
- Vision fallback to IR-only navigation

**Task Registration:**

```python
watchdog.register_task("Sensors", TaskCriticality.CRITICAL, max_misses=3)
watchdog.register_task("Vision", TaskCriticality.HIGH, max_misses=5)
watchdog.register_task("Behavior", TaskCriticality.MEDIUM)
```

**Failure Responses:**

| Criticality | Condition | Action |
|-------------|-----------|--------|
| CRITICAL | 3+ consecutive misses | Emergency stop (motors off) |
| HIGH (Vision) | 5+ consecutive misses | Fallback to IR-only navigation |
| MEDIUM | Configurable | Log warning, continue |

---

## System Data Flow

```
+-------------------------------------------------------------+
|                     MAIN TUI (main.py)                      |
|  - Textual UI with widgets for camera, metrics, nav status  |
|  - Keyboard control (WASD, modes, profiles)                 |
+----------------------------+--------------------------------+
                             |
        +--------------------+--------------------+
        |                    |                    |
        v                    v                    v
   +--------+         +-----------+        +----------+
   | Camera |         |   Robot   |        | Navigator|
   | Thread |         |  Control  |        |  (auto)  |
   +---+----+         +-----+-----+        +----+-----+
       |                    |                   |
       +--------------------+-------------------+
                            |
        +-------------------v-------------------+
        |       RMS Scheduler Thread            |
        |  +----------------------------------+ |
        |  | Task 1: Sensors (10ms)  [P=0]   | |
        |  | Task 2: Motor (20ms)    [P=1]   | |
        |  | Task 3: Behavior (50ms) [P=2]   | |
        |  | Task 4: Nav (100ms)     [P=3]   | |
        |  | Task 5: Vision (150ms)  [P=4]   | |
        |  +----------------------------------+ |
        +-------------------+-------------------+
                            |
        +-------------------v-------------------+
        |    Shared State (Thread-safe)         |
        |  +----------------------------------+ |
        |  | VisionResult (latest detections)| |
        |  | PerformanceStats (deadlines)    | |
        |  | PowerMetrics (CPU, FPS)         | |
        |  +----------------------------------+ |
        +-------------------+-------------------+
                            |
        +-------------------v-------------------+
        |     Vision Processing Thread          |
        |  +----------------------------------+ |
        |  | ArUco Detector     (~10ms)      | |
        |  | Obstacle Detector  (~15ms)      | |
        |  | Depth Estimator    (~5ms)       | |
        |  +----------------------------------+ |
        +---------------------------------------+
```

**Data Flow Example: Marker Navigation**

1. Camera captures frame (320x240, 5Hz)
2. Main loop queues frame to vision worker (non-blocking)
3. Vision worker processes:
   - ArUcoDetector: find markers (~5-15ms)
   - ObstacleDetector: find obstacles (~10-20ms)
   - DepthEstimator: calculate distances (~5-10ms)
4. Results stored in SharedState
5. Navigation Task (100ms period) reads SharedState:
   - Get closest marker distance and angle
   - Check for obstacles
   - Calculate velocity commands
6. Motor Task (20ms) executes commands with smooth acceleration
7. Watchdog monitors all task deadlines
8. TUI updates display (500ms refresh)

---

## Key Design Patterns

| Pattern | Implementation | Rationale |
|---------|----------------|-----------|
| **Thread Safety** | `threading.Lock` in SharedState, detectors | Multi-task scheduler needs safe inter-task communication |
| **Async Vision** | Background queue + worker thread | Vision (~80ms) can't block scheduler (10ms sensor deadline) |
| **RMS Scheduling** | Fixed-priority preemptive | Deterministic task execution with proven schedulability |
| **Behavior Tree** | Selector/Sequence composition | Hierarchical decision-making with clear priority |
| **Power Profiles** | Config dataclass with runtime selection | Trade-off responsiveness vs battery life |
| **Graceful Degradation** | Vision fallback to IR-only | Continue navigation if vision fails |
| **Size-Based Depth** | Pinhole camera model | Avoids neural network overhead (5-10ms vs 80-150ms) |
| **LED Feedback** | Color-coded states | Visual debugging and demonstration |

---

## File Summary

| File | Lines | Purpose |
|------|-------|---------|
| `main.py` | ~1,500 | Main TUI application and system orchestration |
| `shared_state.py` | ~470 | Thread-safe inter-task state management |
| `aruco_detector.py` | ~720 | ArUco marker detection and pose estimation |
| `depth_estimator.py` | ~880 | Monocular depth estimation |
| `autonomous_navigator.py` | ~100 | Navigation state machine |
| `behavior_tree.py` | ~150 | Decision-making engine |
| `rms.py` | ~150 | Rate-Monotonic Scheduler |
| `watchdog.py` | ~680 | Safety monitoring and fallback |
| `robot.py` | ~220 | Hardware abstraction layer |
