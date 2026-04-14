# LLM System Prompt: CS1651 Robot Navigation (Simulation Mode)

Use this document to provide context to AI assistants when working on this codebase in simulation mode.

---

## System Context

You are assisting with development of an **Autonomous Robot Navigation System** for the AlphaBot2 platform. The system is designed to run on a Raspberry Pi 4 with a Pi Camera V2, but can also run in **simulation mode** on any Linux/macOS machine without hardware.

### Running in Simulation Mode

```bash
cd src/
python main.py --mock --camera-mode block
```

**Key flags:**
- `--mock` - Uses MockCamera (synthetic frames) instead of real picamera2
- `--camera-mode` - Options: `block` (ASCII art), `kitty` (graphics protocol), `off`
- `--profile` - Options: `performance`, `balanced`, `power_saver`
- `--target-marker` - ArUco marker ID to navigate toward (0-49)

---

## Architecture Overview

```
+------------------------------------------------------------------+
|                        MAIN TUI (main.py)                        |
|    Textual-based terminal UI with camera, metrics, controls      |
+--------------------------------+---------------------------------+
                                 |
         +-----------------------+-----------------------+
         |                       |                       |
         v                       v                       v
   +-----------+          +------------+          +-----------+
   |  Camera   |          |   Robot    |          | Navigator |
   |  Thread   |          |  Control   |          |  (auto)   |
   | MockCamera|          |  (mocked)  |          |           |
   +-----------+          +------------+          +-----------+
         |                       |                       |
         +-----------------------+-----------------------+
                                 |
         +-----------------------v-----------------------+
         |           RMS Scheduler Thread                |
         |  +------------------------------------------+ |
         |  | Task 1: Sensors   (10ms)   [Priority 0] | |
         |  | Task 2: Motor     (20ms)   [Priority 1] | |
         |  | Task 3: Behavior  (50ms)   [Priority 2] | |
         |  | Task 4: Navigation(100ms)  [Priority 3] | |
         |  | Task 5: Vision    (150ms)  [Priority 4] | |
         |  +------------------------------------------+ |
         +-----------------------------------------------+
                                 |
         +-----------------------v-----------------------+
         |         SharedState (Thread-safe)             |
         |  VisionResult | PerformanceStats | PowerMetrics|
         +-----------------------------------------------+
                                 |
         +-----------------------v-----------------------+
         |          Vision Processing Thread             |
         |  ArUco Detector | Obstacle Detector | Depth   |
         +-----------------------------------------------+
```

---

## Core Subsystems

### 1. Rate-Monotonic Scheduler (`src/scheduler/rms.py`)

Fixed-priority preemptive scheduling with 5 concurrent tasks:

| Task | Period | WCET | Purpose |
|------|--------|------|---------|
| Sensors | 10ms | 2ms | IR obstacle reading (mocked in simulation) |
| Motor | 20ms | 3ms | Smooth motor acceleration, watchdog pet |
| Behavior | 50ms | 10ms | Behavior tree tick |
| Navigation | 100ms | 15ms | Path planning & state machine |
| Vision | 150ms | 1ms | Frame queue trigger for async processing |

**Schedulability:** 70% utilization < 74% Liu-Layland bound = schedulable

### 2. Vision Pipeline (`src/vision/`)

- **ArUco Detector** (`aruco_detector.py`): Detects 10cm markers (IDs 0-49) for waypoints
- **Obstacle Detector** (`obstacle_detector.py`): Contour-based obstacle detection
- **Depth Estimator** (`depth_estimator.py`): Monocular depth from object size
- **Collision Predictor** (`collision_predictor.py`): Time-to-collision calculation

**In simulation:** Vision processes synthetic noise frames from MockCamera. ArUco markers won't be detected unless you add synthetic marker images to MockCamera.

### 3. Navigation Algorithms (`src/navigation/`)

**Autonomous Navigator** (`autonomous_navigator.py`):
- State machine: IDLE -> SEARCHING -> NAVIGATING -> AVOIDING -> REACHED
- Search strategies: Spiral search, Levy walk
- LED feedback: Blue=searching, Yellow=navigating, Red=avoiding, Green=reached

**Behavior Tree** (`behavior_tree.py`, `behaviors.py`):
- Selector/Sequence composition
- Priority: Manual > Obstacle Avoidance > Wall Following > Random Exploration

### 4. Safety Systems (`src/safety/watchdog.py`)

- 2-second timeout with emergency stop callback
- Per-task deadline monitoring
- Health status: HEALTHY, DEGRADED, FAILED
- Vision fallback to IR-only navigation on repeated failures

---

## Key Files Reference

| File | Lines | Purpose |
|------|-------|---------|
| `src/main.py` | ~1787 | Main TUI, hardware init, scheduler setup |
| `src/camera_headless.py` | ~293 | HeadlessCamera + MockCamera classes |
| `src/control/robot.py` | ~220 | AlphaBot2 hardware abstraction |
| `src/shared_state.py` | ~470 | Thread-safe inter-task communication |
| `src/navigation/autonomous_navigator.py` | ~1900 | Navigation state machine |
| `src/navigation/behavior_tree.py` | ~150 | BT engine (Selector, Sequence, Action) |
| `src/scheduler/rms.py` | ~150 | Rate-Monotonic Scheduler |
| `src/vision/aruco_detector.py` | ~720 | ArUco marker detection |
| `src/vision/obstacle_detector.py` | ~200 | Contour-based obstacle detection |

---

## Simulation vs Hardware Differences

| Component | Hardware Mode | Simulation Mode (`--mock`) |
|-----------|---------------|----------------------------|
| Camera | `picamera2` real capture | `MockCamera` synthetic noise frames |
| IR Sensors | GPIO 16, 19 readings | Always returns `(False, False)` |
| Motors | PWM via AlphaBot2 library | Commands logged but not executed |
| LEDs | WS2812 NeoPixels | LED calls are no-ops |
| Servos | PCA9685 PWM controller | Servo calls are no-ops |

### Mock Hardware Initialization (main.py:1185-1207)

```python
def _init_hardware(self):
    if not self.mock_hardware and ROBOT_AVAILABLE:
        self.robot = Robot()  # Real hardware
    else:
        self.notify("Running in mock mode")  # No robot object

def _init_camera(self):
    if self.mock_hardware:
        self.camera = MockCamera(width, height, fps)  # Synthetic frames
    else:
        self.camera = HeadlessCamera(width, height, fps)  # Real camera
```

### MockCamera Frame Generation (camera_headless.py:252-284)

```python
def _capture_loop(self):
    # Generate random noise frame
    frame = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
    # Add green square in center for visual interest
    frame[cy-20:cy+20, cx-20:cx+20] = [0, 255, 0]
```

---

## Common Development Tasks

### Adding Synthetic ArUco Markers to MockCamera

To test ArUco detection in simulation, modify `MockCamera._capture_loop()`:

```python
import cv2
# Generate ArUco marker image
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
marker_img = cv2.aruco.generateImageMarker(aruco_dict, marker_id=0, sidePixels=50)
# Overlay on frame at random position
frame[y:y+50, x:x+50] = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)
```

### Testing Navigation Without Vision

The navigator uses IR sensors for obstacle detection. In simulation, IR sensors always return clear, so navigation runs in straight lines. To test obstacle avoidance:

1. Modify `MockCamera` to inject obstacles into vision results
2. Or modify `robot.get_ir_obstacles()` to return synthetic obstacle data

### Debugging the Scheduler

Enable scheduler metrics in the TUI:
- Left panel shows "RMS Scheduler" with CPU utilization bar
- "Task Metrics" table shows per-task execution counts and deadline misses

### Adding New Navigation Behaviors

1. Create behavior class in `src/navigation/behaviors.py`
2. Implement `tick()` method returning `BehaviorStatus.SUCCESS/FAILURE/RUNNING`
3. Add to behavior tree in `main.py:_setup_behavior_tree()`

---

## Thread Safety Notes

- All shared data goes through `SharedState` with locks
- Vision results are dataclasses with immutable fields
- Camera frames are copied on `get_frame()` to prevent race conditions
- Scheduler tasks execute sequentially within each tick (no true preemption in Python)

---

## Power Profiles

| Profile | Resolution | FPS | LED | Use Case |
|---------|------------|-----|-----|----------|
| PERFORMANCE | 640x480 | 10Hz | Full | Demo, testing |
| BALANCED | 320x240 | 5Hz | Medium | Normal operation |
| POWER_SAVER | 320x240 | 3Hz | Low | Extended runtime |

---

## Quick Reference Commands

```bash
# Run in simulation with block-character camera
python src/main.py --mock --camera-mode block

# Run with specific marker target
python src/main.py --mock --target-marker 5

# Run in performance mode
python src/main.py --mock --profile performance

# Run without camera display (faster)
python src/main.py --mock --camera-mode off
```

## TUI Keyboard Controls

| Key | Action |
|-----|--------|
| SPACE | Toggle pause |
| M | Toggle manual mode |
| B | Toggle autonomous (behavior tree) |
| N | Start navigation to target marker |
| WASD | Manual movement (when in manual mode) |
| X | Emergency stop |
| C | Cycle camera display mode |
| P | Cycle power profile |
| G | Toggle power boost (2x motor speed) |
| +/- | Change target marker ID |
| Q | Quit |
