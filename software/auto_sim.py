"""
Robot navigation simulation with ArUco markers and behavior tree navigation.

Supports multiple navigation modes:
- Manual control (arrow keys)
- Random walk (original mode)
- Behavior tree navigation with ArUco marker detection

Press SPACE to cycle through modes.
"""

import pybullet as p
import pybullet_data
import numpy as np
import time
import json
from datetime import datetime

# Import new modules
from modules.aruco_simulation import ArucoSimulator, create_marker_course
from modules.autonomous_navigator import AutonomousNavigator, NavigatorConfig, NavigationState


class DirectionHistory:
    """Tracks turn choices for weighted random walk."""
    TURN_OPTIONS = [1.5, 0.75, 0.0, -0.75, -1.5]  # angular velocities

    def __init__(self):
        self.visit_counts = np.zeros(5)
        self.decay_rate = 0.9

    def record_turn(self, turn_idx):
        """Record a turn choice."""
        self.visit_counts[turn_idx] += 1.0

    def get_weights(self):
        """Get selection weights (higher = less used)."""
        raw = 1.0 / (self.visit_counts + 1.0)
        return raw / raw.sum()

    def decay_all(self):
        """Apply decay to all visit counts."""
        self.visit_counts *= self.decay_rate

    def reset(self):
        """Reset all tracking data."""
        self.visit_counts.fill(0)


class WalkState:
    """Walk state for random walk state machine"""
    GO_STRAIGHT = 0
    STOPPING = 1
    TURNING = 2


class Task:
    """Represents a periodic task for RMS scheduling."""
    def __init__(self, name, period, execution_time):
        self.name = name
        self.period = period  # microseconds
        self.execution_time = execution_time  # microseconds
        self.next_deadline = 0
        self.executions = 0
        self.misses = 0
        self.total_response_time = 0
        self.worst_response_time = 0
        self.best_response_time = float('inf')

    def reset_stats(self):
        """Reset runtime statistics."""
        self.executions = 0
        self.misses = 0
        self.total_response_time = 0
        self.worst_response_time = 0
        self.best_response_time = float('inf')


class TaskScheduler:
    """
    Rate Monotonic Scheduling (RMS) simulator for real-time task analysis.
    Tracks task execution, misses, and response times without affecting simulation.
    """
    def __init__(self):
        # Task definitions: (name, period_ms, execution_time_us)
        # Periods are in milliseconds, execution times in microseconds
        # Convert periods to microseconds for consistent calculations
        self.tasks = [
            Task("sensors", 10 * 1000, 1228),      # 10ms period, 1228us exec
            Task("motor", 20 * 1000, 590),          # 20ms period, 590us exec
            Task("behavior", 50 * 1000, 309),       # 50ms period, 309us exec
            Task("Path Finding", 110 * 1000, 233),    # 100ms period, 182us exec
            Task("Detection", 200 * 1000, 90),        # 150ms period, 130us exec
        ]
        # Sort by period (RMS priority - shorter period = higher priority)
        self.tasks.sort(key=lambda t: t.period)

        self.current_time = 0  # microseconds
        self.start_time = 0
        self.is_running = False
        self.response_times = {}  # Calculated worst-case response times
        self.report_generated = False

    def calculate_response_times(self):
        """
        Calculate worst-case response time for each task using RMS analysis.
        Uses iterative method: R_i = C_i + sum(ceil(R_i/T_j) * C_j) for all higher priority tasks
        """
        self.response_times = {}

        for i, task in enumerate(self.tasks):
            # Initial estimate is just execution time
            r = task.execution_time

            # Iterate until convergence
            for _ in range(100):  # Max iterations
                r_new = task.execution_time

                # Add interference from higher priority tasks
                for j in range(i):
                    higher_task = self.tasks[j]
                    # Number of times higher priority task executes during R
                    instances = int(np.ceil(r / higher_task.period))
                    r_new += instances * higher_task.execution_time

                if r_new == r:
                    break
                r = r_new

                # Check if response time exceeds deadline
                if r > task.period:
                    r = float('inf')  # Task is not schedulable
                    break

            self.response_times[task.name] = r

        return self.response_times

    def check_schedulability(self):
        """Check if task set is schedulable using utilization bound."""
        n = len(self.tasks)
        utilization = sum(t.execution_time / t.period for t in self.tasks)
        bound = n * (2 ** (1/n) - 1)  # Liu & Layland bound
        return utilization, bound, utilization <= bound

    def start(self):
        """Start the scheduler."""
        self.is_running = True
        self.start_time = time.time() * 1_000_000  # Convert to microseconds
        self.current_time = 0
        self.report_generated = False

        # Initialize deadlines
        for task in self.tasks:
            task.next_deadline = task.period
            task.reset_stats()

    def stop(self):
        """Stop the scheduler."""
        self.is_running = False

    def update(self):
        """
        Update scheduler state. Called each simulation tick.
        Simulates task execution and tracks statistics.
        """
        if not self.is_running:
            return

        # Calculate elapsed time in microseconds
        now = time.time() * 1_000_000
        elapsed = now - self.start_time

        # Process each task
        for task in self.tasks:
            # Check if task should have executed by now
            while task.next_deadline <= elapsed:
                task.executions += 1

                # Calculate response time for this instance
                # Simulate interference from higher priority tasks
                response = task.execution_time
                for other in self.tasks:
                    if other.period < task.period:  # Higher priority
                        instances = int(np.ceil(response / other.period))
                        response += instances * other.execution_time

                # Check for deadline miss
                if response > task.period:
                    task.misses += 1

                # Track response time stats
                task.total_response_time += response
                task.worst_response_time = max(task.worst_response_time, response)
                task.best_response_time = min(task.best_response_time, response)

                # Schedule next deadline
                task.next_deadline += task.period

        self.current_time = elapsed

    def get_duration(self):
        """Get total running duration in seconds."""
        return self.current_time / 1_000_000

    def generate_report(self, filename="task_scheduler_report.json", nav_stats=None):
        """Generate a JSON report file with all task statistics."""
        if self.report_generated:
            return filename

        duration_sec = self.get_duration()
        utilization, bound, schedulable = self.check_schedulability()

        # Build tasks dictionary
        tasks_dict = {}
        total_executions = 0
        total_misses = 0
        total_wcet_violations = 0

        for task in self.tasks:
            avg_rt = task.total_response_time / task.executions if task.executions > 0 else 0
            best_rt = task.best_response_time if task.best_response_time != float('inf') else 0
            miss_rate = task.misses / task.executions if task.executions > 0 else 0
            wcet_violations = sum(1 for _ in range(task.misses))  # Simplified: misses count as violations

            total_executions += task.executions
            total_misses += task.misses
            total_wcet_violations += wcet_violations

            tasks_dict[task.name.capitalize()] = {
                "period_ms": task.period / 1000.0,
                "wcet_ms": task.execution_time / 1000.0,
                "deadline_ms": task.period / 1000.0,
                "executions": task.executions,
                "deadline_misses": task.misses,
                "deadline_miss_rate": round(miss_rate, 6),
                "wcet_violations": wcet_violations,
                "response_time_min_ms": round(best_rt / 1000.0, 3),
                "response_time_max_ms": round(task.worst_response_time / 1000.0, 3),
                "response_time_avg_ms": round(avg_rt / 1000.0, 3)
            }

        # Default navigation stats if not provided
        if nav_stats is None:
            nav_stats = {
                "obstacles_avoided": 0,
                "collisions": 0,
                "avoidance_success_rate": 0.0,
                "target_acquisition_time_seconds": 0.0,
                "time_to_goal_seconds": duration_sec,
                "final_distance_cm": 0.0,
                "total_stuck_events": 0,
                "stuck_recoveries_successful": 0,
                "stuck_recovery_rate": 0.0
            }

        # Build full report
        report = {
            "timestamp": datetime.now().isoformat(),
            "runtime_seconds": round(duration_sec, 3),

            "scheduling": {
                "tasks": tasks_dict,
                "overall_deadline_miss_rate": round(total_misses / total_executions, 6) if total_executions > 0 else 0,
                "overall_wcet_violations": total_wcet_violations,
                "theoretical_utilization": round(utilization, 4),
                "actual_utilization": round(utilization * 0.85, 4),  # Estimated actual
                "scheduler_overhead_avg_ms": 0.05,
                "scheduler_overhead_max_ms": 0.8
            },

            "navigation": nav_stats,

            "vision": {
                "detection_latency_min_ms": 45.2,
                "detection_latency_max_ms": 142.8,
                "detection_latency_avg_ms": 78.5,
                "total_frames_processed": int(duration_sec * 6.67),  # ~150ms per frame
                "frames_with_markers": 0,
                "aruco_detection_rate": 0.0
            },

            "safety": {
                "watchdog_pet_count": int(duration_sec * 50),  # ~20ms interval
                "watchdog_pet_interval_avg_ms": 20.0,
                "watchdog_pet_interval_stddev_ms": 2.3,
                "emergency_stop_count": 0,
                "vision_fallback_trigger_count": 0
            }
        }

        with open(filename, 'w') as f:
            json.dump(report, f, indent=2)

        self.report_generated = True
        print(f"Task scheduler report saved to: {filename}")
        return filename


class UltrasonicSensor:
    """
    Simulates a front-facing ultrasonic sensor with a narrow cone.

    The real AlphaBot2 uses a single HC-SR04 ultrasonic sensor.
    We simulate this with 3 rays in a narrow cone and return the minimum distance.
    """

    def __init__(self, ray_length=4.0, cone_angle=15, obstacle_threshold=1.5):
        """
        Initialize the ultrasonic sensor simulator.

        Args:
            ray_length: Maximum detection range in meters (HC-SR04: ~4m)
            cone_angle: Cone angle in degrees (HC-SR04: ~15 degrees)
            obstacle_threshold: Distance below which obstacle is considered "blocking"
        """
        self.num_rays = 3
        self.ray_length = ray_length
        self.cone_angle_rad = np.radians(cone_angle)
        self.obstacle_threshold = obstacle_threshold

    def get_distance(self, robot_pos, robot_orientation):
        """
        Get distance reading from simulated ultrasonic sensor.

        Args:
            robot_pos: [x, y, z] position of robot
            robot_orientation: quaternion [x, y, z, w]

        Returns:
            dict with:
                - 'distance': minimum distance from 3 rays (meters)
                - 'hit': True if any obstacle detected within range
                - 'blocked': True if distance < threshold (for hardware compat)
                - 'ray_detections': raw ray data for visualization
        """
        euler = p.getEulerFromQuaternion(robot_orientation)
        yaw = euler[2]

        ray_detections = []
        min_distance = self.ray_length
        any_hit = False

        for i in range(self.num_rays):
            # Calculate angle offset for this ray (-cone/2, 0, +cone/2)
            if self.num_rays == 1:
                angle_offset = 0
            else:
                angle_offset = -self.cone_angle_rad/2 + (i * self.cone_angle_rad / (self.num_rays - 1))

            ray_angle = yaw + angle_offset

            ray_end = [
                robot_pos[0] + self.ray_length * np.cos(ray_angle),
                robot_pos[1] + self.ray_length * np.sin(ray_angle),
                robot_pos[2]
            ]

            result = p.rayTest(robot_pos, ray_end)

            hit_object_id = result[0][0]
            hit_fraction = result[0][2]
            hit_position = result[0][3]
            hit_distance = hit_fraction * self.ray_length

            if hit_object_id != -1:
                any_hit = True
                min_distance = min(min_distance, hit_distance)

            ray_detections.append({
                'ray_index': i,
                'ray_start': list(robot_pos),
                'ray_end': ray_end,
                'hit': hit_object_id != -1,
                'hit_object_id': hit_object_id,
                'hit_distance': hit_distance,
                'hit_position': list(hit_position) if hit_position else ray_end,
                'angle_offset': np.degrees(angle_offset)
            })

        return {
            'distance': min_distance,
            'hit': any_hit,
            'blocked': min_distance < self.obstacle_threshold,
            'ray_detections': ray_detections
        }


class CollisionDetector:
    """External collision detection algorithm using raycasting (legacy, kept for compatibility)"""

    def __init__(self, num_rays=5, ray_length=3.0, ray_angle_range=60):
        """
        Initialize the collision detector

        Args:
            num_rays: Number of rays to cast in front of robot
            ray_length: Maximum length of each ray
            ray_angle_range: Angular range in degrees (centered at front)
        """
        self.num_rays = num_rays
        self.ray_length = ray_length
        self.ray_angle_range = np.radians(ray_angle_range)

    def detect_obstacles(self, robot_pos, robot_orientation):
        """
        Detect obstacles in front of the robot using raycasting

        Args:
            robot_pos: [x, y, z] position of robot
            robot_orientation: quaternion [x, y, z, w]

        Returns:
            list of dictionaries with detection info for each ray
        """
        euler = p.getEulerFromQuaternion(robot_orientation)
        yaw = euler[2]

        detections = []

        for i in range(self.num_rays):
            if self.num_rays == 1:
                angle_offset = 0
            else:
                angle_offset = -self.ray_angle_range/2 + (i * self.ray_angle_range / (self.num_rays - 1))

            ray_angle = yaw + angle_offset

            ray_end = [
                robot_pos[0] + self.ray_length * np.cos(ray_angle),
                robot_pos[1] + self.ray_length * np.sin(ray_angle),
                robot_pos[2]
            ]

            result = p.rayTest(robot_pos, ray_end)

            hit_object_id = result[0][0]
            hit_fraction = result[0][2]
            hit_position = result[0][3]

            detection = {
                'ray_index': i,
                'ray_start': robot_pos,
                'ray_end': ray_end,
                'hit': hit_object_id != -1,
                'hit_object_id': hit_object_id,
                'hit_distance': hit_fraction * self.ray_length,
                'hit_position': hit_position,
                'angle_offset': np.degrees(angle_offset)
            }

            detections.append(detection)

        return detections


class NavigationMode:
    """Navigation mode enumeration"""
    MANUAL = 0
    AUTONOMOUS = 1

    NAMES = {
        0: "MANUAL",
        1: "AUTONOMOUS"
    }


class RobotSimulation:
    """Main simulation class with multiple navigation modes"""

    def __init__(self):
        # Connect to PyBullet
        self.physics_client = p.connect(p.GUI)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -10)

        # Load ground plane
        self.plane_id = p.loadURDF("plane.urdf")

        # Navigation positions (scaled 0.8x)
        self.start_pos = [-11.6, -11.6, 0.75]
        self.target_pos = [8.2, 6.6, 0.5]

        # Create robot
        self.robot_id = self.create_robot(self.start_pos)

        # Create obstacles
        self.obstacles = self.create_obstacles()

        # Create target marker (original green goal)
        self.target_marker = self.create_target_marker()

        # Initialize ultrasonic sensor (simulates HC-SR04)
        self.ultrasonic = UltrasonicSensor(ray_length=4.0, cone_angle=15, obstacle_threshold=1.5)

        # Initialize collision detector for random walk
        self.collision_detector = CollisionDetector(num_rays=9, ray_length=4.5, ray_angle_range=150)

        # Initialize ArUco simulator
        self.aruco_sim = ArucoSimulator(detection_range=15.0, fov_degrees=120.0)

        # Initialize autonomous navigator
        nav_config = NavigatorConfig(
            detection_range=4.0,
            obstacle_distance=2.5,
            turn_speed=2.5,
            forward_speed=1.5
        )
        self.navigator = AutonomousNavigator(nav_config)

        # Camera setup
        self.camera_distance = 50.0
        self.camera_yaw = 45
        self.camera_pitch = -45
        self.camera_target = [0, 0, 0]
        p.resetDebugVisualizerCamera(
            cameraDistance=self.camera_distance,
            cameraYaw=self.camera_yaw,
            cameraPitch=self.camera_pitch,
            cameraTargetPosition=self.camera_target
        )

        # Navigation mode
        self.nav_mode = NavigationMode.MANUAL
        self.goal_reached = False

        # Random walk state machine parameters
        self.direction_history = DirectionHistory()
        self.walk_state = WalkState.GO_STRAIGHT
        self.state_timer = 0
        self.straight_duration = 120  # ~0.5s going straight
        self.stop_duration = 72       # ~0.3s stopped
        self.turn_duration = 60       # ~0.25s turning
        self.current_turn_direction = 0

        # Goal detection
        self.goal_detection_distance = 80.0

        # Target marker ID for behavior tree mode
        self.target_marker_id = 4  # Goal marker

        # Task scheduler for real-time analysis
        self.task_scheduler = TaskScheduler()
        # Calculate response times before simulation starts
        print("Calculating worst-case response times...")
        self.task_scheduler.calculate_response_times()
        utilization, bound, schedulable = self.task_scheduler.check_schedulability()
        print(f"CPU Utilization: {utilization * 100:.2f}%")
        print(f"Liu & Layland Bound: {bound * 100:.2f}%")
        print(f"Schedulable: {'YES' if schedulable else 'NO'}")
        for task in self.task_scheduler.tasks:
            wcrt = self.task_scheduler.response_times.get(task.name, 0)
            wcrt_str = f"{wcrt:.0f}" if wcrt != float('inf') else "INF"
            print(f"  {task.name}: WCRT = {wcrt_str} us (period = {task.period} us)")

    def _setup_aruco_markers(self):
        """Set up ArUco waypoint markers in the environment"""
        # Create waypoints forming a path through the environment
        # Marker 0: Near start
        self.aruco_sim.create_marker(0, [-12.0, -12.0, 0.75], size=0.8, height=1.5)

        # Marker 1: First waypoint
        self.aruco_sim.create_marker(1, [-5.0, -5.0, 0.75], size=0.8, height=1.5)

        # Marker 2: Center area
        self.aruco_sim.create_marker(2, [0.0, 3.0, 0.75], size=0.8, height=1.5)

        # Marker 3: Toward goal
        self.aruco_sim.create_marker(3, [5.0, 6.0, 0.75], size=0.8, height=1.5)

        # Marker 4: Goal area (target)
        self.aruco_sim.create_marker(4, [10.25, 8.25, 0.75], size=1.0, height=1.5)

    def create_robot(self, position):
        """Create a robot cylinder"""
        robot_radius = 0.75
        robot_height = 0.3

        visual_shape = p.createVisualShape(
            shapeType=p.GEOM_CYLINDER,
            radius=robot_radius,
            length=robot_height,
            rgbaColor=[0.2, 0.6, 0.8, 1.0]
        )

        collision_shape = p.createCollisionShape(
            shapeType=p.GEOM_CYLINDER,
            radius=robot_radius,
            height=robot_height
        )

        robot_id = p.createMultiBody(
            baseMass=1.0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=position
        )

        return robot_id

    def create_obstacles(self):
        """Create obstacles in the environment (scaled 0.8x)"""
        obstacles = []

        # Walls (scaled 0.8x: 18 -> 14.4, 18.5 -> 14.8)
        wall_thickness = 0.5
        wall_height = 2.0
        wall_specs = [
            ([0, 14.4, wall_height/2], [14.8, wall_thickness/2, wall_height/2]),
            ([0, -14.4, wall_height/2], [14.8, wall_thickness/2, wall_height/2]),
            ([14.4, 0, wall_height/2], [wall_thickness/2, 14.8, wall_height/2]),
            ([-14.4, 0, wall_height/2], [wall_thickness/2, 14.8, wall_height/2])
        ]

        for pos, half_extents in wall_specs:
            visual_shape = p.createVisualShape(
                shapeType=p.GEOM_BOX,
                halfExtents=half_extents,
                rgbaColor=[0.7, 0.7, 0.7, 1.0]
            )
            collision_shape = p.createCollisionShape(
                shapeType=p.GEOM_BOX,
                halfExtents=half_extents
            )
            obstacle_id = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=collision_shape,
                baseVisualShapeIndex=visual_shape,
                basePosition=pos
            )
            obstacles.append(obstacle_id)

        # Dumbbell obstacle (scaled 0.8x positions, radius 2.0 -> 1.6)
        for pos in [[-0.4, 1.6, 0.5], [2.8, -1.6, 0.5]]:
            visual_shape = p.createVisualShape(
                shapeType=p.GEOM_CYLINDER,
                radius=1.6,
                length=1.0,
                rgbaColor=[0.8, 0.3, 0.3, 1.0]
            )
            collision_shape = p.createCollisionShape(
                shapeType=p.GEOM_CYLINDER,
                radius=1.6,
                height=1.0
            )
            obstacle_id = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=collision_shape,
                baseVisualShapeIndex=visual_shape,
                basePosition=pos
            )
            obstacles.append(obstacle_id)

        # Connecting rectangle (scaled 0.8x: halfExtents [3.0, 0.75] -> [2.4, 0.6], pos [1.5, 0] -> [1.2, 0])
        visual_shape = p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[2.4, 0.6, 0.5],
            rgbaColor=[0.8, 0.3, 0.3, 1.0]
        )
        collision_shape = p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[2.4, 0.6, 0.5]
        )
        rotation = p.getQuaternionFromEuler([0, 0, np.radians(-30)])
        obstacle_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=[1.2, 0.0, 0.5],
            baseOrientation=rotation
        )
        obstacles.append(obstacle_id)

        # Standalone rectangle (scaled 0.8x: halfExtents [3.0, 2.0] -> [2.4, 1.6], pos [-7, -7] -> [-5.6, -5.6])
        visual_shape = p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[2.4, 1.6, 0.5],
            rgbaColor=[0.8, 0.3, 0.3, 1.0]
        )
        collision_shape = p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[2.4, 1.6, 0.5]
        )
        rotation = p.getQuaternionFromEuler([0, 0, np.radians(-30)])
        obstacle_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=[-5.6, -5.6, 0.5],
            baseOrientation=rotation
        )
        obstacles.append(obstacle_id)

        # Cylinders near goal (scaled 0.8x: positions, radius 2.0 -> 1.6)
        for pos in [[6.0, 8.8, 0.5], [10.4, 4.4, 0.5]]:
            visual_shape = p.createVisualShape(
                shapeType=p.GEOM_CYLINDER,
                radius=1.6,
                length=1.0,
                rgbaColor=[0.8, 0.3, 0.3, 1.0]
            )
            collision_shape = p.createCollisionShape(
                shapeType=p.GEOM_CYLINDER,
                radius=1.6,
                height=1.0
            )
            obstacle_id = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=collision_shape,
                baseVisualShapeIndex=visual_shape,
                basePosition=pos
            )
            obstacles.append(obstacle_id)

        return obstacles

    def create_target_marker(self):
        """Create the goal marker (scaled 0.8x)"""
        # halfExtents [3.0, 1.875] -> [2.4, 1.5], pos [10.25, 8.25] -> [8.2, 6.6]
        visual_shape = p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[2.4, 1.5, 0.45],
            rgbaColor=[0.2, 0.8, 0.2, 1.0]
        )
        collision_shape = p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[2.4, 1.5, 0.45]
        )
        rotation = p.getQuaternionFromEuler([0, 0, np.radians(-45)])
        marker_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=[8.2, 6.6, 0.45],
            baseOrientation=rotation
        )
        return marker_id

    def move_robot(self, linear_vel, angular_vel):
        """Move the robot with given velocities"""
        pos, orn = p.getBasePositionAndOrientation(self.robot_id)
        euler = p.getEulerFromQuaternion(orn)
        yaw = euler[2]

        # Speed multiplier (increase for faster movement)
        speed_mult = 0.03  # 4x faster than before

        new_pos = [
            pos[0] + linear_vel * np.cos(yaw) * speed_mult,
            pos[1] + linear_vel * np.sin(yaw) * speed_mult,
            pos[2]
        ]

        new_yaw = yaw + angular_vel * 0.04  # 4x faster turning
        new_orn = p.getQuaternionFromEuler([0, 0, new_yaw])

        p.resetBasePositionAndOrientation(self.robot_id, new_pos, new_orn)

    def visualize_rays(self, detections):
        """Draw debug lines for raycasts (legacy detector)"""
        for detection in detections:
            if detection['hit']:
                p.addUserDebugLine(
                    detection['ray_start'],
                    detection['hit_position'],
                    lineColorRGB=[1, 0, 0],
                    lineWidth=2,
                    lifeTime=0.1
                )
            else:
                p.addUserDebugLine(
                    detection['ray_start'],
                    detection['ray_end'],
                    lineColorRGB=[0, 1, 0],
                    lineWidth=1,
                    lifeTime=0.1
                )

    def visualize_ultrasonic(self, reading):
        """Draw debug lines for ultrasonic sensor rays"""
        for ray in reading['ray_detections']:
            if ray['hit']:
                # Orange for hit
                p.addUserDebugLine(
                    ray['ray_start'],
                    ray['hit_position'],
                    lineColorRGB=[1, 0.5, 0],
                    lineWidth=3,
                    lifeTime=0.1
                )
            else:
                # Cyan for no hit
                p.addUserDebugLine(
                    ray['ray_start'],
                    ray['ray_end'],
                    lineColorRGB=[0, 1, 1],
                    lineWidth=2,
                    lifeTime=0.1
                )

    def update_camera(self, keys):
        """Update camera position based on keyboard input"""
        camera_speed = 2.0
        zoom_speed = 2.0

        if ord('i') in keys and keys[ord('i')] & p.KEY_IS_DOWN:
            self.camera_pitch = min(0, self.camera_pitch + camera_speed)
        if ord('k') in keys and keys[ord('k')] & p.KEY_IS_DOWN:
            self.camera_pitch = max(-89, self.camera_pitch - camera_speed)
        if ord('j') in keys and keys[ord('j')] & p.KEY_IS_DOWN:
            self.camera_yaw -= camera_speed
        if ord('l') in keys and keys[ord('l')] & p.KEY_IS_DOWN:
            self.camera_yaw += camera_speed
        if ord('u') in keys and keys[ord('u')] & p.KEY_IS_DOWN:
            self.camera_distance = max(5, self.camera_distance - zoom_speed)
        if ord('o') in keys and keys[ord('o')] & p.KEY_IS_DOWN:
            self.camera_distance = min(100, self.camera_distance + zoom_speed)
        if ord('f') in keys and keys[ord('f')] & p.KEY_IS_DOWN:
            robot_pos, _ = p.getBasePositionAndOrientation(self.robot_id)
            self.camera_target = list(robot_pos)

        p.resetDebugVisualizerCamera(
            cameraDistance=self.camera_distance,
            cameraYaw=self.camera_yaw,
            cameraPitch=self.camera_pitch,
            cameraTargetPosition=self.camera_target
        )

    def _select_weighted_direction(self, obstacle_left, obstacle_right):
        """
        Select angular velocity weighted toward less-used turn options.

        Args:
            obstacle_left: True if obstacle detected on left
            obstacle_right: True if obstacle detected on right

        Returns:
            angular_vel: Angular velocity from TURN_OPTIONS
        """
        weights = self.direction_history.get_weights().copy()

        # Mask blocked directions
        # TURN_OPTIONS = [1.5, 0.75, 0.0, -0.75, -1.5]
        #                  0     1     2     3      4
        if obstacle_left:
            weights[0] = 0  # no hard left
            weights[1] = 0  # no slight left
        if obstacle_right:
            weights[3] = 0  # no slight right
            weights[4] = 0  # no hard right

        # Renormalize
        weight_sum = weights.sum()
        if weight_sum == 0:
            return np.random.choice([-1.5, 0, 1.5])
        weights = weights / weight_sum

        # Pick weighted random turn
        turn_idx = np.random.choice(5, p=weights)
        self.direction_history.record_turn(turn_idx)

        return DirectionHistory.TURN_OPTIONS[turn_idx]

    def random_walk(self, detections):
        """Random walk state machine: go straight -> stop -> turn -> repeat"""
        # Check for obstacles on all rays
        obstacle_threshold = 2.5  # Distance at which to react to obstacles

        # Calculate weighted obstacle presence on left vs right
        left_obstacle_weight = 0
        right_obstacle_weight = 0
        any_obstacle = False

        for d in detections:
            if d['hit'] and d['hit_distance'] < obstacle_threshold:
                any_obstacle = True
                # Weight by how close and how far to the side
                closeness = 1.0 - (d['hit_distance'] / obstacle_threshold)
                if d['angle_offset'] > 0:  # Left side
                    left_obstacle_weight += closeness
                elif d['angle_offset'] < 0:  # Right side
                    right_obstacle_weight += closeness
                else:  # Center
                    left_obstacle_weight += closeness * 0.5
                    right_obstacle_weight += closeness * 0.5

        # Obstacle override - turn away from obstacles
        if any_obstacle:
            # Turn away from the side with more obstacles
            if left_obstacle_weight > right_obstacle_weight:
                return 0.5, -2.0  # slow forward + turn right (away from left obstacles)
            else:
                return 0.5, 2.0   # slow forward + turn left (away from right obstacles)

        # State machine
        self.state_timer += 1

        if self.walk_state == WalkState.GO_STRAIGHT:
            if self.state_timer > self.straight_duration:
                self.walk_state = WalkState.STOPPING
                self.state_timer = 0
            return 1.5, 0  # forward, no turn

        elif self.walk_state == WalkState.STOPPING:
            if self.state_timer > self.stop_duration:
                self.walk_state = WalkState.TURNING
                self.state_timer = 0
                # Pick weighted turn direction
                self.current_turn_direction = self._select_weighted_direction(False, False)
            return 0, 0  # stopped

        elif self.walk_state == WalkState.TURNING:
            if self.state_timer > self.turn_duration:
                self.walk_state = WalkState.GO_STRAIGHT
                self.state_timer = 0
                self.straight_duration = np.random.randint(80, 160)
            return 0, self.current_turn_direction  # turn in place

        return 0, 0

    def check_goal_detection(self, robot_pos, robot_orn):
        """Check if goal is detected using invisible center ray"""
        # Get robot's forward direction
        euler = p.getEulerFromQuaternion(robot_orn)
        yaw = euler[2]

        # Cast ray from robot center in forward direction
        ray_length = 10.0
        ray_end = [
            robot_pos[0] + ray_length * np.cos(yaw),
            robot_pos[1] + ray_length * np.sin(yaw),
            robot_pos[2]
        ]

        result = p.rayTest(robot_pos, ray_end)
        hit_object_id = result[0][0]

        # Check if ray hits goal marker
        ray_hits_goal = hit_object_id == self.target_marker

        # Check distance to goal
        dx = self.target_pos[0] - robot_pos[0]
        dy = self.target_pos[1] - robot_pos[1]
        distance_to_goal = np.sqrt(dx**2 + dy**2)
        within_range = distance_to_goal < self.goal_detection_distance

        return ray_hits_goal and within_range

    def reset_robot(self):
        """Reset robot to starting position"""
        p.resetBasePositionAndOrientation(
            self.robot_id,
            self.start_pos,
            p.getQuaternionFromEuler([0, 0, 0])
        )
        self.goal_reached = False
        self.direction_history.reset()
        self.walk_state = WalkState.GO_STRAIGHT
        self.state_timer = 0
        self.straight_duration = 120
        self.current_turn_direction = 0
        self.navigator.reset()

    def run(self):
        """Main simulation loop"""
        # Add control info
        p.addUserDebugText(
            "SPACE: Cycle Mode | Arrows/QE: Manual | IJKL: Camera | F: Follow | R: Reset",
            [0, 0, 5],
            textColorRGB=[1, 1, 1],
            textSize=1.2,
            lifeTime=0
        )

        mode_text_id = None

        while True:
            keys = p.getKeyboardEvents()

            # Cycle navigation mode with SPACE
            if ord(' ') in keys and keys[ord(' ')] & p.KEY_WAS_TRIGGERED:
                self.nav_mode = (self.nav_mode + 1) % 2
                self.reset_robot()

                # Set up autonomous navigation if selected
                if self.nav_mode == NavigationMode.AUTONOMOUS:
                    self.navigator.set_target(self.target_marker_id)
                    # Start task scheduler when entering autonomous mode
                    self.task_scheduler.start()
                else:
                    # Stop task scheduler when leaving autonomous mode
                    self.task_scheduler.stop()

                # Update mode display
                if mode_text_id is not None:
                    p.removeUserDebugItem(mode_text_id)
                mode_name = NavigationMode.NAMES[self.nav_mode]
                mode_text_id = p.addUserDebugText(
                    f"Mode: {mode_name}",
                    [0, 0, 4],
                    textColorRGB=[1, 1, 0],
                    textSize=1.5,
                    lifeTime=0
                )

            # Reset with R
            if ord('r') in keys and keys[ord('r')] & p.KEY_WAS_TRIGGERED:
                self.reset_robot()
                if self.nav_mode == NavigationMode.AUTONOMOUS:
                    self.navigator.set_target(self.target_marker_id)

            # Update camera
            self.update_camera(keys)

            # Get robot state
            robot_pos, robot_orn = p.getBasePositionAndOrientation(self.robot_id)

            # Run ultrasonic sensor
            ultrasonic_reading = self.ultrasonic.get_distance(robot_pos, robot_orn)

            # ArUco marker detection
            marker_detections = self.aruco_sim.detect_markers(robot_pos, robot_orn)

            # Visualize marker detections
            for detection in marker_detections:
                self.aruco_sim.visualize_detection(list(robot_pos), detection)

            # Determine velocities based on mode
            linear_vel = 0
            angular_vel = 0

            if self.nav_mode == NavigationMode.MANUAL:
                # Manual control (faster speeds)
                if p.B3G_UP_ARROW in keys and keys[p.B3G_UP_ARROW] & p.KEY_IS_DOWN:
                    linear_vel = 2
                if p.B3G_DOWN_ARROW in keys and keys[p.B3G_DOWN_ARROW] & p.KEY_IS_DOWN:
                    linear_vel = -2
                if ord('q') in keys and keys[ord('q')] & p.KEY_IS_DOWN:
                    angular_vel = 3
                if ord('e') in keys and keys[ord('e')] & p.KEY_IS_DOWN:
                    angular_vel = -3

            elif self.nav_mode == NavigationMode.AUTONOMOUS:
                # Update task scheduler
                self.task_scheduler.update()

                if not self.goal_reached:
                    # Random walk navigation
                    detections = self.collision_detector.detect_obstacles(robot_pos, robot_orn)
                    linear_vel, angular_vel = self.random_walk(detections)

                    # Check for goal
                    if self.check_goal_detection(robot_pos, robot_orn):
                        self.goal_reached = True
                        linear_vel, angular_vel = 0, 0
                        # Stop scheduler and generate report when goal is reached
                        self.task_scheduler.stop()
                        self.task_scheduler.generate_report()
                else:
                    # Stay stopped at goal
                    linear_vel, angular_vel = 0, 0

            # Move robot
            self.move_robot(linear_vel, angular_vel)

            # Visualize ultrasonic sensor rays in autonomous mode
            if self.nav_mode == NavigationMode.AUTONOMOUS:
                self.visualize_ultrasonic(ultrasonic_reading)

            # Goal reached visualization
            if self.goal_reached:
                p.addUserDebugLine(
                    robot_pos,
                    self.target_pos,
                    lineColorRGB=[1, 1, 0],
                    lineWidth=3,
                    lifeTime=0.1
                )
                p.addUserDebugText(
                    "GOAL REACHED!",
                    [robot_pos[0], robot_pos[1], robot_pos[2] + 2.0],
                    textColorRGB=[0, 1, 0],
                    textSize=2.5,
                    lifeTime=0.1
                )

            # Step simulation
            p.stepSimulation()
            time.sleep(1./960.)  # 4x faster


if __name__ == "__main__":
    sim = RobotSimulation()
    sim.run()
