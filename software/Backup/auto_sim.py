
"""This is a Backup of Auto_sym, No Tasks and still using Bug2 Algo, just in case
using rando or tasks breaks anything"""


import pybullet as p
import pybullet_data
import numpy as np
import time

class CollisionDetector:
    """External collision detection algorithm using raycasting"""
    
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
        # Convert quaternion to euler angles to get robot's heading
        euler = p.getEulerFromQuaternion(robot_orientation)
        yaw = euler[2]  # Rotation around z-axis
        
        detections = []
        
        # Cast multiple rays in a fan pattern
        for i in range(self.num_rays):
            if self.num_rays == 1:
                angle_offset = 0
            else:
                angle_offset = -self.ray_angle_range/2 + (i * self.ray_angle_range / (self.num_rays - 1))
            
            ray_angle = yaw + angle_offset
            
            # Calculate ray endpoint
            ray_end = [
                robot_pos[0] + self.ray_length * np.cos(ray_angle),
                robot_pos[1] + self.ray_length * np.sin(ray_angle),
                robot_pos[2]
            ]
            
            # Perform raycast
            result = p.rayTest(robot_pos, ray_end)
            
            # Extract hit information
            hit_object_id = result[0][0]
            hit_fraction = result[0][2]  # Fraction of ray length where hit occurred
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


class RobotSimulation:
    """Main simulation class"""
    
    def __init__(self):
        # Connect to PyBullet
        self.physics_client = p.connect(p.GUI)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -10)
        
        # Load ground plane
        self.plane_id = p.loadURDF("plane.urdf")
        
        # Navigation target positions (matching image layout)
        self.start_pos = [-14.5, -14.5, 0.75]  # Bottom-left (robot start)
        self.target_pos = [10.25, 8.25, 0.5]   # Between Obstacles 3 and 4 (closest cylinders)

        # Create robot (simple box) at starting position
        self.robot_id = self.create_robot(self.start_pos)
        
        # Create obstacles
        self.obstacles = self.create_obstacles()

        # Create target marker
        self.target_marker = self.create_target_marker()

        # Initialize collision detector
        self.detector = CollisionDetector(num_rays=7, ray_length=5.0, ray_angle_range=90)
        
        # Camera setup for larger 72×72 inch environment
        self.camera_distance = 50.0  # Increased from 40.0
        self.camera_yaw = 45
        self.camera_pitch = -45
        self.camera_target = [0, 0, 0]
        self.follow_mode = False
        p.resetDebugVisualizerCamera(
            cameraDistance=self.camera_distance,
            cameraYaw=self.camera_yaw,
            cameraPitch=self.camera_pitch,
            cameraTargetPosition=self.camera_target
        )
        
        # Bug2 algorithm parameters
        self.world_size_x = 18.0  # Half-width (36 total width = 72 inches)
        self.world_size_y = 18.0  # Half-height (36 total height = 72 inches)
        self.autonomous_mode = False

        # Bug2 state machine
        self.bug2_state = "GO_TO_GOAL"  # States: GO_TO_GOAL, WALL_FOLLOW, RANDOM_SEARCH
        self.m_line_start = None  # Start point for m-line
        self.m_line_goal = None   # Goal point for m-line
        self.leave_point = None   # Point where robot left m-line
        self.leave_distance = None  # Distance to goal when leaving m-line
        self.hit_point = None     # Point where robot hit obstacle
        self.wall_follow_direction = None  # "LEFT" or "RIGHT"

        # Target search parameters
        self.detection_range = 4.0  # Goal radius (~3.0) + 1.0 unit zone around goal
        self.target_found = False

        # Timeout for random search
        self.start_time = None
        self.timeout_duration = 150.0  # 150 seconds (increased from 60)
        self.timed_out = False

        # Random search parameters
        self.random_turn_timer = 0
        self.random_turn_duration = 0
        
    def create_robot(self, position):
        """Create a robot (3-inch diameter = 1.5 simulation units)"""
        robot_radius = 0.75  # Changed from 0.15 to match 3-inch diameter
        robot_height = 0.3

        # Visual shape
        visual_shape = p.createVisualShape(
            shapeType=p.GEOM_CYLINDER,
            radius=robot_radius,
            length=robot_height,
            rgbaColor=[0.2, 0.6, 0.8, 1.0]
        )

        # Collision shape
        collision_shape = p.createCollisionShape(
            shapeType=p.GEOM_CYLINDER,
            radius=robot_radius,
            height=robot_height
        )

        # Create multi-body
        robot_id = p.createMultiBody(
            baseMass=1.0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=position
        )

        return robot_id
    
    def create_obstacles(self):
        """Generate random obstacles in the world"""
        obstacles = []
        
        # Create walls around the area (72×72 inch zone = 36×36 simulation units)
        wall_thickness = 0.5
        wall_height = 2.0
        wall_specs = [
            ([0, 18.0, wall_height/2], [18.5, wall_thickness/2, wall_height/2]),   # Top wall
            ([0, -18.0, wall_height/2], [18.5, wall_thickness/2, wall_height/2]),  # Bottom wall
            ([18.0, 0, wall_height/2], [wall_thickness/2, 18.5, wall_height/2]),   # Right wall
            ([-18.0, 0, wall_height/2], [wall_thickness/2, 18.5, wall_height/2])   # Left wall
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
                baseMass=0,  # Static object
                baseCollisionShapeIndex=collision_shape,
                baseVisualShapeIndex=visual_shape,
                basePosition=pos
            )
            obstacles.append(obstacle_id)
        
        # Create obstacles matching image0 (16).jpeg layout

        # Obstacle 1a: Left circle of dumbbell (center area)
        visual_shape = p.createVisualShape(
            shapeType=p.GEOM_CYLINDER,
            radius=2.0,  # 8-inch diameter
            length=1.0,
            rgbaColor=[0.8, 0.3, 0.3, 1.0]
        )
        collision_shape = p.createCollisionShape(
            shapeType=p.GEOM_CYLINDER,
            radius=2.0,
            height=1.0
        )
        obstacle_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=[-0.5, 2.0, 0.5]
        )
        obstacles.append(obstacle_id)

        # Obstacle 1b: Right circle of dumbbell
        visual_shape = p.createVisualShape(
            shapeType=p.GEOM_CYLINDER,
            radius=2.0,
            length=1.0,
            rgbaColor=[0.8, 0.3, 0.3, 1.0]
        )
        collision_shape = p.createCollisionShape(
            shapeType=p.GEOM_CYLINDER,
            radius=2.0,
            height=1.0
        )
        obstacle_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=[3.5, -2.0, 0.5]
        )
        obstacles.append(obstacle_id)

        # Obstacle 1c: Connecting rectangle of dumbbell
        visual_shape = p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[3.0, 0.75, 0.5],  # 6×1.5×1.0
            rgbaColor=[0.8, 0.3, 0.3, 1.0]
        )
        collision_shape = p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[3.0, 0.75, 0.5]
        )
        # Position between two circles, rotated ~-30 degrees
        rotation = p.getQuaternionFromEuler([0, 0, np.radians(-30)])
        obstacle_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=[1.5, 0.0, 0.5],
            baseOrientation=rotation
        )
        obstacles.append(obstacle_id)

        # Obstacle 2: Standalone tilted rectangle (lower-left)
        visual_shape = p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[3.0, 2.0, 0.5],  # 6×4×1.0
            rgbaColor=[0.8, 0.3, 0.3, 1.0]
        )
        collision_shape = p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[3.0, 2.0, 0.5]
        )
        rotation = p.getQuaternionFromEuler([0, 0, np.radians(-30)])
        obstacle_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=[-7.0, -7.0, 0.5],
            baseOrientation=rotation
        )
        obstacles.append(obstacle_id)

        # Obstacle 3: Circle (upper area) - touching top (NW) side of goal
        visual_shape = p.createVisualShape(
            shapeType=p.GEOM_CYLINDER,
            radius=2.0,
            length=1.0,
            rgbaColor=[0.8, 0.3, 0.3, 1.0]
        )
        collision_shape = p.createCollisionShape(
            shapeType=p.GEOM_CYLINDER,
            radius=2.0,
            height=1.0
        )
        obstacle_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=[7.5, 11.0, 0.5]  # Touching NW (top) side of goal
        )
        obstacles.append(obstacle_id)

        # Obstacle 4: Circle (right side) - touching bottom (SE) side of goal
        visual_shape = p.createVisualShape(
            shapeType=p.GEOM_CYLINDER,
            radius=2.0,
            length=1.0,
            rgbaColor=[0.8, 0.3, 0.3, 1.0]
        )
        collision_shape = p.createCollisionShape(
            shapeType=p.GEOM_CYLINDER,
            radius=2.0,
            height=1.0
        )
        obstacle_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=[13.0, 5.5, 0.5]  # Touching SE (bottom) side of goal
        )
        obstacles.append(obstacle_id)
        
        return obstacles

    def create_target_marker(self):
        """Create a visual marker for the target position (between closest cylinders)"""
        # Goal marker: Tilted rectangle between Obstacles 3 and 4 (50% larger)
        visual_shape = p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[3.0, 1.875, 0.45],  # 6×3.75×0.9 (50% increase)
            rgbaColor=[0.2, 0.8, 0.2, 1.0]  # Green for goal
        )
        collision_shape = p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[3.0, 1.875, 0.45]
        )
        rotation = p.getQuaternionFromEuler([0, 0, np.radians(-45)])
        marker_id = p.createMultiBody(
            baseMass=0,  # Static object
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=[10.25, 8.25, 0.45],  # Adjusted Z for new height
            baseOrientation=rotation
        )

        return marker_id

    def move_robot(self, linear_vel, angular_vel):
        """Move the robot with given velocities"""
        pos, orn = p.getBasePositionAndOrientation(self.robot_id)
        euler = p.getEulerFromQuaternion(orn)
        yaw = euler[2]
        
        # Calculate new position
        new_pos = [
            pos[0] + linear_vel * np.cos(yaw) * 0.1,
            pos[1] + linear_vel * np.sin(yaw) * 0.1,
            pos[2]
        ]

        # Calculate new orientation
        new_yaw = yaw + angular_vel * 0.1
        new_orn = p.getQuaternionFromEuler([0, 0, new_yaw])
        
        p.resetBasePositionAndOrientation(self.robot_id, new_pos, new_orn)
    
    def visualize_rays(self, detections):
        """Draw debug lines for raycasts"""
        for detection in detections:
            if detection['hit']:
                # Red line to hit point
                p.addUserDebugLine(
                    detection['ray_start'],
                    detection['hit_position'],
                    lineColorRGB=[1, 0, 0],
                    lineWidth=2,
                    lifeTime=0.1
                )
            else:
                # Green line for clear path
                p.addUserDebugLine(
                    detection['ray_start'],
                    detection['ray_end'],
                    lineColorRGB=[0, 1, 0],
                    lineWidth=1,
                    lifeTime=0.1
                )
    
    def update_camera(self, keys):
        """Update camera position based on keyboard input"""
        camera_speed = 2.0
        zoom_speed = 2.0
        
        # Camera rotation
        if ord('i') in keys and keys[ord('i')] & p.KEY_IS_DOWN:
            self.camera_pitch = min(0, self.camera_pitch + camera_speed)
        if ord('k') in keys and keys[ord('k')] & p.KEY_IS_DOWN:
            self.camera_pitch = max(-89, self.camera_pitch - camera_speed)
        if ord('j') in keys and keys[ord('j')] & p.KEY_IS_DOWN:
            self.camera_yaw -= camera_speed
        if ord('l') in keys and keys[ord('l')] & p.KEY_IS_DOWN:
            self.camera_yaw += camera_speed
        
        # Camera zoom
        if ord('u') in keys and keys[ord('u')] & p.KEY_IS_DOWN:
            self.camera_distance = max(5, self.camera_distance - zoom_speed)
        if ord('o') in keys and keys[ord('o')] & p.KEY_IS_DOWN:
            self.camera_distance = min(100, self.camera_distance + zoom_speed)
        
        # Camera target follows robot
        if ord('f') in keys and keys[ord('f')] & p.KEY_IS_DOWN:
            robot_pos, _ = p.getBasePositionAndOrientation(self.robot_id)
            self.camera_target = list(robot_pos)
        
        # Apply camera settings
        p.resetDebugVisualizerCamera(
            cameraDistance=self.camera_distance,
            cameraYaw=self.camera_yaw,
            cameraPitch=self.camera_pitch,
            cameraTargetPosition=self.camera_target
        )
    
    def bug2_navigation(self, robot_pos, robot_orn, detections):
        """
        Bug2 algorithm navigation with timeout-based random search fallback

        Returns: (linear_vel, angular_vel)
        """
        linear_vel = 0
        angular_vel = 0

        # Check if goal is reached
        dx = self.target_pos[0] - robot_pos[0]
        dy = self.target_pos[1] - robot_pos[1]
        distance_to_goal = np.sqrt(dx**2 + dy**2)

        if distance_to_goal < self.detection_range:
            self.target_found = True
            return 0, 0

        # Check timeout (60 seconds)
        if self.start_time is not None:
            elapsed_time = time.time() - self.start_time
            if elapsed_time > self.timeout_duration and not self.timed_out:
                self.bug2_state = "RANDOM_SEARCH"
                self.timed_out = True

        # Get current orientation
        euler = p.getEulerFromQuaternion(robot_orn)
        current_yaw = euler[2]

        # Analyze obstacle detections
        front_rays = [d for d in detections if abs(d['angle_offset']) < 30]
        left_rays = [d for d in detections if 30 <= d['angle_offset'] <= 60]
        right_rays = [d for d in detections if -60 <= d['angle_offset'] <= -30]

        obstacle_ahead = any(d['hit'] and d['hit_distance'] < 2.0 for d in front_rays)
        obstacle_left = any(d['hit'] and d['hit_distance'] < 1.5 for d in left_rays)
        obstacle_right = any(d['hit'] and d['hit_distance'] < 1.5 for d in right_rays)

        min_left_dist = min([d['hit_distance'] for d in left_rays if d['hit']], default=999)
        min_right_dist = min([d['hit_distance'] for d in right_rays if d['hit']], default=999)

        # Calculate angle to goal
        angle_to_goal = np.arctan2(dy, dx)

        # Bug2 State Machine
        if self.bug2_state == "GO_TO_GOAL":
            if obstacle_ahead:
                # Hit an obstacle - switch to wall following
                self.bug2_state = "WALL_FOLLOW"
                self.hit_point = list(robot_pos[:2])
                self.leave_point = list(robot_pos[:2])
                self.leave_distance = distance_to_goal

                # Choose wall following direction (go towards side with more clearance)
                if min_left_dist > min_right_dist:
                    self.wall_follow_direction = "LEFT"
                else:
                    self.wall_follow_direction = "RIGHT"
            else:
                # Move toward goal
                yaw_error = self.normalize_angle(angle_to_goal - current_yaw)

                if abs(yaw_error) > 0.1:
                    angular_vel = 2.0 * np.sign(yaw_error)
                    linear_vel = 0.3
                else:
                    linear_vel = 1.0

        elif self.bug2_state == "WALL_FOLLOW":
            # Check if we can return to m-line
            # Calculate distance from current position to m-line
            dist_to_mline = self.distance_to_line(
                robot_pos[:2],
                self.m_line_start,
                self.m_line_goal
            )

            # Check if we should leave wall-following
            if (dist_to_mline < 0.3 and  # Close to m-line
                distance_to_goal < self.leave_distance - 0.5 and  # Closer than when we left
                not obstacle_ahead):  # Clear path ahead
                # Return to goal-directed mode
                self.bug2_state = "GO_TO_GOAL"
                self.leave_point = None
            else:
                # Continue wall following
                if self.wall_follow_direction == "LEFT":
                    # Follow wall on left side
                    if obstacle_ahead:
                        # Turn right sharply
                        angular_vel = -1.5
                        linear_vel = 0.2
                    elif min_left_dist < 0.8:
                        # Too close - turn right
                        angular_vel = -1.0
                        linear_vel = 0.5
                    elif min_left_dist > 1.2:
                        # Too far - turn left
                        angular_vel = 0.8
                        linear_vel = 0.5
                    else:
                        # Good distance - move forward with slight left bias
                        linear_vel = 0.7
                        angular_vel = 0.3
                else:
                    # Follow wall on right side
                    if obstacle_ahead:
                        # Turn left sharply
                        angular_vel = 1.5
                        linear_vel = 0.2
                    elif min_right_dist < 0.8:
                        # Too close - turn left
                        angular_vel = 1.0
                        linear_vel = 0.5
                    elif min_right_dist > 1.2:
                        # Too far - turn right
                        angular_vel = -0.8
                        linear_vel = 0.5
                    else:
                        # Good distance - move forward with slight right bias
                        linear_vel = 0.7
                        angular_vel = -0.3

        elif self.bug2_state == "RANDOM_SEARCH":
            # Random walk behavior
            self.random_turn_timer += 1

            if self.random_turn_timer > self.random_turn_duration:
                # Choose new random duration and direction
                self.random_turn_duration = np.random.randint(20, 100)
                self.random_turn_timer = 0

            if obstacle_ahead:
                # Turn away from obstacle
                if min_left_dist > min_right_dist:
                    angular_vel = 1.5
                else:
                    angular_vel = -1.5
                linear_vel = 0.2
            else:
                # Random movement
                angular_vel = np.random.uniform(-0.5, 0.5)
                linear_vel = 0.8

        return linear_vel, angular_vel

    def distance_to_line(self, point, line_start, line_end):
        """
        Calculate perpendicular distance from point to line segment

        Args:
            point: [x, y]
            line_start: [x, y]
            line_end: [x, y]

        Returns:
            Distance from point to line
        """
        px, py = point
        x1, y1 = line_start
        x2, y2 = line_end

        # Vector from line_start to line_end
        dx = x2 - x1
        dy = y2 - y1

        # If line segment is actually a point
        if dx == 0 and dy == 0:
            return np.sqrt((px - x1)**2 + (py - y1)**2)

        # Calculate perpendicular distance
        t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))

        # Closest point on line
        closest_x = x1 + t * dx
        closest_y = y1 + t * dy

        # Distance from point to closest point
        return np.sqrt((px - closest_x)**2 + (py - closest_y)**2)
    
    def normalize_angle(self, angle):
        """Normalize angle to [-pi, pi]"""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle
    
    def run(self):
        """Main simulation loop"""
        # Add control info
        p.addUserDebugText(
            "SPACE: Bug2 Navigation | Arrows/QE: Manual | IJKL: Camera | F: Follow",
            [0, 0, 5],
            textColorRGB=[1, 1, 1],
            textSize=1.2,
            lifeTime=0
        )
        
        while True:
            # Get keyboard input
            keys = p.getKeyboardEvents()
            
            # Toggle autonomous mode
            if ord(' ') in keys and keys[ord(' ')] & p.KEY_WAS_TRIGGERED:
                self.autonomous_mode = not self.autonomous_mode
                if self.autonomous_mode:
                    # Reset Bug2 parameters
                    self.bug2_state = "GO_TO_GOAL"
                    self.m_line_start = list(self.start_pos[:2])
                    self.m_line_goal = list(self.target_pos[:2])
                    self.leave_point = None
                    self.leave_distance = None
                    self.hit_point = None
                    self.wall_follow_direction = None
                    self.target_found = False
                    self.timed_out = False
                    self.start_time = time.time()  # Start timeout timer

                    # Reset robot to starting position
                    p.resetBasePositionAndOrientation(
                        self.robot_id,
                        self.start_pos,
                        p.getQuaternionFromEuler([0, 0, 0])
                    )
            
            # Update camera
            self.update_camera(keys)
            
            # Get robot position and orientation
            robot_pos, robot_orn = p.getBasePositionAndOrientation(self.robot_id)
            
            # Run collision detection algorithm
            detections = self.detector.detect_obstacles(robot_pos, robot_orn)
            
            # Determine velocities based on mode
            if self.autonomous_mode:
                if not self.target_found:
                    linear_vel, angular_vel = self.bug2_navigation(robot_pos, robot_orn, detections)
                else:
                    linear_vel = 0
                    angular_vel = 0
            else:
                # Manual control
                linear_vel = 0
                angular_vel = 0
                
                if p.B3G_UP_ARROW in keys and keys[p.B3G_UP_ARROW] & p.KEY_IS_DOWN:
                    linear_vel = 1
                if p.B3G_DOWN_ARROW in keys and keys[p.B3G_DOWN_ARROW] & p.KEY_IS_DOWN:
                    linear_vel = -1
                if ord('q') in keys and keys[ord('q')] & p.KEY_IS_DOWN:
                    angular_vel = 1
                if ord('e') in keys and keys[ord('e')] & p.KEY_IS_DOWN:
                    angular_vel = -1
            
            # Move robot
            self.move_robot(linear_vel, angular_vel)
            
            # Visualize rays
            self.visualize_rays(detections)

            # Draw m-line (line from start to goal)
            if self.autonomous_mode and self.m_line_start and self.m_line_goal:
                # Draw m-line in blue
                start_3d = self.m_line_start + [0.5]
                goal_3d = self.m_line_goal + [0.5]
                p.addUserDebugLine(
                    start_3d,
                    goal_3d,
                    lineColorRGB=[0, 0, 1],  # Blue line
                    lineWidth=2,
                    lifeTime=0.1
                )

                # Draw current state indicator
                state_color = [0, 1, 0] if self.bug2_state == "GO_TO_GOAL" else [1, 0, 0] if self.bug2_state == "WALL_FOLLOW" else [1, 1, 0]
                p.addUserDebugLine(
                    robot_pos,
                    [robot_pos[0], robot_pos[1], robot_pos[2] + 1.0],
                    lineColorRGB=state_color,
                    lineWidth=3,
                    lifeTime=0.1
                )

            # Draw line to target when within detection range and display goal reached message
            if self.autonomous_mode:
                dx = self.target_pos[0] - robot_pos[0]
                dy = self.target_pos[1] - robot_pos[1]
                distance_to_target = np.sqrt(dx**2 + dy**2)

                # If target is within detection range, show connection
                if distance_to_target < self.detection_range:
                    p.addUserDebugLine(
                        robot_pos,
                        self.target_pos,
                        lineColorRGB=[1, 1, 0],  # Yellow line
                        lineWidth=3,
                        lifeTime=0.1
                    )

                    # Display "GOAL REACHED!" message when within 1 unit
                    p.addUserDebugText(
                        "GOAL REACHED!",
                        [robot_pos[0], robot_pos[1], robot_pos[2] + 2.0],
                        textColorRGB=[0, 1, 0],  # Green text
                        textSize=2.5,
                        lifeTime=0.1
                    )

            # Step simulation
            p.stepSimulation()
            time.sleep(1./240.)


if __name__ == "__main__":
    sim = RobotSimulation()
    sim.run()