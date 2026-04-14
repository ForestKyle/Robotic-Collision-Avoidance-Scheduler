# CS1651 Final Project - Robot Navigation Simulation

A PyBullet-based robot simulation featuring autonomous navigation using the Random Walk pathfinding algorithm with raycasting collision detection.

## Overview

This project implements a 3D physics simulation of a mobile robot navigating through a 72�72 inch obstacle course. The robot can operate in both manual and autonomous modes, utilizing the Random Walk algorithm for obstacle avoidance and.

## Features

- **Random_Walk Pathfinding Algorithm**: Implements a Random Walk Algorithm:
  - Find Random Directions
  - if stuck choice unused direction

- **Raycasting Collision Detection**: Multiple rays cast in a fan pattern to detect obstacles in the robot's path

- **Dual Control Modes**:
  - Manual control with keyboard
  - Autonomous navigation with Random Walk

- **Real-time Visualization**:
  - Debug rays showing collision detection
  - M-line visualization (start-to-goal path)
  - State indicator showing current navigation mode
  - Goal reached notification

- **Interactive Camera**: Full camera control for viewing from different angles

## Requirements

- Python 3.x
- PyBullet
- NumPy

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd CS1651-Final-Project
```

2. Create and activate virtual environment:
```bash
python -m venv env

# Windows
.\env\Scripts\activate

# Mac/Linux
source env/bin/activate
```

3. Install dependencies:
```bash
pip install pybullet numpy
```

## Usage

### Running the Main Simulation

```bash
python auto_sim.py
```

This launches the main Random Walk navigation simulation with the full obstacle course.

### Running the Collision Detection Demo

```bash
python fin_simulation.py
```

This runs a simpler simulation demonstrating the raycasting collision detection system.

## Controls

### Robot Control
- **SPACE**: Toggle Random Walk autonomous navigation mode
- **Up Arrow**: Move forward (manual mode)
- **Down Arrow**: Move backward (manual mode)
- **Q**: Rotate left (manual mode)
- **E**: Rotate right (manual mode)

### Camera Control
- **I**: Pitch camera up
- **K**: Pitch camera down
- **J**: Rotate camera left (yaw)
- **L**: Rotate camera right (yaw)
- **U**: Zoom in
- **O**: Zoom out
- **F**: Follow robot (center camera on robot)


### File Descriptions

#### auto_sim.py (Main Simulation)
The primary simulation file containing:
- `CollisionDetector` class: Raycasting-based obstacle detection
- `RobotSimulation` class: Main simulation orchestration
  - Robot creation and control
  - Random Walk navigation algorithm implementation
  - Environment setup (walls, obstacles, goal marker)
  - Visualization and camera management
  - Main simulation loop

**Environment Details:**
- World Size: 72�72 inches (18�18 units in simulation)
- Robot: Cylindrical shape (3-inch diameter)
- Obstacles: Dumbbell-shaped obstacle + standalone barriers
- Start Position: Bottom-left corner (-14.5, -14.5)
- Goal Position: Between obstacles 3 and 4 (10.25, 8.25)

#### fin_simulation.py
A simplified simulation demonstrating the collision detection system with basic obstacle avoidance.

## How It Works


### Collision Detection

The `CollisionDetector` uses PyBullet's raycasting API to detect obstacles:
- 7 rays cast in a 90-degree arc in front of the robot
- 5-unit ray length
- Returns hit distance and position for each ray
- Red lines indicate hits, green lines indicate clear paths

### State Visualization

A colored line above the robot indicates current state:
- **Green**: GO_TO_GOAL (moving toward target)
- **Red**: WALL_FOLLOW (following obstacle boundary)
- **Yellow**: RANDOM_SEARCH (exploring)

## Course Information

**Course**: CS1651 - Advanced Robotics
**Project**: Final Project - Autonomous Navigation
**Institution**: [University Name]

## Development Notes

See [Notes.txt](Notes.txt) for development notes and observations.

## Acknowledgments

- PyBullet physics simulation library
- Random Walk Algorithm Documentations
