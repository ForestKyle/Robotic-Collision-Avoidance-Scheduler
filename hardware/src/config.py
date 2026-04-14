"""
Power configuration system for the robot.

Provides predefined power profiles (PERFORMANCE, BALANCED, POWER_SAVER)
that control vision processing rate, camera resolution, LED brightness,
and motor speeds to optimize for battery life or responsiveness.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class PowerProfile(Enum):
    """Power consumption profiles."""
    PERFORMANCE = "performance"  # Maximum responsiveness, higher power
    BALANCED = "balanced"        # Good balance of power and performance
    POWER_SAVER = "power_saver"  # Maximum battery life


@dataclass
class VisionConfig:
    """Vision system configuration."""
    frame_rate_hz: float = 5.0          # Target frame rate
    period_ms: float = 200.0            # Task period (1000 / frame_rate_hz)
    resolution_width: int = 320         # Camera resolution width
    resolution_height: int = 240        # Camera resolution height
    adaptive_framerate: bool = True     # Adjust rate based on navigation state
    idle_frame_rate_hz: float = 2.0     # Frame rate when idle/reached
    active_frame_rate_hz: float = 7.0   # Frame rate when navigating/searching
    enable_object_detection: bool = True
    enable_aruco_detection: bool = True
    enable_depth_estimation: bool = True
    object_confidence_threshold: float = 0.5


@dataclass
class HardwareConfig:
    """Hardware power configuration."""
    led_brightness: int = 50            # LED brightness (0-255)
    navigation_speed: int = 15          # Motor speed when navigating (0-100)
    search_speed: int = 12              # Motor speed when searching (0-100)
    random_walk_speed: int = 12         # Motor speed for random walk (0-100)
    enable_camera_sleep: bool = True    # Sleep camera when not needed
    servo_idle_disable: bool = False    # Disable servo when not moving


@dataclass
class PowerConfig:
    """Combined power configuration."""
    profile: PowerProfile
    vision: VisionConfig
    hardware: HardwareConfig

    @property
    def name(self) -> str:
        return self.profile.value


# Predefined power profiles
PROFILES = {
    PowerProfile.PERFORMANCE: PowerConfig(
        profile=PowerProfile.PERFORMANCE,
        vision=VisionConfig(
            frame_rate_hz=10.0,
            period_ms=100.0,
            resolution_width=640,
            resolution_height=480,
            adaptive_framerate=False,
            idle_frame_rate_hz=10.0,
            active_frame_rate_hz=10.0,
        ),
        hardware=HardwareConfig(
            led_brightness=255,
            navigation_speed=15,
            search_speed=11,
            random_walk_speed=11,
            enable_camera_sleep=False,
        ),
    ),
    PowerProfile.BALANCED: PowerConfig(
        profile=PowerProfile.BALANCED,
        vision=VisionConfig(
            frame_rate_hz=5.0,
            period_ms=200.0,
            resolution_width=320,
            resolution_height=240,
            adaptive_framerate=True,
            idle_frame_rate_hz=2.0,
            active_frame_rate_hz=7.0,
        ),
        hardware=HardwareConfig(
            led_brightness=50,
            navigation_speed=11,
            search_speed=9,
            random_walk_speed=9,
            enable_camera_sleep=True,
        ),
    ),
    PowerProfile.POWER_SAVER: PowerConfig(
        profile=PowerProfile.POWER_SAVER,
        vision=VisionConfig(
            frame_rate_hz=3.0,
            period_ms=333.0,
            resolution_width=320,
            resolution_height=240,
            adaptive_framerate=True,
            idle_frame_rate_hz=1.0,
            active_frame_rate_hz=5.0,
        ),
        hardware=HardwareConfig(
            led_brightness=20,
            navigation_speed=9,
            search_speed=8,
            random_walk_speed=8,
            enable_camera_sleep=True,
            servo_idle_disable=True,
        ),
    ),
}


def get_config(profile: PowerProfile = PowerProfile.BALANCED) -> PowerConfig:
    """
    Get power configuration for the specified profile.

    Args:
        profile: PowerProfile enum value

    Returns:
        PowerConfig with vision and hardware settings
    """
    return PROFILES[profile]


def get_config_by_name(name: str) -> Optional[PowerConfig]:
    """
    Get power configuration by profile name string.

    Args:
        name: Profile name ("performance", "balanced", "power_saver")

    Returns:
        PowerConfig or None if name not found
    """
    try:
        profile = PowerProfile(name.lower())
        return get_config(profile)
    except ValueError:
        return None


# Default configuration
DEFAULT_PROFILE = PowerProfile.BALANCED
