"""
Robot control wrapper for AlphaBot2.
Provides unified interface for motor control and sensor reading.
Uses vision-based depth estimation instead of ultrasonic sensors.
"""

import sys
import os

# Add AlphaBot2 demo path for hardware modules
ALPHABOT_PATH = os.path.join(
    os.path.dirname(__file__),
    '../../AlphaBot2-Demo/RaspberryPi/AlphaBot2/python'
)
sys.path.insert(0, ALPHABOT_PATH)

# Import hardware modules
from AlphaBot2 import AlphaBot2
from PCA9685 import PCA9685
import RPi.GPIO as GPIO

# LED strip (WS2812 NeoPixel)
try:
    from rpi_ws281x import Adafruit_NeoPixel, Color
    LED_AVAILABLE = True
except ImportError:
    LED_AVAILABLE = False

# LED configuration
LED_COUNT = 4
LED_PIN = 18
LED_FREQ_HZ = 800000
LED_DMA = 5
LED_BRIGHTNESS = 50  # Default reduced for power savings (was 255)
LED_INVERT = False
LED_CHANNEL = 0


class Robot:
    """Wrapper for AlphaBot2 robot control with sensor interfaces."""

    # IR obstacle sensor pins
    DR = 16
    DL = 19

    def __init__(self):
        """Initialize robot controller."""
        self._init_hardware()
        # Center camera on startup
        self.set_camera_angle(27, 123)

    def _init_hardware(self):
        """Initialize hardware components."""
        # Initialize motor controller first - it sets up GPIO mode and PWM
        self.bot = AlphaBot2()

        # Initialize sensor GPIO after motor PWM is set up
        GPIO.setup(self.DR, GPIO.IN, pull_up_down=GPIO.PUD_UP)
        GPIO.setup(self.DL, GPIO.IN, pull_up_down=GPIO.PUD_UP)

        # Initialize servo controller for camera pan/tilt
        self.pwm = PCA9685()
        self.pwm.setPWMFreq(50)

        # Initialize LEDs
        self._init_leds()

    def _init_leds(self):
        """Initialize WS2812 NeoPixel LEDs."""
        self.strip = None
        if LED_AVAILABLE:
            try:
                self.strip = Adafruit_NeoPixel(
                    LED_COUNT, LED_PIN, LED_FREQ_HZ,
                    LED_DMA, LED_INVERT, LED_BRIGHTNESS, LED_CHANNEL
                )
                self.strip.begin()
                self.leds_off()
            except Exception:
                self.strip = None

    def set_speed(self, left: int, right: int):
        """
        Set motor speeds.

        Args:
            left: Left motor speed (-100 to 100)
            right: Right motor speed (-100 to 100)
        """
        # Negate values because setMotor has inverted direction logic
        self.bot.setMotor(-left, -right)

    def stop(self):
        """Stop all motors."""
        self.bot.stop()

    def forward(self, speed: int = 15):
        """Move forward at given speed."""
        self.set_speed(speed, speed)

    def backward(self, speed: int = 15):
        """Move backward at given speed."""
        self.set_speed(-speed, -speed)

    def turn_left(self, speed: int = 15):
        """Turn left in place."""
        self.set_speed(-speed, speed)

    def turn_right(self, speed: int = 15):
        """Turn right in place."""
        self.set_speed(speed, -speed)

    def get_ir_obstacles(self) -> tuple:
        """
        Get IR obstacle sensor readings.

        Returns:
            Tuple of (left_obstacle, right_obstacle) booleans
        """
        left = GPIO.input(self.DL) == 0
        right = GPIO.input(self.DR) == 0
        return (left, right)

    def reset_ir_sensors(self):
        """Reset IR sensor GPIO pins to clear stuck state."""
        import time
        # Temporarily set as output, pull low, then restore as input
        for pin in [self.DL, self.DR]:
            GPIO.setup(pin, GPIO.OUT)
            GPIO.output(pin, GPIO.LOW)
            time.sleep(0.01)  # 10ms
            GPIO.setup(pin, GPIO.IN, pull_up_down=GPIO.PUD_UP)
        time.sleep(0.01)  # Let sensors stabilize

    def set_camera_angle(self, pan: int = 90, tilt: int = 90):
        """
        Set camera servo angles.

        Args:
            pan: Horizontal angle (0-180)
            tilt: Vertical angle (0-180)
        """
        # Convert angle to pulse width (500-2500)
        pan_pulse = int(500 + pan * 2000 / 180)
        tilt_pulse = int(500 + tilt * 2000 / 180)

        self.pwm.setServoPulse(0, pan_pulse)
        self.pwm.setServoPulse(1, tilt_pulse)

    def get_motor_speeds(self) -> tuple:
        """Get current motor speeds (for state estimation)."""
        # Real hardware doesn't have encoders, return commanded speeds
        return (0, 0)

    # LED Control Methods

    def set_leds(self, r: int, g: int, b: int):
        """Set all LEDs to same color (RGB 0-255)."""
        if self.strip is None:
            return
        color = Color(r, g, b)
        for i in range(LED_COUNT):
            self.strip.setPixelColor(i, color)
        self.strip.show()

    def leds_off(self):
        """Turn off all LEDs."""
        self.set_leds(0, 0, 0)

    def leds_success(self):
        """Green LEDs - target reached."""
        self.set_leds(0, 255, 0)

    def leds_flash_success(self, flashes: int = 5, delay: float = 0.2):
        """Flash green LEDs to indicate target reached."""
        import time
        for _ in range(flashes):
            self.set_leds(0, 255, 0)
            time.sleep(delay)
            self.leds_off()
            time.sleep(delay)
        self.set_leds(0, 255, 0)  # End with green on

    def leds_searching(self):
        """Blue LEDs - searching for target."""
        self.set_leds(0, 0, 255)

    def leds_navigating(self):
        """Yellow LEDs - navigating to target."""
        self.set_leds(255, 255, 0)

    def leds_avoiding(self):
        """Red LEDs - avoiding obstacle."""
        self.set_leds(255, 0, 0)

    def set_led_brightness(self, brightness: int):
        """
        Set LED strip brightness.

        Args:
            brightness: Brightness level (0-255)
        """
        if self.strip is not None:
            self.strip.setBrightness(min(255, max(0, brightness)))
            self.strip.show()

    def get_led_brightness(self) -> int:
        """Get current LED brightness level."""
        if self.strip is not None:
            return self.strip.getBrightness()
        return 0

    def cleanup(self):
        """Clean up GPIO resources."""
        self.stop()
        self.leds_off()
        GPIO.cleanup()
