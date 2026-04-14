"""
Comprehensive Centralized Debugging and Logging System

This module provides multi-level logging with colors, module-specific loggers,
structured logging with context, multiple output destinations, performance
profiling decorators, and debug modes.

Usage:
    from utils.debug_logger import get_logger, profile_function

    logger = get_logger(__name__)
    logger.debug("Debug message")
    logger.info("Info message")

    @profile_function
    def my_function():
        pass
"""

import logging
import os
import sys
import time
import threading
import traceback
import inspect
import functools
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, Optional, Callable
from logging.handlers import RotatingFileHandler
from contextlib import contextmanager
import json


# ============================================================================
# ANSI Color Codes for Terminal Output
# ============================================================================

class Colors:
    """ANSI color codes for terminal output"""
    RESET = '\033[0m'
    BOLD = '\033[1m'

    # Regular colors
    BLACK = '\033[30m'
    RED = '\033[31m'
    GREEN = '\033[32m'
    YELLOW = '\033[33m'
    BLUE = '\033[34m'
    MAGENTA = '\033[35m'
    CYAN = '\033[36m'
    WHITE = '\033[37m'
    GRAY = '\033[90m'

    # Bold colors
    BOLD_RED = '\033[1;31m'
    BOLD_GREEN = '\033[1;32m'
    BOLD_YELLOW = '\033[1;33m'
    BOLD_BLUE = '\033[1;34m'


# ============================================================================
# Debug Levels and Configuration
# ============================================================================

class DebugLevel:
    """Debug level constants"""
    VERBOSE = 0  # All debug messages
    NORMAL = 1   # Info and above
    QUIET = 2    # Warnings and above
    SILENT = 3   # Errors only


# Get debug level from environment variable
DEBUG_LEVEL_MAP = {
    'VERBOSE': DebugLevel.VERBOSE,
    'NORMAL': DebugLevel.NORMAL,
    'QUIET': DebugLevel.QUIET,
    'SILENT': DebugLevel.SILENT
}

_DEBUG_LEVEL = DEBUG_LEVEL_MAP.get(
    os.environ.get('DEBUG_LEVEL', 'SILENT').upper(),
    DebugLevel.SILENT
)


# ============================================================================
# Custom Formatter with Colors and Context
# ============================================================================

class ColoredFormatter(logging.Formatter):
    """
    Custom formatter that adds colors and structured context to log messages
    """

    LEVEL_COLORS = {
        logging.DEBUG: Colors.GRAY,
        logging.INFO: Colors.BLUE,
        logging.WARNING: Colors.YELLOW,
        logging.ERROR: Colors.RED,
        logging.CRITICAL: Colors.BOLD_RED,
    }

    def __init__(self, colored=True, include_context=True):
        self.colored = colored
        self.include_context = include_context

        # Format with milliseconds, module, function, line, thread
        fmt = '%(asctime)s.%(msecs)03d | %(levelname)-8s | %(name)s'
        if include_context:
            fmt += ' | %(funcName)s:%(lineno)d | Thread-%(thread)d'
        fmt += ' | %(message)s'

        super().__init__(fmt=fmt, datefmt='%Y-%m-%d %H:%M:%S')

    def format(self, record):
        if self.colored and sys.stderr.isatty():
            # Add color to level name
            levelname = record.levelname
            color = self.LEVEL_COLORS.get(record.levelno, '')
            record.levelname = f"{color}{levelname}{Colors.RESET}"

            # Format the message
            formatted = super().format(record)

            # Reset levelname for other handlers
            record.levelname = levelname

            return formatted
        else:
            return super().format(record)


class FileFormatter(logging.Formatter):
    """
    Formatter for file output without colors
    """

    def __init__(self, include_context=True):
        fmt = '%(asctime)s.%(msecs)03d | %(levelname)-8s | %(name)s'
        if include_context:
            fmt += ' | %(funcName)s:%(lineno)d | Thread-%(thread)d'
        fmt += ' | %(message)s'

        super().__init__(fmt=fmt, datefmt='%Y-%m-%d %H:%M:%S')


# ============================================================================
# Logger Manager
# ============================================================================

class LoggerManager:
    """
    Manages all loggers and their configurations
    """

    def __init__(self):
        self._loggers: Dict[str, logging.Logger] = {}
        self._log_dir = Path(__file__).parent.parent.parent / 'logs'
        self._log_dir.mkdir(parents=True, exist_ok=True)

        # Create handlers
        self._console_handler = self._create_console_handler()
        self._file_handler = self._create_file_handler('debug.log')
        self._error_handler = self._create_error_handler('errors.log')
        self._performance_handler = self._create_file_handler('performance.log')

        # Silence root logger to prevent console spam
        logging.getLogger().setLevel(logging.CRITICAL)
        # Redirect any root logger output to file only
        logging.basicConfig(
            level=logging.WARNING,
            format='%(asctime)s | %(name)s | %(message)s',
            handlers=[self._file_handler]
        )

        # Lock for thread safety
        self._lock = threading.Lock()

    def _create_console_handler(self) -> logging.Handler:
        """Create colored console handler"""
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(ColoredFormatter(colored=True, include_context=True))

        # Set level based on debug mode
        if _DEBUG_LEVEL == DebugLevel.VERBOSE:
            handler.setLevel(logging.DEBUG)
        elif _DEBUG_LEVEL == DebugLevel.NORMAL:
            handler.setLevel(logging.INFO)
        elif _DEBUG_LEVEL == DebugLevel.QUIET:
            handler.setLevel(logging.WARNING)
        else:  # SILENT
            handler.setLevel(logging.ERROR)

        return handler

    def _create_file_handler(self, filename: str) -> logging.Handler:
        """Create rotating file handler"""
        filepath = self._log_dir / filename
        handler = RotatingFileHandler(
            filepath,
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5,
            encoding='utf-8'
        )
        handler.setFormatter(FileFormatter(include_context=True))
        handler.setLevel(logging.DEBUG)
        return handler

    def _create_error_handler(self, filename: str) -> logging.Handler:
        """Create error-only file handler"""
        filepath = self._log_dir / filename
        handler = RotatingFileHandler(
            filepath,
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5,
            encoding='utf-8'
        )
        handler.setFormatter(FileFormatter(include_context=True))
        handler.setLevel(logging.ERROR)
        return handler

    def get_logger(self, name: str) -> logging.Logger:
        """
        Get or create a logger with the given name

        Args:
            name: Logger name (typically __name__ of the module)

        Returns:
            Configured logger instance
        """
        with self._lock:
            if name in self._loggers:
                return self._loggers[name]

            # Create new logger
            logger = logging.getLogger(name)
            logger.setLevel(logging.DEBUG)
            logger.propagate = False

            # Add handlers
            logger.addHandler(self._console_handler)
            logger.addHandler(self._file_handler)
            logger.addHandler(self._error_handler)

            # Add performance handler only for specific modules
            if any(prefix in name for prefix in ['vision', 'scheduler', 'navigation', 'robot']):
                logger.addHandler(self._performance_handler)

            self._loggers[name] = logger
            return logger

    def get_performance_logger(self, name: str) -> logging.Logger:
        """
        Get a dedicated performance logger

        Args:
            name: Logger name

        Returns:
            Performance logger instance
        """
        perf_name = f"performance.{name}"
        with self._lock:
            if perf_name in self._loggers:
                return self._loggers[perf_name]

            logger = logging.getLogger(perf_name)
            logger.setLevel(logging.DEBUG)
            logger.propagate = False
            logger.addHandler(self._performance_handler)

            self._loggers[perf_name] = logger
            return logger


# Global logger manager instance
_manager = LoggerManager()


# ============================================================================
# Public API Functions
# ============================================================================

def get_logger(name: str) -> logging.Logger:
    """
    Get a logger for the given module

    Args:
        name: Module name (typically __name__)

    Returns:
        Configured logger instance

    Example:
        >>> from utils.debug_logger import get_logger
        >>> logger = get_logger(__name__)
        >>> logger.info("Application started")
    """
    return _manager.get_logger(name)


def set_debug_level(level: int):
    """
    Set the global debug level

    Args:
        level: One of DebugLevel constants
    """
    global _DEBUG_LEVEL
    _DEBUG_LEVEL = level

    # Update console handler level
    if level == DebugLevel.VERBOSE:
        _manager._console_handler.setLevel(logging.DEBUG)
    elif level == DebugLevel.NORMAL:
        _manager._console_handler.setLevel(logging.INFO)
    elif level == DebugLevel.QUIET:
        _manager._console_handler.setLevel(logging.WARNING)
    else:  # SILENT
        _manager._console_handler.setLevel(logging.ERROR)


# ============================================================================
# Performance Profiling
# ============================================================================

class WCETTracker:
    """Tracks worst-case execution time for functions"""

    def __init__(self):
        self._wcet: Dict[str, float] = {}
        self._lock = threading.Lock()

    def update(self, name: str, execution_time: float):
        """Update WCET for a function"""
        with self._lock:
            if name not in self._wcet or execution_time > self._wcet[name]:
                self._wcet[name] = execution_time

    def get(self, name: str) -> Optional[float]:
        """Get WCET for a function"""
        with self._lock:
            return self._wcet.get(name)

    def get_all(self) -> Dict[str, float]:
        """Get all WCET data"""
        with self._lock:
            return self._wcet.copy()


_wcet_tracker = WCETTracker()


def profile_function(func: Callable) -> Callable:
    """
    Decorator to profile function execution time

    Args:
        func: Function to profile

    Returns:
        Wrapped function that logs execution time

    Example:
        >>> @profile_function
        >>> def my_function():
        >>>     # Do work
        >>>     pass
    """
    logger = _manager.get_performance_logger(func.__module__)

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        try:
            result = func(*args, **kwargs)
            return result
        finally:
            end_time = time.perf_counter()
            execution_time = (end_time - start_time) * 1000  # Convert to ms
            logger.info(
                f"{func.__module__}.{func.__name__} executed in {execution_time:.3f}ms"
            )

    return wrapper


def profile_wcet(func: Callable) -> Callable:
    """
    Decorator to track worst-case execution time

    Args:
        func: Function to profile

    Returns:
        Wrapped function that tracks WCET

    Example:
        >>> @profile_wcet
        >>> def critical_function():
        >>>     # Do time-critical work
        >>>     pass
    """
    logger = _manager.get_performance_logger(func.__module__)
    func_name = f"{func.__module__}.{func.__name__}"

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        try:
            result = func(*args, **kwargs)
            return result
        finally:
            end_time = time.perf_counter()
            execution_time = (end_time - start_time) * 1000  # Convert to ms

            # Update WCET
            _wcet_tracker.update(func_name, execution_time)
            wcet = _wcet_tracker.get(func_name)

            logger.info(
                f"{func_name} executed in {execution_time:.3f}ms (WCET: {wcet:.3f}ms)"
            )

    return wrapper


@contextmanager
def profile_block(name: str, logger: Optional[logging.Logger] = None):
    """
    Context manager for timing code blocks

    Args:
        name: Name of the block being profiled
        logger: Logger to use (optional)

    Example:
        >>> with profile_block("image_processing"):
        >>>     # Process image
        >>>     pass
    """
    if logger is None:
        logger = _manager.get_performance_logger(__name__)

    start_time = time.perf_counter()
    try:
        yield
    finally:
        end_time = time.perf_counter()
        execution_time = (end_time - start_time) * 1000  # Convert to ms
        logger.info(f"{name} executed in {execution_time:.3f}ms")


def get_wcet_stats() -> Dict[str, float]:
    """
    Get all worst-case execution time statistics

    Returns:
        Dictionary mapping function names to their WCET in milliseconds
    """
    return _wcet_tracker.get_all()


# ============================================================================
# Utility Functions for Domain-Specific Logging
# ============================================================================

def log_frame_info(logger: logging.Logger, frame: Any, frame_number: Optional[int] = None):
    """
    Log camera frame details

    Args:
        logger: Logger instance
        frame: Frame object (numpy array or similar)
        frame_number: Optional frame number
    """
    try:
        if hasattr(frame, 'shape'):
            height, width = frame.shape[:2]
            channels = frame.shape[2] if len(frame.shape) > 2 else 1
            dtype = frame.dtype

            frame_info = f"Frame"
            if frame_number is not None:
                frame_info += f" #{frame_number}"
            frame_info += f": {width}x{height}, {channels} channels, dtype={dtype}"

            if hasattr(frame, 'nbytes'):
                size_mb = frame.nbytes / (1024 * 1024)
                frame_info += f", size={size_mb:.2f}MB"

            logger.debug(frame_info)
        else:
            logger.debug(f"Frame type: {type(frame)}")
    except Exception as e:
        logger.error(f"Error logging frame info: {e}", exc_info=True)


def log_detection_results(logger: logging.Logger, detections: Any, frame_time: Optional[float] = None):
    """
    Log detection details

    Args:
        logger: Logger instance
        detections: Detection results (dict, list, or custom object)
        frame_time: Optional frame timestamp
    """
    try:
        msg = "Detection results"
        if frame_time is not None:
            msg += f" at t={frame_time:.3f}s"

        if isinstance(detections, dict):
            msg += f": {len(detections)} objects detected"
            for obj_type, count in detections.items():
                if isinstance(count, int):
                    msg += f"\n  - {obj_type}: {count}"
                else:
                    msg += f"\n  - {obj_type}: {count}"
        elif isinstance(detections, list):
            msg += f": {len(detections)} objects detected"
            for i, det in enumerate(detections):
                if hasattr(det, '__dict__'):
                    msg += f"\n  [{i}] {det.__dict__}"
                else:
                    msg += f"\n  [{i}] {det}"
        else:
            msg += f": {detections}"

        logger.info(msg)
    except Exception as e:
        logger.error(f"Error logging detection results: {e}", exc_info=True)


def log_task_execution(logger: logging.Logger, task_name: str, execution_time: float,
                       deadline: Optional[float] = None, period: Optional[float] = None):
    """
    Log RMS task execution information

    Args:
        logger: Logger instance
        task_name: Name of the task
        execution_time: Actual execution time in milliseconds
        deadline: Task deadline in milliseconds (optional)
        period: Task period in milliseconds (optional)
    """
    msg = f"Task '{task_name}' executed in {execution_time:.3f}ms"

    if deadline is not None:
        utilization = (execution_time / deadline) * 100
        msg += f", deadline={deadline:.1f}ms, utilization={utilization:.1f}%"

        if execution_time > deadline:
            logger.error(f"{msg} - DEADLINE MISSED!")
        elif execution_time > deadline * 0.9:
            logger.warning(f"{msg} - Close to deadline!")
        else:
            logger.info(msg)
    else:
        logger.info(msg)

    if period is not None:
        logger.debug(f"  Period: {period:.1f}ms")


def log_sensor_data(logger: logging.Logger, sensors: Dict[str, Any]):
    """
    Log all sensor readings

    Args:
        logger: Logger instance
        sensors: Dictionary of sensor readings
    """
    try:
        msg = "Sensor readings:"
        for sensor_name, value in sensors.items():
            if isinstance(value, (int, float)):
                msg += f"\n  - {sensor_name}: {value:.3f}"
            else:
                msg += f"\n  - {sensor_name}: {value}"

        logger.debug(msg)
    except Exception as e:
        logger.error(f"Error logging sensor data: {e}", exc_info=True)


def log_motor_command(logger: logging.Logger, left: float, right: float,
                      source: Optional[str] = None):
    """
    Log motor commands

    Args:
        logger: Logger instance
        left: Left motor speed
        right: Right motor speed
        source: Source of the command (optional)
    """
    msg = f"Motor command: L={left:.2f}, R={right:.2f}"
    if source:
        msg = f"[{source}] {msg}"

    logger.debug(msg)


def dump_state(logger: logging.Logger, obj: Any, name: Optional[str] = None,
               max_depth: int = 3, _depth: int = 0):
    """
    Dump full object state for debugging

    Args:
        logger: Logger instance
        obj: Object to dump
        name: Name of the object (optional)
        max_depth: Maximum recursion depth
        _depth: Current depth (internal)
    """
    try:
        indent = "  " * _depth
        obj_name = name or type(obj).__name__

        if _depth == 0:
            logger.debug(f"State dump for {obj_name}:")

        if _depth >= max_depth:
            logger.debug(f"{indent}{obj_name}: <max depth reached>")
            return

        if isinstance(obj, (int, float, str, bool, type(None))):
            logger.debug(f"{indent}{obj_name}: {obj}")
        elif isinstance(obj, (list, tuple)):
            logger.debug(f"{indent}{obj_name}: [{len(obj)} items]")
            for i, item in enumerate(obj[:5]):  # Limit to first 5 items
                dump_state(logger, item, f"[{i}]", max_depth, _depth + 1)
            if len(obj) > 5:
                logger.debug(f"{indent}  ... ({len(obj) - 5} more items)")
        elif isinstance(obj, dict):
            logger.debug(f"{indent}{obj_name}: {{{len(obj)} keys}}")
            for key, value in list(obj.items())[:5]:  # Limit to first 5 keys
                dump_state(logger, value, f"[{key}]", max_depth, _depth + 1)
            if len(obj) > 5:
                logger.debug(f"{indent}  ... ({len(obj) - 5} more keys)")
        elif hasattr(obj, '__dict__'):
            logger.debug(f"{indent}{obj_name}: {type(obj).__name__}")
            for attr_name, attr_value in list(obj.__dict__.items())[:10]:  # Limit to 10 attrs
                dump_state(logger, attr_value, attr_name, max_depth, _depth + 1)
        else:
            logger.debug(f"{indent}{obj_name}: {repr(obj)}")

    except Exception as e:
        logger.error(f"Error dumping state: {e}", exc_info=True)


# ============================================================================
# Exception Logging
# ============================================================================

def log_exception(logger: logging.Logger, exc: Exception, context: Optional[Dict[str, Any]] = None):
    """
    Log exception with full traceback and context

    Args:
        logger: Logger instance
        exc: Exception to log
        context: Optional context dictionary
    """
    logger.error("=" * 80)
    logger.error(f"EXCEPTION: {type(exc).__name__}: {exc}")

    if context:
        logger.error("Context:")
        for key, value in context.items():
            logger.error(f"  {key}: {value}")

    logger.error("Traceback:")
    logger.error(traceback.format_exc())
    logger.error("=" * 80)


def log_stack_dump(logger: logging.Logger, message: str = "Stack dump"):
    """
    Log current stack trace

    Args:
        logger: Logger instance
        message: Message to log with the stack dump
    """
    logger.debug(f"{message}:")
    for line in traceback.format_stack()[:-1]:  # Exclude this function
        logger.debug(line.strip())


# ============================================================================
# Initialization
# ============================================================================

def init_logging():
    """
    Initialize the logging system
    This is called automatically on module import
    """
    # Log initialization
    logger = get_logger(__name__)
    logger.info("Logging system initialized")
    logger.info(f"Debug level: {list(DEBUG_LEVEL_MAP.keys())[list(DEBUG_LEVEL_MAP.values()).index(_DEBUG_LEVEL)]}")
    logger.info(f"Log directory: {_manager._log_dir}")


# Initialize on import
init_logging()


# ============================================================================
# Module-Level Convenience Functions
# ============================================================================

def get_vision_logger() -> logging.Logger:
    """Get logger for vision module"""
    return get_logger("vision")


def get_scheduler_logger() -> logging.Logger:
    """Get logger for scheduler module"""
    return get_logger("scheduler")


def get_navigation_logger() -> logging.Logger:
    """Get logger for navigation module"""
    return get_logger("navigation")


def get_robot_logger() -> logging.Logger:
    """Get logger for robot module"""
    return get_logger("robot")


def get_gui_logger() -> logging.Logger:
    """Get logger for GUI module"""
    return get_logger("gui")


def get_safety_logger() -> logging.Logger:
    """Get logger for safety module"""
    return get_logger("safety")


# ============================================================================
# Export Public API
# ============================================================================

__all__ = [
    # Core functions
    'get_logger',
    'set_debug_level',

    # Debug levels
    'DebugLevel',

    # Performance profiling
    'profile_function',
    'profile_wcet',
    'profile_block',
    'get_wcet_stats',

    # Utility functions
    'log_frame_info',
    'log_detection_results',
    'log_task_execution',
    'log_sensor_data',
    'log_motor_command',
    'dump_state',

    # Exception logging
    'log_exception',
    'log_stack_dump',

    # Module-specific loggers
    'get_vision_logger',
    'get_scheduler_logger',
    'get_navigation_logger',
    'get_robot_logger',
    'get_gui_logger',
    'get_safety_logger',
]
