"""
Vision processing module for real-time obstacle detection and depth estimation.

This module provides:
- ObstacleDetector: Fast contour-based obstacle detection
- ArUcoDetector: ArUco marker detection for waypoint navigation
- DepthEstimator: Size-based depth estimation for obstacle distance
"""

# Import core modules
from .depth_estimator import DepthEstimator
from .obstacle_detector import ObstacleDetector, Detection, PerformanceMetrics

# Import new visualization modules
from .depth_map import FrameDepthEstimator, DepthMapResult
from .collision_predictor import (
    CollisionPredictor, CollisionPrediction, ThreatLevel,
    THREAT_COLORS_BGR, THREAT_COLORS_RICH, get_overall_threat, get_min_ttc
)

# Lazy imports for optional modules
__all__ = [
    'DepthEstimator', 'ObstacleDetector', 'Detection', 'PerformanceMetrics',
    'FrameDepthEstimator', 'DepthMapResult',
    'CollisionPredictor', 'CollisionPrediction', 'ThreatLevel',
    'THREAT_COLORS_BGR', 'THREAT_COLORS_RICH', 'get_overall_threat', 'get_min_ttc'
]

def _lazy_import_aruco_detector():
    """Lazy import for ArUcoDetector (requires opencv-contrib)."""
    try:
        from .aruco_detector import ArUcoDetector
        return ArUcoDetector
    except ImportError:
        return None

# Make lazy imports available
ArUcoDetector = _lazy_import_aruco_detector()

if ArUcoDetector:
    __all__.append('ArUcoDetector')
