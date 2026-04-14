"""
Full-frame depth map generation using edge-based heuristics.

Generates a depth heatmap overlay for the entire camera frame without
requiring ultrasonic sensors or neural networks. Uses edge density and
vertical position as depth cues.

Optimized for real-time performance on Raspberry Pi 4 (<15ms target).
"""

import cv2
import numpy as np
import time
from dataclasses import dataclass
from typing import Tuple


@dataclass
class DepthMapResult:
    """
    Full-frame depth map result.

    Attributes:
        depth_grid: Normalized depth values (0-1) in grid shape (grid_h, grid_w)
        depth_image: RGB heatmap image for overlay (frame_h, frame_w, 3)
        grid_size: Tuple of (grid_width, grid_height)
        computation_time_ms: Time taken to compute depth map
        method: Algorithm used ("edge_grid")
    """
    depth_grid: np.ndarray
    depth_image: np.ndarray
    grid_size: Tuple[int, int]
    computation_time_ms: float
    method: str = "edge_grid"


class FrameDepthEstimator:
    """
    Full-frame depth estimation using edge-based heuristics.

    Algorithm:
    1. Convert frame to grayscale
    2. Apply Canny edge detection
    3. Divide into grid cells
    4. For each cell: depth = edge_weight * edge_density + position_weight * y_factor
    5. Smooth grid with Gaussian blur
    6. Upsample and apply colormap

    The intuition is:
    - Objects closer to the camera tend to appear in the lower portion of the frame
    - Closer objects tend to have more defined edges (higher edge density)
    - Combining these cues gives a reasonable depth approximation

    Designed for ~10-15ms execution on Raspberry Pi 4.
    """

    def __init__(
        self,
        grid_width: int = 8,
        grid_height: int = 6,
        edge_weight: float = 0.4,
        position_weight: float = 0.6,
        blur_kernel_size: int = 3,
        canny_low: int = 50,
        canny_high: int = 150
    ):
        """
        Initialize the frame depth estimator.

        Args:
            grid_width: Number of horizontal cells in depth grid
            grid_height: Number of vertical cells in depth grid
            edge_weight: Weight for edge density factor (0-1)
            position_weight: Weight for vertical position factor (0-1)
            blur_kernel_size: Kernel size for Gaussian smoothing
            canny_low: Lower threshold for Canny edge detection
            canny_high: Upper threshold for Canny edge detection
        """
        self.grid_width = grid_width
        self.grid_height = grid_height
        self.edge_weight = edge_weight
        self.position_weight = position_weight
        self.blur_kernel_size = blur_kernel_size
        self.canny_low = canny_low
        self.canny_high = canny_high

        # Preallocate grid for performance
        self._depth_grid = np.zeros((grid_height, grid_width), dtype=np.float32)

        # Cache for last frame dimensions
        self._last_frame_shape = None
        self._cell_h = 0
        self._cell_w = 0

    def estimate_frame_depth(self, frame: np.ndarray) -> DepthMapResult:
        """
        Generate depth map for entire frame.

        Args:
            frame: BGR image from camera (h, w, 3)

        Returns:
            DepthMapResult containing depth grid and heatmap image
        """
        start = time.perf_counter()

        h, w = frame.shape[:2]

        # Update cell dimensions if frame size changed
        if self._last_frame_shape != (h, w):
            self._cell_h = h // self.grid_height
            self._cell_w = w // self.grid_width
            self._last_frame_shape = (h, w)

        # Step 1: Grayscale conversion
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Step 2: Edge detection
        edges = cv2.Canny(gray, self.canny_low, self.canny_high)

        # Step 3: Calculate depth for each grid cell
        for gy in range(self.grid_height):
            for gx in range(self.grid_width):
                # Cell boundaries
                y1 = gy * self._cell_h
                y2 = (gy + 1) * self._cell_h if gy < self.grid_height - 1 else h
                x1 = gx * self._cell_w
                x2 = (gx + 1) * self._cell_w if gx < self.grid_width - 1 else w

                # Edge density in this cell (0-1)
                cell_edges = edges[y1:y2, x1:x2]
                edge_density = np.mean(cell_edges) / 255.0

                # Y-position factor (bottom of frame = closer = higher value)
                y_center_normalized = (gy + 0.5) / self.grid_height

                # Combined depth estimate
                # Higher value = closer to camera
                depth_value = (
                    self.edge_weight * edge_density +
                    self.position_weight * y_center_normalized
                )

                self._depth_grid[gy, gx] = depth_value

        # Step 4: Normalize to 0-1 range
        grid_min = self._depth_grid.min()
        grid_max = self._depth_grid.max()
        if grid_max > grid_min:
            normalized = (self._depth_grid - grid_min) / (grid_max - grid_min)
        else:
            normalized = np.zeros_like(self._depth_grid)

        # Step 5: Smooth the grid
        if self.blur_kernel_size > 1:
            smoothed = cv2.GaussianBlur(
                normalized,
                (self.blur_kernel_size, self.blur_kernel_size),
                0
            )
        else:
            smoothed = normalized

        # Step 6: Upsample to frame size
        upsampled = cv2.resize(smoothed, (w, h), interpolation=cv2.INTER_LINEAR)

        # Step 7: Apply colormap (JET: blue=low/far, red=high/close)
        depth_uint8 = (upsampled * 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_JET)

        computation_time = (time.perf_counter() - start) * 1000

        return DepthMapResult(
            depth_grid=normalized.copy(),
            depth_image=heatmap,
            grid_size=(self.grid_width, self.grid_height),
            computation_time_ms=computation_time,
            method="edge_grid"
        )

    def get_depth_at_point(self, x: int, y: int, frame_width: int, frame_height: int) -> float:
        """
        Get estimated depth value at a specific point.

        Args:
            x: X coordinate in frame
            y: Y coordinate in frame
            frame_width: Width of the frame
            frame_height: Height of the frame

        Returns:
            Normalized depth value (0-1, higher = closer)
        """
        # Map point to grid cell
        gx = min(int(x / frame_width * self.grid_width), self.grid_width - 1)
        gy = min(int(y / frame_height * self.grid_height), self.grid_height - 1)

        return float(self._depth_grid[gy, gx])

    def get_depth_for_bbox(
        self,
        bbox: Tuple[int, int, int, int],
        frame_width: int,
        frame_height: int
    ) -> float:
        """
        Get average depth value for a bounding box region.

        Args:
            bbox: Bounding box (x1, y1, x2, y2)
            frame_width: Width of the frame
            frame_height: Height of the frame

        Returns:
            Average normalized depth value for the bbox region
        """
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        return self.get_depth_at_point(cx, cy, frame_width, frame_height)


def create_depth_legend(height: int = 100, width: int = 20) -> np.ndarray:
    """
    Create a vertical color legend for depth visualization.

    Args:
        height: Height of legend in pixels
        width: Width of legend in pixels

    Returns:
        BGR image of the legend (close at top, far at bottom)
    """
    gradient = np.linspace(255, 0, height, dtype=np.uint8)
    gradient = np.tile(gradient.reshape(-1, 1), (1, width))
    legend = cv2.applyColorMap(gradient, cv2.COLORMAP_JET)

    return legend
