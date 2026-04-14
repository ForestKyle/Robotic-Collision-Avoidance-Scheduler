#!/usr/bin/env python3
"""Generate ArUco markers for printing."""

import cv2
import numpy as np
import os

# Output directory
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'markers')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ArUco dictionary (must match detector config)
ARUCO_DICT = cv2.aruco.DICT_4X4_50

# Marker size in pixels (for printing)
MARKER_SIZE = 500  # 500px = good for ~10cm printed

def generate_marker(marker_id: int, size: int = MARKER_SIZE):
    """Generate a single ArUco marker."""
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, size)

    # Add white border for better detection
    border = 50
    bordered = np.ones((size + 2*border, size + 2*border), dtype=np.uint8) * 255
    bordered[border:border+size, border:border+size] = marker

    return bordered

def main():
    # Generate markers 0-9 (common targets)
    for marker_id in range(10):
        marker = generate_marker(marker_id)
        filename = os.path.join(OUTPUT_DIR, f'aruco_4x4_id{marker_id}.png')
        cv2.imwrite(filename, marker)
        print(f"Generated: {filename}")

    print(f"\nMarkers saved to: {OUTPUT_DIR}")
    print("Print at ~10cm x 10cm for best detection")
    print("(Your detector expects 10cm markers)")

if __name__ == "__main__":
    main()
