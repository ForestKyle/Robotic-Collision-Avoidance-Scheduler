#!/usr/bin/env python3
"""
Generate ArUco markers for waypoint navigation.

Creates printable ArUco marker images with proper white borders.
"""

import cv2
import numpy as np
import argparse
import os


def generate_marker(
    marker_id: int,
    dictionary_name: str = 'DICT_4X4_50',
    marker_size: int = 200,
    border_size: int = 20,
    output_dir: str = 'markers'
):
    """
    Generate a single ArUco marker.

    Args:
        marker_id: Marker ID (0-49)
        dictionary_name: Dictionary type name
        marker_size: Marker size in pixels (before border)
        border_size: White border size in pixels
        output_dir: Output directory for marker images
    """
    # Get dictionary
    dict_map = {
        'DICT_4X4_50': cv2.aruco.DICT_4X4_50,
        'DICT_5X5_50': cv2.aruco.DICT_5X5_50,
        'DICT_6X6_50': cv2.aruco.DICT_6X6_50,
    }

    if dictionary_name not in dict_map:
        raise ValueError(f"Unknown dictionary: {dictionary_name}")

    dictionary = cv2.aruco.getPredefinedDictionary(dict_map[dictionary_name])

    # Generate marker
    marker_image = cv2.aruco.generateImageMarker(dictionary, marker_id, marker_size)

    # Add white border
    marker_with_border = cv2.copyMakeBorder(
        marker_image,
        border_size, border_size, border_size, border_size,
        cv2.BORDER_CONSTANT,
        value=[255, 255, 255]
    )

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Save marker
    output_path = os.path.join(
        output_dir,
        f'{dictionary_name}_marker_{marker_id}.png'
    )
    cv2.imwrite(output_path, marker_with_border)

    print(f"Generated: {output_path}")
    print(f"  ID: {marker_id}")
    print(f"  Size: {marker_size}x{marker_size} pixels")
    print(f"  Border: {border_size} pixels")
    print(f"  Total size: {marker_size + 2*border_size}x{marker_size + 2*border_size}")

    return output_path


def generate_marker_sheet(
    marker_ids: list,
    dictionary_name: str = 'DICT_4X4_50',
    marker_size: int = 150,
    border_size: int = 15,
    cols: int = 4,
    output_dir: str = 'markers'
):
    """
    Generate a sheet of multiple markers for printing.

    Args:
        marker_ids: List of marker IDs to include
        dictionary_name: Dictionary type name
        marker_size: Individual marker size in pixels
        border_size: White border around each marker
        cols: Number of columns in sheet
        output_dir: Output directory
    """
    dict_map = {
        'DICT_4X4_50': cv2.aruco.DICT_4X4_50,
        'DICT_5X5_50': cv2.aruco.DICT_5X5_50,
        'DICT_6X6_50': cv2.aruco.DICT_6X6_50,
    }

    dictionary = cv2.aruco.getPredefinedDictionary(dict_map[dictionary_name])

    # Calculate grid size
    rows = (len(marker_ids) + cols - 1) // cols
    cell_size = marker_size + 2 * border_size

    # Create white sheet
    sheet_width = cols * cell_size + 40  # +40 for outer margin
    sheet_height = rows * cell_size + 40
    sheet = np.ones((sheet_height, sheet_width), dtype=np.uint8) * 255

    # Generate and place markers
    for idx, marker_id in enumerate(marker_ids):
        row = idx // cols
        col = idx % cols

        # Generate marker
        marker_image = cv2.aruco.generateImageMarker(dictionary, marker_id, marker_size)

        # Add border
        marker_with_border = cv2.copyMakeBorder(
            marker_image,
            border_size, border_size, border_size, border_size,
            cv2.BORDER_CONSTANT,
            value=[255, 255, 255]
        )

        # Calculate position on sheet
        y = 20 + row * cell_size
        x = 20 + col * cell_size

        # Place marker
        sheet[y:y+cell_size, x:x+cell_size] = marker_with_border

        # Add ID label
        label = f"ID: {marker_id}"
        label_y = y + cell_size + 15
        label_x = x + cell_size // 2 - 30
        cv2.putText(
            sheet, label,
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1
        )

    # Save sheet
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(
        output_dir,
        f'{dictionary_name}_sheet_{len(marker_ids)}_markers.png'
    )
    cv2.imwrite(output_path, sheet)

    print(f"\nGenerated marker sheet: {output_path}")
    print(f"  Markers: {marker_ids}")
    print(f"  Grid: {rows}x{cols}")
    print(f"  Sheet size: {sheet_width}x{sheet_height} pixels")

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description='Generate ArUco markers for waypoint navigation'
    )
    parser.add_argument(
        '--ids',
        type=int,
        nargs='+',
        default=[0, 1, 2, 3, 4, 5],
        help='Marker IDs to generate (default: 0-5)'
    )
    parser.add_argument(
        '--dict',
        choices=['DICT_4X4_50', 'DICT_5X5_50', 'DICT_6X6_50'],
        default='DICT_4X4_50',
        help='ArUco dictionary type (default: DICT_4X4_50)'
    )
    parser.add_argument(
        '--size',
        type=int,
        default=200,
        help='Marker size in pixels (default: 200)'
    )
    parser.add_argument(
        '--border',
        type=int,
        default=20,
        help='White border size in pixels (default: 20)'
    )
    parser.add_argument(
        '--output',
        default='markers',
        help='Output directory (default: markers)'
    )
    parser.add_argument(
        '--sheet',
        action='store_true',
        help='Generate a single sheet with all markers'
    )
    parser.add_argument(
        '--individual',
        action='store_true',
        help='Generate individual marker files'
    )

    args = parser.parse_args()

    # Default: generate both sheet and individual
    if not args.sheet and not args.individual:
        args.sheet = True
        args.individual = True

    print("=" * 60)
    print("ArUco Marker Generator")
    print("=" * 60)
    print(f"Dictionary: {args.dict}")
    print(f"Marker IDs: {args.ids}")
    print(f"Marker size: {args.size}px")
    print(f"Border size: {args.border}px")
    print(f"Output directory: {args.output}")
    print("=" * 60)

    # Generate individual markers
    if args.individual:
        print("\nGenerating individual markers...")
        for marker_id in args.ids:
            generate_marker(
                marker_id,
                args.dict,
                args.size,
                args.border,
                args.output
            )

    # Generate marker sheet
    if args.sheet:
        print("\nGenerating marker sheet...")
        generate_marker_sheet(
            args.ids,
            args.dict,
            args.size,
            args.border,
            cols=4,
            output_dir=args.output
        )

    print("\n" + "=" * 60)
    print("Generation complete!")
    print("=" * 60)
    print("\nPrinting instructions:")
    print("1. Print markers at actual size (no scaling)")
    print("2. Use matte paper to avoid glare")
    print("3. Mount on flat, rigid surface")
    print("4. Measure printed markers to verify size")
    print("5. Update detector.marker_size_cm with actual size")
    print("\nFor 10cm markers, print at ~118 DPI")
    print(f"  ({args.size + 2*args.border} pixels = 10cm)")


if __name__ == '__main__':
    main()
