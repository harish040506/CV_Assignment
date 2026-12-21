"""
ArUco Marker Generator (Milestone 1).

Generates unique ArUco markers from the DICT_4X4_50 dictionary, adds a white
quiet-zone border and readable vehicle label, and saves them as PNG images.

Run directly:
    python src/marker_generator.py
Or with custom options:
    python src/marker_generator.py --count 12
    python src/marker_generator.py --ids 0 1 2 5 10
"""

import argparse
import sys
from pathlib import Path
from typing import Iterable, List

import cv2
import numpy as np

# Allow running directly as `python src/marker_generator.py` from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def create_marker_image(
    marker_id: int,
    aruco_dict: cv2.aruco.Dictionary,
    size_px: int = config.MARKER_SIZE_PX,
    border_px: int = config.MARKER_BORDER_PX,
) -> np.ndarray:
    """Create a single ArUco marker image with a white border and vehicle label."""
    if not (0 <= marker_id < 50):
        raise ValueError(f"Marker ID {marker_id} is out of range for DICT_4X4_50 (0-49).")

    # Generate the raw black-and-white ArUco pattern
    marker_gray = cv2.aruco.generateImageMarker(aruco_dict, marker_id, size_px)

    # Add a white quiet zone around the marker so webcams detect it reliably
    bordered = cv2.copyMakeBorder(
        marker_gray,
        top=border_px,
        bottom=border_px,
        left=border_px,
        right=border_px,
        borderType=cv2.BORDER_CONSTANT,
        value=255,
    )

    # Add a small white footer area below the quiet zone for the human-readable ID
    footer_height = 45
    canvas = np.full(
        (bordered.shape[0] + footer_height, bordered.shape[1]),
        fill_value=255,
        dtype=np.uint8,
    )
    canvas[: bordered.shape[0], :] = bordered

    label = f"Vehicle ID: {marker_id:02d}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2
    (text_width, text_height), _ = cv2.getTextSize(label, font, font_scale, thickness)

    text_x = (canvas.shape[1] - text_width) // 2
    text_y = bordered.shape[0] + (footer_height + text_height) // 2 - 4
    cv2.putText(canvas, label, (text_x, text_y), font, font_scale, 0, thickness, cv2.LINE_AA)

    return canvas


def generate_markers(
    marker_ids: Iterable[int],
    output_dir: Path = config.MARKERS_DIR,
    size_px: int = config.MARKER_SIZE_PX,
    border_px: int = config.MARKER_BORDER_PX,
) -> List[Path]:
    """Generate and save ArUco marker PNG files for the given vehicle IDs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    aruco_dict = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICT_NAME)

    saved_paths: List[Path] = []
    for marker_id in marker_ids:
        marker_image = create_marker_image(
            marker_id=marker_id,
            aruco_dict=aruco_dict,
            size_px=size_px,
            border_px=border_px,
        )
        file_path = output_dir / f"vehicle_{marker_id:02d}.png"
        if not cv2.imwrite(str(file_path), marker_image):
            raise OSError(f"Failed to write marker image to {file_path}")
        saved_paths.append(file_path)

    return saved_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate unique DICT_4X4_50 ArUco markers representing vehicles and landmarks."
    )
    parser.add_argument(
        "--count",
        type=int,
        default=config.DEFAULT_NUM_MARKERS,
        help=f"Number of sequential vehicle markers (0 to count-1) to generate (default: {config.DEFAULT_NUM_MARKERS}).",
    )
    parser.add_argument(
        "--ids",
        type=int,
        nargs="+",
        default=None,
        help="Optional explicit list of marker IDs (0-49) to generate instead of --count.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.MARKERS_DIR,
        help=f"Directory to save marker PNG files (default: {config.MARKERS_DIR}).",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=config.MARKER_SIZE_PX,
        help=f"Marker side length in pixels before border (default: {config.MARKER_SIZE_PX}).",
    )
    parser.add_argument(
        "--include-all",
        action="store_true",
        help="Also generate Reference IDs (40-43), Landmark IDs (44-49), and printable marker sheets.",
    )
    return parser.parse_args()


def generate_printable_marker_sheet(
    output_path: Path = config.MARKERS_DIR / "printable_marker_sheet.png",
    vehicle_ids: Iterable[int] = range(config.DEFAULT_NUM_MARKERS),
    ref_ids: Iterable[int] = config.REFERENCE_MARKER_IDS,
    landmark_ids: Iterable[int] = config.LANDMARK_MARKER_IDS,
    cell_size: int = 180,
) -> Path:
    """Assemble a clean A4-style printable ArUco sheet grouping Vehicles (0-39), Refs (40-43) & Landmarks (44-49)."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICT_NAME)
    entries: List[Tuple[int, str, Tuple[int, int, int]]] = []
    for vid in vehicle_ids:
        entries.append((int(vid), f"VEH V{int(vid):02d} (5cm)", (40, 120, 40)))
    ref_names = ("REF TL", "REF TR", "REF BR", "REF BL")
    for idx, rid in enumerate(ref_ids):
        rname = ref_names[idx] if idx < len(ref_names) else "REF"
        entries.append((int(rid), f"{rname} ID:{int(rid):02d}", (160, 70, 20)))
    lnd_names = {
        44: "ENT CHK 44",
        45: "EXIT CHK 45",
        46: "CTR JUNC 46",
        47: "WEST JUNC 47",
        48: "EAST JUNC 48",
        49: "MERGE ZN 49",
    }
    for lid in landmark_ids:
        entries.append((int(lid), lnd_names.get(int(lid), f"LND {int(lid):02d}"), (20, 95, 160)))

    cols = 6
    rows = max(1, (len(entries) + cols - 1) // cols)
    pad = 16
    tile_w = cell_size + 16
    tile_h = cell_size + 36
    hdr_h = 46
    sheet = np.full((hdr_h + rows * (tile_h + pad) + pad, cols * (tile_w + pad) + pad, 3), 255, dtype=np.uint8)
    cv2.putText(
        sheet,
        "DICT_4X4_50 Printable Suite: Vehicles [0-39] | AOI Refs [40-43] | Landmarks [44-49]",
        (pad, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        (20, 30, 50),
        2,
        cv2.LINE_AA,
    )

    m_px = cell_size - 24
    for idx, (mid, caption, col) in enumerate(entries):
        r, c = idx // cols, idx % cols
        x0 = pad + c * (tile_w + pad)
        y0 = hdr_h + pad + r * (tile_h + pad)
        raw = cv2.aruco.generateImageMarker(aruco_dict, mid, m_px)
        bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        mx = x0 + (tile_w - m_px) // 2
        my = y0 + 8
        sheet[my : my + m_px, mx : mx + m_px] = bgr
        cv2.rectangle(sheet, (x0, y0), (x0 + tile_w, y0 + tile_h), (210, 215, 225), 1)
        (tw, _), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        cv2.putText(
            sheet,
            caption,
            (x0 + max(4, (tile_w - tw) // 2), y0 + m_px + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            col,
            1,
            cv2.LINE_AA,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), sheet):
        raise OSError(f"Failed to write printable sheet to {output_path}")
    return output_path


def main() -> None:
    args = parse_args()
    marker_ids = list(args.ids if args.ids is not None else range(args.count))

    saved_files = generate_markers(
        marker_ids=marker_ids,
        output_dir=args.output_dir,
        size_px=args.size,
    )

    print(f"Generated {len(saved_files)} ArUco marker(s) in: {args.output_dir}")
    for path in saved_files:
        print(f"  - {path.name}")

    if args.include_all:
        from src.vehicle_marker_manager import (
            CentralMarkerRegistry,
            generate_facility_reference_markers,
            generate_landmark_markers,
            generate_vehicle_markers,
        )

        safe_vids = [i for i in marker_ids if config.VEHICLE_MARKER_ID_MIN <= i <= config.VEHICLE_MARKER_ID_MAX]
        generate_vehicle_markers(safe_vids, size_px=args.size)
        ref_paths = generate_facility_reference_markers(size_px=args.size)
        lnd_paths = generate_landmark_markers(size_px=args.size)
        sheet_path = generate_printable_marker_sheet(vehicle_ids=safe_vids)
        reg = CentralMarkerRegistry()
        reg_path = reg.save_landmarks_config()
        print(f"Generated {len(ref_paths)} reference marker(s) in {config.FACILITY_MARKERS_DIR}")
        print(f"Generated {len(lnd_paths)} landmark marker(s) in {config.LANDMARK_MARKERS_DIR}")
        print(f"Saved printable suite sheet: {sheet_path}")
        print(f"Saved landmark config: {reg_path}")


if __name__ == "__main__":
    main()
