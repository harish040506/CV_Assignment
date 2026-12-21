"""
Four-ArUco AOI Boundary Embedding, Detection & Extraction Module.

Distinct CV operations preserved cleanly:
  1. Digital Reference Marker Embedding (IDs 40, 41, 42, 43 on outer corner
     margins of a copy of the aerial photograph, enclosing the parking sub-facility
     without obscuring bays, paint lines, or driving aisles).
  2. Grayscale + OpenCV DICT_4X4_50 Reference Marker Detection & Verification
     (fails explicitly with clear warning if any of the 4 IDs is missing).
  3. AOI Extraction vs Perspective Rectification (orthogonal direct crop when
     nadir-aligned rectangular; cv2.getPerspectiveTransform + warpPerspective when
     oblique tilt/skew is present). This is distinct from physical camera calibration.
  4. Interactive Corner Adjustment GUI if manual AOI corner refinement is needed.
"""

from dataclasses import dataclass, field
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.marker_detector import MarkerDetection, VehicleMarkerDetector
from src.vehicle_marker_manager import generate_facility_reference_markers, validate_marker_roles


@dataclass
class AOIExtractionResult:
    """Structured result and audit metadata from AOI marker detection and extraction."""

    success: bool
    message: str
    marker_ids: Tuple[int, int, int, int]
    detected_marker_ids: List[int]
    missing_marker_ids: List[int]
    marker_corners: Dict[int, List[List[float]]]   # OpenCV 4x2 corners per ID
    aoi_corners_orig: List[Tuple[float, float]]    # Ordered TL, TR, BR, BL in original photo
    extraction_mode: str                           # "orthographic_crop" or "perspective_warp"
    transform_matrix: Optional[List[List[float]]]  # 3x3 matrix mapping Original -> AOI
    original_dimensions: Tuple[int, int]
    aoi_dimensions: Tuple[int, int]
    aruco_image_path: Path
    aoi_image_path: Path
    annotated_preview: Optional[np.ndarray] = None
    workflow_used: str = "Workflow B: Digitally Embedded ArUco Markers (Processed Copy)"
    markers_digitally_embedded: bool = True
    selected_boundary_corners: List[Tuple[float, float]] = field(default_factory=list)
    detection_vis: Optional[np.ndarray] = None


def default_aoi_quad_for_image(width: int, height: int) -> List[Tuple[float, float]]:
    """Compute default (TL, TR, BR, BL) AOI pixel coordinates scaled from normalized defaults."""
    x0_n, y0_n, x1_n, y1_n = config.AOI_DEFAULT_NORM_BOX
    x0 = round(x0_n * width, 1)
    y0 = round(y0_n * height, 1)
    x1 = round(x1_n * width, 1)
    y1 = round(y1_n * height, 1)
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def embed_aoi_reference_markers(
    original_image: np.ndarray,
    aoi_corners: Optional[Sequence[Tuple[float, float]]] = None,
    ref_ids: Tuple[int, int, int, int] = config.REFERENCE_MARKER_IDS,
    marker_size_px: int = config.AOI_MARKER_EMBED_SIZE_PX,
    quiet_px: int = config.AOI_MARKER_QUIET_ZONE_PX,
    out_aruco_path: Optional[Path] = config.AERIAL_ARUCO_FILE,
) -> Tuple[np.ndarray, Dict[int, Tuple[int, int]]]:
    """
    Digitally embed 4 unique DICT_4X4_50 ArUco markers at the 4 corners JUST OUTSIDE
    the selected parking AOI (on grass/margin borders wherever space permits).

    Inner corner of each embedded marker corresponds cleanly to its AOI corner:
      - TL (ID 40): marker sits to top-left  of TL -> marker BR corner = AOI TL
      - TR (ID 41): marker sits to top-right of TR -> marker BL corner = AOI TR
      - BR (ID 42): marker sits to bot-right of BR -> marker TL corner = AOI BR
      - BL (ID 43): marker sits to bot-left  of BL -> marker TR corner = AOI BL
    """
    ok, msg = validate_marker_roles(facility_ids=ref_ids)
    if not ok:
        raise ValueError(msg)

    h, w = original_image.shape[:2]
    quad = list(aoi_corners) if aoi_corners is not None else default_aoi_quad_for_image(w, h)
    if len(quad) != 4:
        raise ValueError("aoi_corners must contain exactly 4 (TL, TR, BR, BL) points.")

    canvas = original_image.copy()
    aruco_dict = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICT_NAME)
    quiet_px = max(int(quiet_px), 8)
    patch_total = marker_size_px + 2 * quiet_px
    placements: Dict[int, Tuple[int, int]] = {}

    # Offsets so the white-padded patch touches but stays strictly OUTSIDE the AOI corner
    corner_modes = [
        (ref_ids[0], quad[0], (-patch_total, -patch_total), "TL"),
        (ref_ids[1], quad[1], (0, -patch_total), "TR"),
        (ref_ids[2], quad[2], (0, 0), "BR"),
        (ref_ids[3], quad[3], (-patch_total, 0), "BL"),
    ]

    for mid, (ax, ay), (ox, oy), role in corner_modes:
        raw_marker = cv2.aruco.generateImageMarker(aruco_dict, int(mid), marker_size_px)
        padded = cv2.copyMakeBorder(
            raw_marker,
            quiet_px,
            quiet_px,
            quiet_px,
            quiet_px,
            cv2.BORDER_CONSTANT,
            value=255,
        )
        patch_bgr = cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)

        px0 = max(2, min(w - patch_total - 2, int(round(ax + ox))))
        py0 = max(2, min(h - patch_total - 2, int(round(ay + oy))))
        canvas[py0 : py0 + patch_total, px0 : px0 + patch_total] = patch_bgr
        placements[int(mid)] = (px0, py0)

    if out_aruco_path is not None:
        out_aruco_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out_aruco_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 96]):
            raise OSError(f"Failed to save ArUco-tagged aerial image to {out_aruco_path}")

    return canvas, placements


def _order_quad_points(pts: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Order 4 arbitrary 2D corners deterministically as [TL, TR, BR, BL]."""
    arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = arr.sum(axis=1)
    diff = np.diff(arr, axis=1).reshape(4)
    tl = tuple(float(v) for v in arr[int(np.argmin(s))])
    br = tuple(float(v) for v in arr[int(np.argmax(s))])
    tr = tuple(float(v) for v in arr[int(np.argmin(diff))])
    bl = tuple(float(v) for v in arr[int(np.argmax(diff))])
    return [tl, tr, br, bl]


def map_original_to_aoi_point(
    pt: Tuple[float, float],
    transform_matrix: Sequence[Sequence[float]],
) -> Tuple[float, float]:
    """Map a point (x, y) from original aerial photo space into extracted AOI space."""
    m = np.asarray(transform_matrix, dtype=np.float64)
    vec = np.array([float(pt[0]), float(pt[1]), 1.0], dtype=np.float64)
    res = m @ vec
    denom = float(res[2]) if abs(res[2]) > 1e-9 else 1.0
    return (float(res[0] / denom), float(res[1] / denom))


def map_aoi_to_original_point(
    pt: Tuple[float, float],
    transform_matrix: Sequence[Sequence[float]],
) -> Tuple[float, float]:
    """Map a point (x, y) from extracted AOI space back into original aerial photo space."""
    m = np.asarray(transform_matrix, dtype=np.float64)
    inv = np.linalg.inv(m)
    vec = np.array([float(pt[0]), float(pt[1]), 1.0], dtype=np.float64)
    res = inv @ vec
    denom = float(res[2]) if abs(res[2]) > 1e-9 else 1.0
    return (float(res[0] / denom), float(res[1] / denom))


def _is_orthographic_axis_aligned(quad: Sequence[Tuple[float, float]], tol_px: float = 12.0) -> bool:
    """Return True if quadrilateral is already rectangular and axis-aligned."""
    tl, tr, br, bl = quad
    top_skew = abs(tl[1] - tr[1])
    bot_skew = abs(bl[1] - br[1])
    left_skew = abs(tl[0] - bl[0])
    right_skew = abs(tr[0] - br[0])
    return max(top_skew, bot_skew, left_skew, right_skew) <= tol_px


def detect_reference_markers(
    image_bgr: np.ndarray,
    ref_ids: Tuple[int, int, int, int] = config.REFERENCE_MARKER_IDS,
    workflow_banner: str = "ArUco Reference Detection (DICT_4X4_50)",
) -> Tuple[Dict[int, MarkerDetection], List[int], List[int], np.ndarray]:
    """
    Detect DICT_4X4_50 reference markers (IDs 40-43) in an image and draw an
    annotated detection output frame with bounding boxes, corners, centers, and IDs.
    """
    detector = VehicleMarkerDetector()
    det_res = detector.detect_detailed(image_bgr)
    det_map: Dict[int, MarkerDetection] = {d.marker_id: d for d in det_res.detections}

    if len([rid for rid in ref_ids if rid in det_map]) < 4:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        pad_px = 32
        padded = cv2.copyMakeBorder(gray, pad_px, pad_px, pad_px, pad_px, cv2.BORDER_CONSTANT, value=128)
        for src_g, offset in ((gray, 0.0), (padded, float(pad_px))):
            c2, ids2, _ = detector.detector.detectMarkers(src_g)
            if ids2 is not None:
                for mc, raw_id in zip(c2, ids2.flatten()):
                    mid = int(raw_id)
                    if mid not in det_map:
                        pts = mc.reshape((4, 2)).astype(np.float32) - offset
                        det_map[mid] = MarkerDetection(
                            marker_id=mid,
                            corners=pts,
                            center=(float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))),
                            consecutive_frames=1,
                            stability=0.1,
                        )
            if len([rid for rid in ref_ids if rid in det_map]) >= 4:
                break

    detected_refs = [rid for rid in ref_ids if rid in det_map]
    missing_refs = [rid for rid in ref_ids if rid not in det_map]

    vis = image_bgr.copy()
    h, w = vis.shape[:2]
    for rid in detected_refs:
        det = det_map[rid]
        pts = np.round(det.corners).astype(np.int32)
        cx, cy = int(round(det.center[0])), int(round(det.center[1]))
        cv2.polylines(vis, [pts], True, (0, 235, 130), 3, cv2.LINE_AA)
        for ci, (vx, vy) in enumerate(pts):
            ccol = (0, 210, 255) if ci == 0 else (40, 120, 255)
            cv2.circle(vis, (int(vx), int(vy)), 5, ccol, -1, cv2.LINE_AA)
        cv2.drawMarker(vis, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)
        lbl_x = max(8, min(w - 110, cx - 28))
        lbl_y = max(56, pts[0][1] - 10)
        cv2.rectangle(vis, (lbl_x - 4, lbl_y - 20), (lbl_x + 76, lbl_y + 6), (12, 20, 34), -1)
        cv2.putText(
            vis,
            f"ID:{rid}",
            (lbl_x, lbl_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 255, 165),
            2,
            cv2.LINE_AA,
        )

    bar_col = (18, 48, 34) if not missing_refs else (26, 26, 68)
    txt_col = (90, 245, 170) if not missing_refs else (110, 170, 255)
    cv2.rectangle(vis, (0, 0), (w, 42), bar_col, -1)
    cv2.putText(
        vis,
        f"{workflow_banner} | Detected: {len(detected_refs)}/4 | IDs={detected_refs} | Missing={missing_refs}",
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        txt_col,
        2,
        cv2.LINE_AA,
    )
    return det_map, detected_refs, missing_refs, vis


def _extract_aoi_patch(
    image_bgr: np.ndarray,
    aoi_quad: Sequence[Tuple[float, float]],
    force_perspective_warp: bool = False,
) -> Tuple[np.ndarray, str, List[List[float]], List[Tuple[float, float]]]:
    """Extract orthographic crop or perspective warp patch from ordered 4 corners."""
    h, w = image_bgr.shape[:2]
    tl, tr, br, bl = aoi_quad
    if not force_perspective_warp and _is_orthographic_axis_aligned(aoi_quad):
        x0 = max(0, int(round(min(tl[0], bl[0]))))
        x1 = min(w, int(round(max(tr[0], br[0]))))
        y0 = max(0, int(round(min(tl[1], tr[1]))))
        y1 = min(h, int(round(max(bl[1], br[1]))))
        aoi_img = image_bgr[y0:y1, x0:x1].copy()
        mode = "orthographic_crop"
        mat_list = [
            [1.0, 0.0, float(-x0)],
            [0.0, 1.0, float(-y0)],
            [0.0, 0.0, 1.0],
        ]
        quad_clean = [
            (float(x0), float(y0)),
            (float(x1), float(y0)),
            (float(x1), float(y1)),
            (float(x0), float(y1)),
        ]
        return aoi_img, mode, mat_list, quad_clean

    w_top = math.hypot(tr[0] - tl[0], tr[1] - tl[1])
    w_bot = math.hypot(br[0] - bl[0], br[1] - bl[1])
    h_left = math.hypot(bl[0] - tl[0], bl[1] - tl[1])
    h_right = math.hypot(br[0] - tr[0], br[1] - tr[1])
    out_w = max(200, int(round(0.5 * (w_top + w_bot))))
    out_h = max(200, int(round(0.5 * (h_left + h_right))))
    src_pts = np.asarray(aoi_quad, dtype=np.float32)
    dst_pts = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    persp_m = cv2.getPerspectiveTransform(src_pts, dst_pts)
    aoi_img = cv2.warpPerspective(image_bgr, persp_m, (out_w, out_h))
    return aoi_img, "perspective_warp", persp_m.tolist(), list(aoi_quad)


def _compute_inner_aoi_quad_from_markers(
    det_map: Dict[int, MarkerDetection],
    ref_ids: Tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    quiet_px: int,
) -> List[Tuple[float, float]]:
    """
    Determine the 4 inner-facing AOI corners cleanly for any orientation or physical
    marker placement by picking the corner of each marker closest to the quad center.
    """
    # Map each detected ref marker deterministically to its geometric [TL, TR, BR, BL] role
    centers = [det_map[rid].center for rid in ref_ids]
    ordered_centers = _order_quad_points(centers)
    role_dets: List[MarkerDetection] = []
    remaining = set(ref_ids)
    for target_c in ordered_centers:
        best_rid = min(
            remaining,
            key=lambda rid: math.hypot(det_map[rid].center[0] - target_c[0], det_map[rid].center[1] - target_c[1]),
        )
        remaining.remove(best_rid)
        role_dets.append(det_map[best_rid])

    cx_all = float(np.mean([d.center[0] for d in role_dets]))
    cy_all = float(np.mean([d.center[1] for d in role_dets]))

    signs = [(+1, +1), (-1, +1), (-1, -1), (+1, -1)]
    raw_quad: List[Tuple[float, float]] = []
    for det, (sx, sy) in zip(role_dets, signs):
        pts = det.corners
        best_idx = int(
            np.argmin([math.hypot(float(p[0]) - cx_all, float(p[1]) - cy_all) for p in pts])
        )
        px, py = float(pts[best_idx, 0]), float(pts[best_idx, 1])
        # Use orthogonal inner corner padding when nearly axis-aligned, else inward radial shift
        raw_quad.append(
            (
                max(0.0, min(float(img_w - 1), px + sx * quiet_px)),
                max(0.0, min(float(img_h - 1), py + sy * quiet_px)),
            )
        )
    return _order_quad_points(raw_quad)


def detect_and_extract_aoi(
    aruco_image: Optional[np.ndarray] = None,
    aruco_image_path: Path = config.AERIAL_ARUCO_FILE,
    out_aoi_path: Path = config.AERIAL_AOI_FILE,
    out_config_path: Path = config.AOI_CONFIG_FILE,
    ref_ids: Tuple[int, int, int, int] = config.REFERENCE_MARKER_IDS,
    quiet_px: int = config.AOI_MARKER_QUIET_ZONE_PX,
    force_perspective_warp: bool = False,
    workflow_used: str = "Workflow B: Digitally Embedded ArUco Markers (Processed Copy)",
    markers_digitally_embedded: bool = True,
    selected_boundary_corners: Optional[Sequence[Tuple[float, float]]] = None,
) -> AOIExtractionResult:
    """
    Detect all 4 facility reference markers on an image, verify exact completeness,
    extract ONLY the interior AOI parking facility, and save artifacts & coordinate maps.
    """
    ok, role_msg = validate_marker_roles(facility_ids=ref_ids)
    if not ok:
        raise ValueError(role_msg)

    if aruco_image is None:
        if not aruco_image_path.exists():
            return AOIExtractionResult(
                success=False,
                message=f"AOI marker image not found: {aruco_image_path}",
                marker_ids=ref_ids,
                detected_marker_ids=[],
                missing_marker_ids=list(ref_ids),
                marker_corners={},
                aoi_corners_orig=[],
                extraction_mode="none",
                transform_matrix=None,
                original_dimensions=(0, 0),
                aoi_dimensions=(0, 0),
                aruco_image_path=aruco_image_path,
                aoi_image_path=out_aoi_path,
                workflow_used=workflow_used,
                markers_digitally_embedded=markers_digitally_embedded,
            )
        img = cv2.imread(str(aruco_image_path))
        if img is None:
            raise ValueError(f"Unable to decode image: {aruco_image_path}")
    else:
        img = aruco_image.copy()

    h, w = img.shape[:2]
    det_map, detected_refs, missing_refs, detection_vis = detect_reference_markers(
        img,
        ref_ids=ref_ids,
        workflow_banner=workflow_used,
    )
    preview = detection_vis.copy()

    if missing_refs:
        warn = (
            f"AOI extraction aborted: detected {len(detected_refs)}/4 reference markers "
            f"(detected={detected_refs}, missing={missing_refs}). "
            "Verify marker visibility/quiet zones or re-select facility boundary."
        )
        return AOIExtractionResult(
            success=False,
            message=warn,
            marker_ids=ref_ids,
            detected_marker_ids=detected_refs,
            missing_marker_ids=missing_refs,
            marker_corners={rid: det_map[rid].corners.tolist() for rid in detected_refs},
            aoi_corners_orig=[],
            extraction_mode="failed",
            transform_matrix=None,
            original_dimensions=(w, h),
            aoi_dimensions=(0, 0),
            aruco_image_path=aruco_image_path,
            aoi_image_path=out_aoi_path,
            annotated_preview=preview,
            workflow_used=workflow_used,
            markers_digitally_embedded=markers_digitally_embedded,
            selected_boundary_corners=list(selected_boundary_corners or []),
            detection_vis=detection_vis,
        )

    aoi_quad = _compute_inner_aoi_quad_from_markers(det_map, ref_ids, w, h, quiet_px)
    tl, tr, br, bl = aoi_quad

    if (tr[0] - tl[0]) < 120 or (bl[1] - tl[1]) < 120:
        return AOIExtractionResult(
            success=False,
            message="Invalid degenerate AOI boundary from detected markers.",
            marker_ids=ref_ids,
            detected_marker_ids=detected_refs,
            missing_marker_ids=[],
            marker_corners={rid: det_map[rid].corners.tolist() for rid in ref_ids},
            aoi_corners_orig=aoi_quad,
            extraction_mode="failed",
            transform_matrix=None,
            original_dimensions=(w, h),
            aoi_dimensions=(0, 0),
            aruco_image_path=aruco_image_path,
            aoi_image_path=out_aoi_path,
            annotated_preview=preview,
            workflow_used=workflow_used,
            markers_digitally_embedded=markers_digitally_embedded,
            selected_boundary_corners=list(selected_boundary_corners or []),
            detection_vis=detection_vis,
        )

    aoi_img, mode, mat_list, aoi_quad_clean = _extract_aoi_patch(
        img, aoi_quad, force_perspective_warp=force_perspective_warp
    )
    inv_mat = np.linalg.inv(np.asarray(mat_list, dtype=np.float64)).tolist()

    out_aoi_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_aoi_path), aoi_img, [cv2.IMWRITE_JPEG_QUALITY, 96]):
        raise OSError(f"Failed to save extracted AOI image to {out_aoi_path}")

    ah, aw = aoi_img.shape[:2]
    quad_pts = np.round(np.array(aoi_quad_clean)).astype(np.int32)
    cv2.polylines(preview, [quad_pts], True, (0, 220, 255), 3, cv2.LINE_AA)
    cv2.putText(
        preview,
        f"AOI Extracted ({aw}x{ah}) via {mode}",
        (max(12, int(quad_pts[0][0])), max(72, int(quad_pts[0][1]) + 28)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (0, 225, 255),
        2,
        cv2.LINE_AA,
    )

    sel_boundary = (
        [list(pt) for pt in selected_boundary_corners]
        if selected_boundary_corners
        else [list(pt) for pt in aoi_quad_clean]
    )
    payload = {
        "workflow_used": workflow_used,
        "markers_digitally_embedded": bool(markers_digitally_embedded),
        "marker_ids": list(ref_ids),
        "detected_marker_count": len(detected_refs),
        "marker_roles": ["TL", "TR", "BR", "BL"],
        "marker_corners": {str(rid): det_map[rid].corners.tolist() for rid in ref_ids},
        "selected_boundary_corners": sel_boundary,
        "aoi_corners_original": [list(pt) for pt in aoi_quad_clean],
        "extraction_mode": mode,
        "note": (
            "Physical ArUco reference markers detected in original photo; NOT camera calibration."
            if not markers_digitally_embedded
            else "Digitally embedded AOI markers in processed copy; NOT physical markers in original photo."
        ),
        "transform_matrix": mat_list,
        "inverse_transform_matrix": inv_mat,
        "original_dimensions": [w, h],
        "aoi_dimensions": [aw, ah],
        "aruco_image_path": str(aruco_image_path),
        "aoi_image_path": str(out_aoi_path),
    }
    out_config_path.parent.mkdir(parents=True, exist_ok=True)
    out_config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return AOIExtractionResult(
        success=True,
        message=f"AOI extracted ({aw}x{ah}, mode={mode}) | {workflow_used} | Markers: 4/4 {list(ref_ids)}.",
        marker_ids=ref_ids,
        detected_marker_ids=detected_refs,
        missing_marker_ids=[],
        marker_corners={rid: det_map[rid].corners.tolist() for rid in ref_ids},
        aoi_corners_orig=aoi_quad_clean,
        extraction_mode=mode,
        transform_matrix=mat_list,
        original_dimensions=(w, h),
        aoi_dimensions=(aw, ah),
        aruco_image_path=aruco_image_path,
        aoi_image_path=out_aoi_path,
        annotated_preview=preview,
        workflow_used=workflow_used,
        markers_digitally_embedded=markers_digitally_embedded,
        selected_boundary_corners=[tuple(pt) for pt in sel_boundary],
        detection_vis=detection_vis,
    )


def extract_aoi_workflow_a(
    original_image: np.ndarray,
    aruco_image_path: Path = config.AERIAL_ARUCO_FILE,
    out_aoi_path: Path = config.AERIAL_AOI_FILE,
    out_config_path: Path = config.AOI_CONFIG_FILE,
    ref_ids: Tuple[int, int, int, int] = config.REFERENCE_MARKER_IDS,
    quiet_px: int = config.AOI_MARKER_QUIET_ZONE_PX,
    force_perspective_warp: bool = False,
) -> AOIExtractionResult:
    """
    Workflow A: Detect all 4 physical ArUco reference markers (40-43) directly inside
    the untouched original photograph and extract the AOI from those corners.
    """
    res = detect_and_extract_aoi(
        aruco_image=original_image,
        aruco_image_path=aruco_image_path,
        out_aoi_path=out_aoi_path,
        out_config_path=out_config_path,
        ref_ids=ref_ids,
        quiet_px=quiet_px,
        force_perspective_warp=force_perspective_warp,
        workflow_used="Workflow A: Physical ArUco Markers (Original Image)",
        markers_digitally_embedded=False,
    )
    if res.success and res.annotated_preview is not None:
        aruco_image_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(aruco_image_path), original_image, [cv2.IMWRITE_JPEG_QUALITY, 96])
    return res


def extract_aoi_workflow_b(
    original_image: np.ndarray,
    boundary_corners: Sequence[Tuple[float, float]],
    aruco_image_path: Path = config.AERIAL_ARUCO_FILE,
    out_aoi_path: Path = config.AERIAL_AOI_FILE,
    out_config_path: Path = config.AOI_CONFIG_FILE,
    facility_markers_dir: Path = config.FACILITY_MARKERS_DIR,
    ref_ids: Tuple[int, int, int, int] = config.REFERENCE_MARKER_IDS,
    quiet_px: int = config.AOI_MARKER_QUIET_ZONE_PX,
    force_perspective_warp: bool = False,
) -> AOIExtractionResult:
    """
    Workflow B: Embed 4 generated ArUco markers at user-selected facility boundary
    corners in a separate processed copy, run OpenCV marker detection on that copy,
    and extract the interior AOI. Original photograph remains unmodified.
    """
    ordered_quad = _order_quad_points(boundary_corners)
    generate_facility_reference_markers(ref_ids=ref_ids, output_dir=facility_markers_dir)
    embed_aoi_reference_markers(
        original_image,
        aoi_corners=ordered_quad,
        ref_ids=ref_ids,
        out_aruco_path=aruco_image_path,
    )
    return detect_and_extract_aoi(
        aruco_image=None,
        aruco_image_path=aruco_image_path,
        out_aoi_path=out_aoi_path,
        out_config_path=out_config_path,
        ref_ids=ref_ids,
        quiet_px=quiet_px,
        force_perspective_warp=force_perspective_warp,
        workflow_used="Workflow B: Interactive Boundary + Digitally Embedded Markers (Processed Copy)",
        markers_digitally_embedded=True,
        selected_boundary_corners=ordered_quad,
    )


def interactive_quad_selector(
    original_bgr: np.ndarray,
    initial_quad: Optional[Sequence[Tuple[float, float]]] = None,
    window_title: str = "Select Parking Facility Region (Click 4 Corners / Drag / Confirm)",
) -> Optional[List[Tuple[float, float]]]:
    """
    Interactive quadrilateral selector:
      - Click 4 corners surrounding the parking facility (or drag handles to refine)
      - Shows selected quadrilateral + live preview of the extracted region
      - Provides clickable Confirm / Redo / Default / Cancel buttons and shortcuts
    """
    h, w = original_bgr.shape[:2]
    max_canvas_w = 960
    max_canvas_h = 680
    scale = min(max_canvas_w / float(max(1, w)), max_canvas_h / float(max(1, h)), 1.0)
    disp_w, disp_h = max(480, int(round(w * scale))), max(360, int(round(h * scale)))
    panel_w = 340
    total_w = disp_w + panel_w
    header_h = 46
    total_h = header_h + max(disp_h, 520)

    sx = w / float(disp_w)
    sy = h / float(disp_h)

    points: List[Tuple[float, float]] = list(initial_quad) if initial_quad and len(initial_quad) == 4 else []
    drag_idx: Optional[int] = None
    action_result: Optional[str] = None
    status_note = "Click 4 corners around the parking lot" if len(points) < 4 else "Drag any corner to adjust, then Confirm"

    btn_confirm = (disp_w + 20, header_h + 340, panel_w - 40, 44)
    btn_redo = (disp_w + 20, header_h + 398, panel_w - 40, 40)
    btn_default = (disp_w + 20, header_h + 450, panel_w - 40, 36)
    btn_cancel = (disp_w + 20, header_h + 498, panel_w - 40, 36)

    def _hit(bx: int, by: int, rect: Tuple[int, int, int, int]) -> bool:
        rx, ry, rw, rh = rect
        return rx <= bx <= rx + rw and ry <= by <= ry + rh

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        nonlocal drag_idx, action_result, status_note, points
        if event == cv2.EVENT_LBUTTONDOWN:
            if _hit(x, y, btn_confirm) and len(points) == 4:
                action_result = "confirm"
                return
            if _hit(x, y, btn_redo):
                points = []
                drag_idx = None
                status_note = "Cleared corners. Click 4 fresh corners on the photo"
                return
            if _hit(x, y, btn_default):
                points = default_aoi_quad_for_image(w, h)
                drag_idx = None
                status_note = "Loaded default quad. Adjust corners or Confirm"
                return
            if _hit(x, y, btn_cancel):
                action_result = "cancel"
                return

            if 0 <= x < disp_w and header_h <= y < header_h + disp_h:
                ox = max(12.0, min(w - 12.0, x * sx))
                oy = max(12.0, min(h - 12.0, (y - header_h) * sy))
                if len(points) < 4:
                    points.append((ox, oy))
                    if len(points) == 4:
                        points = _order_quad_points(points)
                        status_note = "4 corners ready! Drag handles to refine or click Confirm"
                    else:
                        status_note = f"Placed corner {len(points)}/4 — click {4 - len(points)} more"
                else:
                    dists = [math.hypot(ox - pt[0], oy - pt[1]) for pt in points]
                    best = int(np.argmin(dists))
                    if dists[best] <= max(45.0, w * 0.045):
                        drag_idx = best
                        status_note = f"Adjusting corner {best + 1}/4..."
        elif event == cv2.EVENT_MOUSEMOVE and drag_idx is not None:
            ox = max(12.0, min(w - 12.0, min(max(0, x), disp_w) * sx))
            oy = max(12.0, min(h - 12.0, min(max(0, y - header_h), disp_h) * sy))
            points[drag_idx] = (ox, oy)
        elif event == cv2.EVENT_LBUTTONUP and drag_idx is not None:
            drag_idx = None
            if len(points) == 4:
                points = _order_quad_points(points)
                status_note = "Corners updated. Click Confirm or drag again"

    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_title, min(1360, total_w), min(820, total_h))
    cv2.setMouseCallback(window_title, _on_mouse)

    try:
        while True:
            canvas = np.full((total_h, total_w, 3), (15, 23, 42), dtype=np.uint8)
            img_vis = original_bgr.copy()

            if len(points) >= 2:
                d_pts = np.round(np.array(points)).astype(np.int32)
                if len(points) == 4:
                    overlay = img_vis.copy()
                    cv2.fillPoly(overlay, [d_pts], (0, 210, 255))
                    cv2.addWeighted(overlay, 0.14, img_vis, 0.86, 0, img_vis)
                    cv2.polylines(img_vis, [d_pts], True, (0, 235, 255), 3, cv2.LINE_AA)
                else:
                    cv2.polylines(img_vis, [d_pts], False, (0, 220, 255), 3, cv2.LINE_AA)

            labels = ("TL", "TR", "BR", "BL")
            for idx, (px, py) in enumerate(points):
                col = (0, 255, 150) if idx == drag_idx else (0, 220, 255)
                cv2.circle(img_vis, (int(px), int(py)), max(10, int(w * 0.008)), col, -1, cv2.LINE_AA)
                tag = labels[idx] if len(points) == 4 else f"P{idx + 1}"
                cv2.putText(img_vis, tag, (int(px) + 14, int(py) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)

            resized = cv2.resize(img_vis, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
            canvas[header_h : header_h + disp_h, :disp_w] = resized

            # Header bar
            cv2.rectangle(canvas, (0, 0), (total_w, header_h), (12, 18, 32), -1)
            cv2.putText(
                canvas,
                f"PARKING FACILITY REGION SELECTION | {w}x{h} | {status_note}",
                (14, 29),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (56, 189, 248),
                1,
                cv2.LINE_AA,
            )

            # Right Panel: Live Preview + Buttons
            cv2.rectangle(canvas, (disp_w, header_h), (total_w, total_h), (20, 29, 49), -1)
            cv2.putText(
                canvas,
                "Selected Region Preview:",
                (disp_w + 18, header_h + 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (235, 242, 252),
                1,
                cv2.LINE_AA,
            )
            prev_box = (disp_w + 20, header_h + 42, panel_w - 40, 220)
            cv2.rectangle(canvas, (prev_box[0], prev_box[1]), (prev_box[0] + prev_box[2], prev_box[1] + prev_box[3]), (10, 15, 28), -1)
            if len(points) == 4:
                ordered = _order_quad_points(points)
                if (ordered[1][0] - ordered[0][0]) >= 60 and (ordered[3][1] - ordered[0][1]) >= 60:
                    crop_img, crop_mode, _, _ = _extract_aoi_patch(original_bgr, ordered)
                    ch, cw = crop_img.shape[:2]
                    ps = min(prev_box[2] / float(cw), prev_box[3] / float(ch))
                    pw, ph = max(20, int(round(cw * ps))), max(20, int(round(ch * ps)))
                    thumb = cv2.resize(crop_img, (pw, ph), interpolation=cv2.INTER_AREA)
                    ox0 = prev_box[0] + (prev_box[2] - pw) // 2
                    oy0 = prev_box[1] + (prev_box[3] - ph) // 2
                    canvas[oy0 : oy0 + ph, ox0 : ox0 + pw] = thumb
                    cv2.putText(
                        canvas,
                        f"AOI: {cw}x{ch} ({crop_mode})",
                        (disp_w + 20, header_h + 286),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (90, 240, 160),
                        1,
                        cv2.LINE_AA,
                    )
                else:
                    cv2.putText(canvas, "Region too small", (disp_w + 48, header_h + 150), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 110, 240), 1)
            else:
                cv2.putText(
                    canvas,
                    f"Placed {len(points)}/4 corners",
                    (disp_w + 72, header_h + 155),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (160, 175, 198),
                    1,
                )

            def _draw_btn(rect: Tuple[int, int, int, int], text: str, bg: Tuple[int, int, int], enabled: bool = True) -> None:
                rx, ry, rw, rh = rect
                col = bg if enabled else (42, 48, 60)
                tcol = (245, 250, 255) if enabled else (130, 140, 155)
                cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), col, -1)
                cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), (95, 125, 165), 1)
                cv2.putText(canvas, text, (rx + 18, ry + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.52, tcol, 1, cv2.LINE_AA)

            _draw_btn(btn_confirm, "CONFIRM REGION  [ENTER]", (28, 128, 72), enabled=(len(points) == 4))
            _draw_btn(btn_redo, "REDO CORNERS  [R]", (145, 95, 24))
            _draw_btn(btn_default, "AUTO-DEFAULT BOX  [D]", (40, 75, 115))
            _draw_btn(btn_cancel, "CANCEL  [Q / ESC]", (125, 42, 48))

            cv2.imshow(window_title, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27) or action_result == "cancel":
                return None
            if key == ord("r"):
                points = []
                status_note = "Cleared corners. Click 4 fresh corners on the photo"
            elif key == ord("d"):
                points = default_aoi_quad_for_image(w, h)
                status_note = "Loaded default quad. Adjust corners or Confirm"
            elif (key in (13, 10, ord("c")) or action_result == "confirm") and len(points) == 4:
                ordered = _order_quad_points(points)
                if (ordered[1][0] - ordered[0][0]) >= 120 and (ordered[3][1] - ordered[0][1]) >= 120:
                    return ordered
                status_note = "Region too small (>= 120x120 needed). Redo or widen corners"
                action_result = None
            try:
                if cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1:
                    return None
            except Exception:
                return None
    finally:
        cv2.destroyAllWindows()


def _fit_panel_tile(img_bgr: Optional[np.ndarray], tile_w: int, tile_h: int, title: str, badge: str = "") -> np.ndarray:
    """Render one labelled visualization tile cleanly inside the 6-stage CV grid."""
    tile = np.full((tile_h, tile_w, 3), (17, 25, 42), dtype=np.uint8)
    head_h = 34
    cv2.rectangle(tile, (0, 0), (tile_w, head_h), (26, 38, 62), -1)
    cv2.putText(tile, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (56, 189, 248), 1, cv2.LINE_AA)
    if badge:
        cv2.putText(tile, badge, (tile_w - min(tile_w - 20, len(badge) * 8 + 12), 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 240, 175), 1, cv2.LINE_AA)
    if img_bgr is not None and img_bgr.size > 0:
        avail_w, avail_h = tile_w - 12, tile_h - head_h - 10
        ih, iw = img_bgr.shape[:2]
        sc = min(avail_w / float(iw), avail_h / float(ih))
        rw, rh = max(10, int(round(iw * sc))), max(10, int(round(ih * sc)))
        thumb = cv2.resize(img_bgr, (rw, rh), interpolation=cv2.INTER_AREA)
        x0 = 6 + (avail_w - rw) // 2
        y0 = head_h + 4 + (avail_h - rh) // 2
        tile[y0 : y0 + rh, x0 : x0 + rw] = thumb
    else:
        cv2.putText(tile, "Stage unavailable", (20, tile_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 155, 175), 1)
    cv2.rectangle(tile, (0, 0), (tile_w - 1, tile_h - 1), (45, 65, 96), 1)
    return tile


def show_cv_pipeline_stages(
    original_bgr: np.ndarray,
    selected_boundary_corners: Sequence[Tuple[float, float]],
    aruco_image_bgr: np.ndarray,
    detection_vis_bgr: np.ndarray,
    aoi_bgr: np.ndarray,
    infra_overlay_bgr: np.ndarray,
    workflow_used: str,
    detected_count: int,
    space_count: int,
    offer_review_controls: bool = True,
) -> str:
    """
    Display all 6 visible Computer Vision pipeline stages side-by-side and return:
      'accept' (proceed & launch), 'edit' (open FacilityAnnotator), or 'cancel'.
    """
    tile_w, tile_h = 440, 310
    boundary_vis = original_bgr.copy()
    if len(selected_boundary_corners) == 4:
        bpts = np.round(np.array(selected_boundary_corners)).astype(np.int32)
        cv2.polylines(boundary_vis, [bpts], True, (0, 230, 255), 4, cv2.LINE_AA)
        for idx, (px, py) in enumerate(selected_boundary_corners):
            cv2.circle(boundary_vis, (int(px), int(py)), 10, (0, 255, 140), -1)
            cv2.putText(boundary_vis, ("TL", "TR", "BR", "BL")[idx], (int(px) + 12, int(py)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 140), 2)

    oh, ow = original_bgr.shape[:2]
    ah, aw = aoi_bgr.shape[:2]
    row1 = np.hstack([
        _fit_panel_tile(original_bgr, tile_w, tile_h, "1. Original Aerial Photograph", f"{ow}x{oh}"),
        _fit_panel_tile(boundary_vis, tile_w, tile_h, "2. Selected Facility Boundary", "4 Corners"),
        _fit_panel_tile(aruco_image_bgr, tile_w, tile_h, "3. Photo + 4 ArUco Markers (40-43)", "Orig" if "Workflow A" in workflow_used else "Copy"),
    ])
    row2 = np.hstack([
        _fit_panel_tile(detection_vis_bgr, tile_w, tile_h, "4. ArUco Detection Output", f"Detected: {detected_count}/4"),
        _fit_panel_tile(aoi_bgr, tile_w, tile_h, "5. Extracted Parking AOI", f"{aw}x{ah}"),
        _fit_panel_tile(infra_overlay_bgr, tile_w, tile_h, "6. Detected Spaces & Road Network", f"{space_count} bays"),
    ])
    grid = np.vstack([row1, row2])
    gw = grid.shape[1]

    hdr = np.full((46, gw, 3), (12, 18, 32), dtype=np.uint8)
    cv2.putText(
        hdr,
        f"CV PIPELINE STAGES | {workflow_used} | Reference Markers Detected: {detected_count}/4",
        (14, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (90, 245, 175) if detected_count == 4 else (90, 130, 245),
        2,
        cv2.LINE_AA,
    )

    ftr_h = 56
    ftr = np.full((ftr_h, gw, 3), (14, 21, 36), dtype=np.uint8)
    btn_acc = (24, 10, 390, 36)
    btn_edit = (440, 10, 390, 36)
    btn_cancel = (860, 10, 220, 36)
    if offer_review_controls:
        for rect, label, col in (
            (btn_acc, "1. ACCEPT PARKING SPACES  [ENTER / 1]", (28, 128, 72)),
            (btn_edit, "2. OPEN ANNOTATION EDITOR  [A / 2]", (145, 95, 24)),
            (btn_cancel, "CANCEL  [Q / ESC]", (125, 42, 48)),
        ):
            rx, ry, rw, rh = rect
            cv2.rectangle(ftr, (rx, ry), (rx + rw, ry + rh), col, -1)
            cv2.putText(ftr, label, (rx + 14, ry + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 250, 255), 1, cv2.LINE_AA)
    else:
        cv2.putText(ftr, "Press [ENTER] / [SPACE] to continue...", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (200, 220, 240), 1)

    composite = np.vstack([hdr, grid, ftr])
    fh_y0 = 46 + grid.shape[0]
    click_choice: Optional[str] = None

    def _on_click(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        nonlocal click_choice
        if event != cv2.EVENT_LBUTTONDOWN or not offer_review_controls:
            return
        ly = y - fh_y0
        for rect, tag in ((btn_acc, "accept"), (btn_edit, "edit"), (btn_cancel, "cancel")):
            rx, ry, rw, rh = rect
            if rx <= x <= rx + rw and ry <= ly <= ry + rh:
                click_choice = tag

    win = "Aerial CV & ArUco Localization Inspector (Stages 1-6)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, min(1340, composite.shape[1]), min(780, composite.shape[0]))
    cv2.setMouseCallback(win, _on_click)
    try:
        while True:
            cv2.imshow(win, composite)
            key = cv2.waitKey(25) & 0xFF
            if click_choice is not None:
                return click_choice
            if key in (13, 10, 32, ord("1")):
                return "accept"
            if offer_review_controls and key in (ord("2"), ord("a"), ord("e")):
                return "edit"
            if key in (ord("q"), 27):
                return "cancel" if offer_review_controls else "accept"
            try:
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    return "accept"
            except Exception:
                return "accept"
    finally:
        cv2.destroyAllWindows()


def run_aoi_corner_editor(
    original_path: Path = config.AERIAL_ORIGINAL_FILE,
    aruco_path: Path = config.AERIAL_ARUCO_FILE,
    aoi_path: Path = config.AERIAL_AOI_FILE,
    config_path: Path = config.AOI_CONFIG_FILE,
) -> Optional[AOIExtractionResult]:
    """
    Interactive OpenCV editor allowing the user to adjust the 4 AOI corners,
    re-embed reference markers 40-43 outside the AOI, detect, and extract.
    """
    orig = cv2.imread(str(original_path))
    if orig is None:
        raise FileNotFoundError(f"Original aerial photo not found at {original_path}")
    h, w = orig.shape[:2]

    quad: List[Tuple[float, float]] = default_aoi_quad_for_image(w, h)
    if config_path.exists():
        try:
            saved = json.loads(config_path.read_text(encoding="utf-8"))
            if len(saved.get("aoi_corners_original", [])) == 4:
                quad = [tuple(float(v) for v in p) for p in saved["aoi_corners_original"]]
        except Exception:
            pass

    selected_idx: Optional[int] = None
    disp_w, disp_h = 1120, int(round(1120 * h / w))
    sx, sy = w / float(disp_w), h / float(disp_h)
    win = "AOI Corner Editor (Drag corners, [ENTER] Embed & Extract, [Q] Quit)"

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        nonlocal selected_idx
        ox, oy = max(25.0, min(w - 25.0, x * sx)), max(25.0, min(h - 25.0, y * sy))
        if event == cv2.EVENT_LBUTTONDOWN:
            dists = [math.hypot(ox - pt[0], oy - pt[1]) for pt in quad]
            best = int(np.argmin(dists))
            if dists[best] < 80.0:
                selected_idx = best
        elif event == cv2.EVENT_MOUSEMOVE and selected_idx is not None:
            quad[selected_idx] = (ox, oy)
        elif event == cv2.EVENT_LBUTTONUP:
            selected_idx = None

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, _on_mouse)

    try:
        while True:
            vis = orig.copy()
            pts = np.round(np.array(quad)).astype(np.int32)
            cv2.polylines(vis, [pts], True, (0, 230, 255), 3, cv2.LINE_AA)
            for idx, (px, py) in enumerate(quad):
                col = (0, 255, 140) if idx == selected_idx else (0, 200, 255)
                cv2.circle(vis, (int(px), int(py)), 14, col, -1)
                cv2.putText(vis, f"C{idx+1}", (int(px) + 16, int(py)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)

            small = cv2.resize(vis, (disp_w, disp_h))
            cv2.rectangle(small, (0, 0), (disp_w, 42), (15, 22, 36), -1)
            cv2.putText(
                small,
                "Drag corners to adjust AOI | [ENTER] Embed 4 ArUco & Extract | [R] Reset Default | [Q] Cancel",
                (14, 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 230, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(win, small)
            key = cv2.waitKey(16) & 0xFF
            if key in (ord("q"), 27):
                return None
            if key == ord("r"):
                quad = default_aoi_quad_for_image(w, h)
            elif key in (13, 10):
                embed_aoi_reference_markers(orig, quad, out_aruco_path=aruco_path)
                res = detect_and_extract_aoi(
                    aruco_image_path=aruco_path,
                    out_aoi_path=aoi_path,
                    out_config_path=config_path,
                )
                print(f"[AOI] {res.message}")
                return res
    finally:
        cv2.destroyAllWindows()
