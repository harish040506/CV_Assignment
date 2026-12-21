"""
Quantitative Computer Vision Evaluation Module.

Evaluates the actual CV pipeline modules on controlled, labelled test data:
  1. ArUco detection rate (lighting, distance, orientation, partial occlusion, multi-marker)
  2. Camera calibration RMS reprojection error & 3D pose stability
  3. Perspective homography coordinate mapping error
  4. Multi-marker Kalman tracking continuity, lost tracks, and recovery
  5. Optical flow & MOG2 motion analysis runtime + marker vs flow consistency
  6. Vision-based parking occupancy Precision, Recall, F1, & confusion matrix
  7. Per-stage pipeline processing time and average FPS

Exports genuine JSON & CSV reports to evaluation_results/.
"""

import csv
from datetime import datetime
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.aoi_detector import detect_and_extract_aoi
from src.camera_calibration import CameraCalibrator, load_calibration
from src.marker_detector import PreprocessConfig, VehicleMarkerDetector
from src.marker_generator import create_marker_image
from src.motion_analyzer import MotionAnalyzer
from src.occupancy_detector import OccupancyDetector, default_slot_rois
from src.parking_space_detector import detect_parking_infrastructure
from src.pose_estimator import PoseEstimator
from src.spatial_mapper import FACILITY_CORNERS, SpatialMapper
from src.vehicle_tracker import VehicleTracker


def _polygon_iou(poly_a: List[List[float]], poly_b: List[List[float]], canvas_hw: Tuple[int, int]) -> float:
    """Exact rasterized intersection-over-union between two 2D polygons."""
    h, w = canvas_hw
    mask_a = np.zeros((h, w), dtype=np.uint8)
    mask_b = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask_a, [np.round(np.array(poly_a)).astype(np.int32)], 255)
    cv2.fillPoly(mask_b, [np.round(np.array(poly_b)).astype(np.int32)], 255)
    inter = int(cv2.countNonZero(cv2.bitwise_and(mask_a, mask_b)))
    union = int(cv2.countNonZero(cv2.bitwise_or(mask_a, mask_b)))
    return float(inter) / float(union) if union > 0 else 0.0


def _select_matching_gt_file(aoi_hw: Tuple[int, int]) -> Optional[Path]:
    """Select the independent manual ground-truth file matching the active AOI geometry."""
    h, w = aoi_hw
    p2_gt = config.FACILITY_DATA_DIR / "photo2_ground_truth.json"
    candidates = [p for p in (p2_gt, config.MANUAL_GROUND_TRUTH_FILE) if p.exists()]
    if not candidates:
        return None
    for cand in candidates:
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
            spaces = data.get("spaces", [])
            if not spaces:
                continue
            max_x = max(p[0] for s in spaces for p in s["polygon"])
            max_y = max(p[1] for s in spaces for p in s["polygon"])
            if max_x <= w + 25.0 and max_y <= h + 25.0 and abs(max_x - w) <= max(180.0, 0.28 * w):
                return cand
        except Exception:
            continue
    return config.MANUAL_GROUND_TRUTH_FILE if config.MANUAL_GROUND_TRUTH_FILE.exists() else None


def evaluate_parking_spaces_against_gt(
    aoi_img: np.ndarray,
    det,
    gt_data: Dict[str, object],
    save_comparison_path: Optional[Path] = None,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """
    Evaluate predicted parking spaces & static occupancy against independent manual
    ground truth, including per-row metrics and visual GT-vs-Prediction comparison.
    """
    gt_spaces = gt_data.get("spaces", [])
    h, w = aoi_img.shape[:2]

    matched_gt = set()
    matched_pred = set()
    tp_det = 0
    ious: List[float] = []
    occ_tp = occ_tn = occ_fp = occ_fn = 0

    row_stats: Dict[int, Dict[str, object]] = {}
    for gt in gt_spaces:
        r = int(gt.get("row", 0))
        st = row_stats.setdefault(r, {"gt_count": 0, "true_positives": 0, "ious": [], "fp_count": 0})
        st["gt_count"] = int(st["gt_count"]) + 1

    for pi, pred in enumerate(det.spaces):
        best_iou = 0.0
        best_gt = None
        for gi, gt in enumerate(gt_spaces):
            if gi in matched_gt:
                continue
            iou = _polygon_iou(pred.polygon, gt["polygon"], (h, w))
            if iou > best_iou:
                best_iou = iou
                best_gt = (gi, gt)
        if best_gt is not None and best_iou >= 0.50:
            matched_gt.add(best_gt[0])
            matched_pred.add(pi)
            tp_det += 1
            ious.append(best_iou)

            gr = int(best_gt[1].get("row", 0))
            row_stats[gr]["true_positives"] = int(row_stats[gr]["true_positives"]) + 1
            row_stats[gr]["ious"].append(best_iou)

            gt_occ = bool(best_gt[1].get("occupied", False))
            pred_occ = pred.static_occupancy == "OCCUPIED"
            occ_tp += int(gt_occ and pred_occ)
            occ_tn += int((not gt_occ) and (not pred_occ))
            occ_fp += int((not gt_occ) and pred_occ)
            occ_fn += int(gt_occ and (not pred_occ))
        else:
            pr = int(pred.row)
            st = row_stats.setdefault(pr, {"gt_count": 0, "true_positives": 0, "ious": [], "fp_count": 0})
            st["fp_count"] = int(st["fp_count"]) + 1

    fp_det = len(det.spaces) - tp_det
    fn_det = len(gt_spaces) - tp_det
    p_det = tp_det / max(1, tp_det + fp_det)
    r_det = tp_det / max(1, tp_det + fn_det)
    f1_det = (2 * p_det * r_det / (p_det + r_det)) if (p_det + r_det) > 0 else 0.0

    per_row: List[Dict[str, object]] = []
    for r, st in sorted(row_stats.items()):
        r_gt = int(st["gt_count"])
        r_tp = int(st["true_positives"])
        r_fp = int(st["fp_count"])
        r_fn = max(0, r_gt - r_tp)
        rp = r_tp / max(1, r_tp + r_fp) if (r_tp + r_fp) > 0 else 0.0
        rr = r_tp / max(1, r_gt) if r_gt > 0 else 0.0
        rf1 = (2 * rp * rr / (rp + rr)) if (rp + rr) > 0 else 0.0
        per_row.append({
            "row": r,
            "gt_count": r_gt,
            "true_positives": r_tp,
            "false_positives": r_fp,
            "missed_count": r_fn,
            "precision": round(rp, 4),
            "recall": round(rr, 4),
            "f1_score": round(rf1, 4),
            "mean_iou": round(float(np.mean(st["ious"])) if st["ious"] else 0.0, 4),
        })

    if save_comparison_path is not None:
        vis_gt = aoi_img.copy()
        vis_pr = aoi_img.copy()
        for gi, gt in enumerate(gt_spaces):
            pts = np.round(np.array(gt["polygon"])).astype(np.int32)
            col = (255, 190, 40) if gi in matched_gt else (50, 50, 245)
            cv2.polylines(vis_gt, [pts], True, col, 2, cv2.LINE_AA)
        for pi, pred in enumerate(det.spaces):
            pts = np.round(np.array(pred.polygon)).astype(np.int32)
            col = (40, 215, 115) if pi in matched_pred else (0, 145, 255)
            cv2.polylines(vis_pr, [pts], True, col, 2, cv2.LINE_AA)
        comp = np.hstack([vis_gt, vis_pr])
        hdr = np.full((38, comp.shape[1], 3), (14, 21, 36), dtype=np.uint8)
        cv2.putText(
            hdr,
            f"Left: Independent GT ({len(gt_spaces)}, Red=Missed) | Right: Predictions ({len(det.spaces)}, Green=TP, Orange=FP) | F1={f1_det:.3f} IoU={float(np.mean(ious)) if ious else 0.0:.3f}",
            (12, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (90, 235, 185),
            1,
            cv2.LINE_AA,
        )
        save_comparison_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_comparison_path), np.vstack([hdr, comp]))

    space_metrics: Dict[str, object] = {
        "gt_available": True,
        "gt_source": str(gt_data.get("source", "Independent Manual GT")),
        "gt_count": len(gt_spaces),
        "detected_count": len(det.spaces),
        "direct_detected_count": sum(1 for s in det.spaces if not getattr(s, "is_inferred", False)),
        "inferred_count": sum(1 for s in det.spaces if getattr(s, "is_inferred", False)),
        "true_positives": tp_det,
        "false_positives": fp_det,
        "false_negatives": fn_det,
        "precision": round(p_det, 4),
        "recall": round(r_det, 4),
        "f1_score": round(f1_det, 4),
        "mean_polygon_iou": round(float(np.mean(ious)) if ious else 0.0, 4),
        "per_row_metrics": per_row,
    }

    tot_occ = occ_tp + occ_tn + occ_fp + occ_fn
    acc_occ = (occ_tp + occ_tn) / max(1, tot_occ)
    p_occ = occ_tp / max(1, occ_tp + occ_fp) if (occ_tp + occ_fp) > 0 else 0.0
    r_occ = occ_tp / max(1, occ_tp + occ_fn) if (occ_tp + occ_fn) > 0 else 0.0
    f1_occ = (2 * p_occ * r_occ / (p_occ + r_occ)) if (p_occ + r_occ) > 0 else 0.0

    occ_metrics: Dict[str, object] = {
        "gt_available": True,
        "confusion_matrix": [[occ_tn, occ_fp], [occ_fn, occ_tp]],
        "accuracy": round(acc_occ, 4),
        "precision": round(p_occ, 4),
        "recall": round(r_occ, 4),
        "f1_score": round(f1_occ, 4),
    }
    return space_metrics, occ_metrics


def evaluate_aerial_infrastructure() -> Dict[str, object]:
    """
    Evaluate Mode 2 aerial CV stages against verified files & independent manual GT:
      - 4-marker AOI detection success rate across brightness variations
      - Parking-space detection Precision, Recall, F1, Mean IoU & per-row breakdown
      - Static aerial-photo occupancy Accuracy, Precision, Recall, F1 vs manual GT
    """
    if not config.AERIAL_ARUCO_FILE.exists() or not config.AERIAL_AOI_FILE.exists():
        return {"available": False, "reason": "Aerial AOI artifacts not generated yet."}

    aruco_img = cv2.imread(str(config.AERIAL_ARUCO_FILE))
    aoi_img = cv2.imread(str(config.AERIAL_AOI_FILE))
    if aruco_img is None or aoi_img is None:
        return {"available": False, "reason": "Failed to decode aerial images."}

    # 1. AOI reference marker detection across nominal + +/- brightness stress
    aoi_trials, aoi_hits = 0, 0
    for scale in (1.0, 0.70, 1.25):
        test_img = np.clip(aruco_img.astype(np.float32) * scale, 0, 255).astype(np.uint8)
        res = detect_and_extract_aoi(aruco_image=test_img, out_aoi_path=Path(config.EVALUATION_DIR / "_tmp_aoi.jpg"), out_config_path=Path(config.EVALUATION_DIR / "_tmp_aoi.json"))
        aoi_trials += 4
        aoi_hits += len(res.detected_marker_ids)

    for tmp_p in (config.EVALUATION_DIR / "_tmp_aoi.jpg", config.EVALUATION_DIR / "_tmp_aoi.json"):
        if tmp_p.exists():
            tmp_p.unlink()

    # 2. Parking space detection & static occupancy vs matching independent manual GT
    t0 = time.perf_counter()
    det = detect_parking_infrastructure(aoi_img, save_json=False)
    infra_ms = (time.perf_counter() - t0) * 1000.0

    space_metrics: Dict[str, object] = {"gt_available": False}
    occ_metrics: Dict[str, object] = {"gt_available": False}

    gt_path = _select_matching_gt_file(aoi_img.shape[:2])
    if gt_path is not None:
        gt_data = json.loads(gt_path.read_text(encoding="utf-8"))
        comp_path = config.EVALUATION_DIR / "aerial_gt_vs_pred_comparison.png"
        space_metrics, occ_metrics = evaluate_parking_spaces_against_gt(
            aoi_img, det, gt_data, save_comparison_path=comp_path
        )

    return {
        "available": True,
        "aoi_dimensions": list(det.aoi_dimensions),
        "aoi_marker_detection_rate": round(aoi_hits / max(1, aoi_trials), 4),
        "aoi_marker_hits": f"{aoi_hits}/{aoi_trials}",
        "hough_line_count": det.hough_line_count,
        "infra_detection_ms": round(infra_ms, 2),
        "parking_space_detection": space_metrics,
        "static_occupancy_classification": occ_metrics,
    }


def _load_or_build_marker(marker_id: int) -> np.ndarray:
    path = config.MARKERS_DIR / f"vehicle_{marker_id:02d}.png"
    if path.exists():
        img = cv2.imread(str(path))
        if img is not None:
            return img
    aruco_dict = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICT_NAME)
    gray = create_marker_image(marker_id, aruco_dict)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _render_marker_on_canvas(
    marker_bgr: np.ndarray,
    size_px: int,
    angle_deg: float = 0.0,
    brightness_scale: float = 1.0,
    brightness_bias: float = 0.0,
    canvas_size: Tuple[int, int] = (1280, 720),
    center: Tuple[int, int] = (640, 360),
    partial_shadow: bool = False,
) -> np.ndarray:
    w, h = canvas_size
    canvas = np.full((h, w, 3), 180, dtype=np.uint8)
    resized = cv2.resize(marker_bgr, (size_px, size_px))

    if abs(angle_deg) > 1e-3:
        rot_m = cv2.getRotationMatrix2D((size_px / 2.0, size_px / 2.0), angle_deg, 1.0)
        resized = cv2.warpAffine(resized, rot_m, (size_px, size_px), borderValue=(255, 255, 255))

    x0 = max(0, center[0] - size_px // 2)
    y0 = max(0, center[1] - size_px // 2)
    x1 = min(w, x0 + size_px)
    y1 = min(h, y0 + size_px)
    canvas[y0:y1, x0:x1] = resized[: y1 - y0, : x1 - x0]

    if partial_shadow:
        # Half-marker shadow / low-contrast occlusion across right half of marker
        canvas[y0:y1, center[0] : x1] = (canvas[y0:y1, center[0] : x1].astype(np.float32) * 0.45).astype(np.uint8)

    return np.clip(canvas.astype(np.float32) * brightness_scale + brightness_bias, 0, 255).astype(np.uint8)


def evaluate_aruco_detection(detector: VehicleMarkerDetector) -> Dict[str, object]:
    """Measure detection rate across lighting, distance, orientation, occlusion, and multi-marker."""
    sample_ids = [0, 1, 2, 3, 4, 5]
    markers = {mid: _load_or_build_marker(mid) for mid in sample_ids}

    conditions = [
        ("baseline_normal", dict(size_px=150, angle_deg=0.0, brightness_scale=1.0, brightness_bias=0.0)),
        ("low_light_0.45x", dict(size_px=150, angle_deg=0.0, brightness_scale=0.45, brightness_bias=-10.0)),
        ("high_glare_1.35x", dict(size_px=150, angle_deg=0.0, brightness_scale=1.35, brightness_bias=35.0)),
        ("far_distance_75px", dict(size_px=75, angle_deg=0.0, brightness_scale=1.0, brightness_bias=0.0)),
        ("mid_distance_120px", dict(size_px=120, angle_deg=0.0, brightness_scale=1.0, brightness_bias=0.0)),
        ("near_distance_220px", dict(size_px=220, angle_deg=0.0, brightness_scale=1.0, brightness_bias=0.0)),
        ("rotated_15deg", dict(size_px=150, angle_deg=15.0, brightness_scale=1.0, brightness_bias=0.0)),
        ("rotated_30deg", dict(size_px=150, angle_deg=30.0, brightness_scale=1.0, brightness_bias=0.0)),
        ("rotated_45deg", dict(size_px=150, angle_deg=45.0, brightness_scale=1.0, brightness_bias=0.0)),
        ("partial_shadow_occlusion", dict(size_px=150, angle_deg=0.0, brightness_scale=1.0, brightness_bias=0.0, partial_shadow=True)),
    ]

    per_condition: Dict[str, Dict[str, float]] = {}
    total_trials = 0
    total_detected = 0
    detect_times_ms: List[float] = []

    for cond_name, params in conditions:
        detector.reset_stability()
        hits = 0
        for mid in sample_ids:
            frame = _render_marker_on_canvas(markers[mid], **params)
            res = detector.detect_detailed(frame)
            detect_times_ms.append(res.total_ms)
            total_trials += 1
            if mid in res.detected_ids:
                hits += 1
                total_detected += 1

        per_condition[cond_name] = {
            "trials": len(sample_ids),
            "detected": hits,
            "detection_rate": round(hits / len(sample_ids), 4),
        }

    # Multi-marker simultaneous frame check (4 markers in one frame)
    multi_canvas = np.full((720, 1280, 3), 185, dtype=np.uint8)
    multi_ids = [0, 1, 2, 3]
    coords = [(260, 200), (880, 200), (260, 520), (880, 520)]
    for mid, (cx, cy) in zip(multi_ids, coords):
        patch = cv2.resize(markers[mid], (130, 130))
        multi_canvas[cy - 65 : cy + 65, cx - 65 : cx + 65] = patch
    m_res = detector.detect_detailed(multi_canvas)
    multi_hits = sum(1 for mid in multi_ids if mid in m_res.detected_ids)
    per_condition["multi_marker_4x"] = {
        "trials": 4,
        "detected": multi_hits,
        "detection_rate": round(multi_hits / 4.0, 4),
    }
    total_trials += 4
    total_detected += multi_hits

    return {
        "test_condition": "controlled_synthetic_image_suite",
        "total_trials": total_trials,
        "total_detected": total_detected,
        "overall_detection_rate": round(total_detected / max(1, total_trials), 4),
        "mean_frame_ms": round(float(np.mean(detect_times_ms)), 3),
        "per_condition": per_condition,
    }


def _build_synthetic_chessboard(
    board_size: Tuple[int, int] = config.CHESSBOARD_SIZE, square_px: int = 36
) -> np.ndarray:
    cols, rows = board_size
    w, h = (cols + 3) * square_px, (rows + 3) * square_px
    board = np.full((h, w), 255, dtype=np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                y0, x0 = (r + 1) * square_px, (c + 1) * square_px
                board[y0 : y0 + square_px, x0 : x0 + square_px] = 0
    return cv2.cvtColor(board, cv2.COLOR_GRAY2BGR)


def evaluate_calibration_pose_and_homography(detector: VehicleMarkerDetector) -> Dict[str, object]:
    """Evaluate calibration RMS error, 3D pose stability, and spatial mapping error."""
    saved = load_calibration()
    if saved is not None:
        calib = saved
        calib_source = "saved_physical_camera_calibration"
    else:
        calib_source = "controlled_synthetic_chessboard_validation"
        board = _build_synthetic_chessboard()
        bh, bw = board.shape[:2]
        src_pts = np.float32([[0, 0], [bw, 0], [bw, bh], [0, bh]])
        tilts = [
            [(180, 110), (1040, 130), (1010, 610), (200, 600)],
            [(220, 90), (1060, 150), (990, 640), (160, 580)],
            [(150, 140), (980, 95), (1050, 590), (230, 635)],
            [(240, 130), (1010, 115), (960, 570), (260, 590)],
            [(170, 100), (1080, 110), (1090, 620), (180, 610)],
            [(260, 120), (990, 160), (970, 630), (210, 560)],
        ]
        views = [
            cv2.warpPerspective(
                board, cv2.getPerspectiveTransform(src_pts, np.float32(dst)), (1280, 720), borderValue=(220, 220, 220)
            )
            for dst in tilts
        ]
        calib = CameraCalibrator().calibrate_from_images(views, min_views=4)

    pose_estimator = PoseEstimator(calibration=calib, marker_size_m=config.PHYSICAL_MARKER_SIZE_M, auto_load=False)
    m0 = _load_or_build_marker(0)
    tvecs, yaws, pose_times_ms = [], [], []
    rng = np.random.default_rng(42)

    for _ in range(15):
        jx = int(640 + rng.integers(-1, 2))
        jy = int(360 + rng.integers(-1, 2))
        frame = _render_marker_on_canvas(m0, size_px=160, center=(jx, jy))
        det_res = detector.detect_detailed(frame)
        t0 = time.perf_counter()
        poses = pose_estimator.estimate_poses(det_res.detections)
        pose_times_ms.append((time.perf_counter() - t0) * 1000.0)
        if poses:
            tvecs.append(poses[0].tvec.flatten())
            yaws.append(poses[0].euler_deg[2])

    tvec_arr = np.array(tvecs) if tvecs else np.zeros((1, 3))
    tvec_std_m = float(np.mean(np.std(tvec_arr, axis=0))) if len(tvecs) > 1 else 0.0
    yaw_std_deg = float(np.std(yaws)) if len(yaws) > 1 else 0.0

    # Sensitivity check: moving/scaling/rotating marker shifts (X, Y, Z, Yaw)
    p_center = pose_estimator.estimate_poses(detector.detect_detailed(_render_marker_on_canvas(m0, size_px=160, center=(640, 360))).detections)
    p_right = pose_estimator.estimate_poses(detector.detect_detailed(_render_marker_on_canvas(m0, size_px=160, center=(800, 360))).detections)
    p_up = pose_estimator.estimate_poses(detector.detect_detailed(_render_marker_on_canvas(m0, size_px=160, center=(640, 240))).detections)
    p_far = pose_estimator.estimate_poses(detector.detect_detailed(_render_marker_on_canvas(m0, size_px=110, center=(640, 360))).detections)
    p_rot = pose_estimator.estimate_poses(detector.detect_detailed(_render_marker_on_canvas(m0, size_px=160, angle_deg=25.0, center=(640, 360))).detections)

    pose_sensitivity = {
        "dx_shift_m": round(p_right[0].position_m[0] - p_center[0].position_m[0], 4) if p_center and p_right else 0.0,
        "dy_shift_m": round(p_up[0].position_m[1] - p_center[0].position_m[1], 4) if p_center and p_up else 0.0,
        "dz_far_m": round(p_far[0].position_m[2] - p_center[0].position_m[2], 4) if p_center and p_far else 0.0,
        "dyaw_deg": round(p_rot[0].euler_deg[2] - p_center[0].euler_deg[2], 2) if p_center and p_rot else 0.0,
    }

    # Perspective mapping accuracy test
    mapper = SpatialMapper(auto_load=False)
    cam_pts = [(120.0, 90.0), (1160.0, 110.0), (1130.0, 650.0), (150.0, 630.0)]
    val = mapper.estimate_from_points(cam_pts, FACILITY_CORNERS)

    return {
        "calibration_source": calib_source,
        "reprojection_error_px": round(calib.reprojection_error, 4),
        "pose_observations": len(tvecs),
        "tvec_std_m": round(tvec_std_m, 6),
        "yaw_std_deg": round(yaw_std_deg, 4),
        "mean_pose_ms": round(float(np.mean(pose_times_ms)), 3) if pose_times_ms else 0.0,
        "pose_sensitivity": pose_sensitivity,
        "homography_reprojection_error_px": round(val.reprojection_error_px, 4),
        "homography_condition_number": round(val.condition_number, 2),
    }


def evaluate_tracking_and_motion(detector: VehicleMarkerDetector) -> Dict[str, object]:
    """Evaluate Kalman tracking continuity/recovery and optical-flow motion."""
    tracker = VehicleTracker(max_missing_frames=12)
    motion = MotionAnalyzer()
    spatial = SpatialMapper(auto_load=False)
    spatial.estimate_from_points([(120, 80), (1160, 80), (1160, 640), (120, 640)], FACILITY_CORNERS)

    m1 = _load_or_build_marker(1)
    m2 = _load_or_build_marker(2)
    track_times_ms, motion_times_ms, pos_errors = [], [], []
    matched_frames, expected_obs = 0, 0
    flow_diffs: List[float] = []

    for step_idx in range(30):
        canvas = np.full((720, 1280, 3), 185, dtype=np.uint8)
        cx1, cy1, s = 280 + step_idx * 18, 250, 120
        canvas[cy1 - s // 2 : cy1 + s // 2, cx1 - s // 2 : cx1 + s // 2] = cv2.resize(m1, (s, s))
        expected_obs += 1

        cx2, cy2 = 280 + step_idx * 16, 480
        m2_visible = not (12 <= step_idx <= 18)
        if m2_visible:
            canvas[cy2 - s // 2 : cy2 + s // 2, cx2 - s // 2 : cx2 + s // 2] = cv2.resize(m2, (s, s))
            expected_obs += 1

        det_res = detector.detect_detailed(canvas)
        m_res = motion.analyze(canvas, det_res.detections)
        motion_times_ms.append(m_res.elapsed_ms)
        if 1 in m_res.marker_flow_comparisons and step_idx > 1:
            md, fd = m_res.marker_flow_comparisons[1]
            flow_diffs.append(abs(md - fd))

        t0 = time.perf_counter()
        tracks = tracker.update(det_res.detections, dt=1.0 / 30.0, spatial_mapper=spatial)
        track_times_ms.append((time.perf_counter() - t0) * 1000.0)

        if 1 in tracks:
            matched_frames += 1
            pos_errors.append(math.hypot(tracks[1].current_center[0] - cx1, tracks[1].current_center[1] - cy1))
        if m2_visible and 2 in tracks:
            matched_frames += 1
            pos_errors.append(math.hypot(tracks[2].current_center[0] - cx2, tracks[2].current_center[1] - cy2))

    return {
        "test_condition": "controlled_30frame_occlusion_sequence",
        "continuity_rate": round(matched_frames / max(1, expected_obs), 4),
        "lost_track_count": tracker.total_lost_events,
        "recovery_count": tracker.total_recovery_events,
        "recovery_rate": round(tracker.total_recovery_events / max(1, tracker.total_lost_events), 4),
        "mean_center_error_px": round(float(np.mean(pos_errors)), 3) if pos_errors else 0.0,
        "mean_track_ms": round(float(np.mean(track_times_ms)), 3),
        "mean_motion_ms": round(float(np.mean(motion_times_ms)), 3),
        "mean_marker_vs_flow_diff_px": round(float(np.mean(flow_diffs)), 3) if flow_diffs else 0.0,
    }


def evaluate_occupancy(detector: VehicleMarkerDetector) -> Dict[str, object]:
    """
    Evaluate vision-based parking occupancy classification (Precision, Recall, F1,
    and 2x2 confusion matrix) using textured bay images, empty shadows, MOG2
    foreground silhouettes, ArUco ROIs, and out-of-FOV 'unknown' state validation.
    """
    spatial = SpatialMapper(auto_load=False)
    spatial.estimate_from_points([(80.0, 60.0), (1200.0, 60.0), (1200.0, 660.0), (80.0, 660.0)], FACILITY_CORNERS)

    rois = default_slot_rois()
    occ_aruco = OccupancyDetector(slot_rois=rois, confirm_frames=3, mode="aruco")
    occ_fg = OccupancyDetector(slot_rois=default_slot_rois(), confirm_frames=3, mode="foreground")
    motion = MotionAnalyzer(min_contour_area=300)

    # Manually labelled ground truth (independent occupied car bays vs empty textured bays)
    occupied_truth: Dict[str, int] = {"P1": 0, "P3": 1, "P7": 2, "P10": 3, "P12": 4}
    markers = {mid: _load_or_build_marker(mid) for mid in occupied_truth.values()}

    rng = np.random.default_rng(123)
    noise = rng.integers(-6, 7, size=(720, 1280, 3), dtype=np.int16)
    base_bg = np.clip(np.full((720, 1280, 3), 185, dtype=np.int16) + noise, 0, 255).astype(np.uint8)
    for roi in rois:
        x, y, w, h = roi.facility_rect
        cam_poly = spatial.facility_to_camera([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])
        assert cam_poly is not None
        pts = np.round(cam_poly).astype(np.int32)
        cv2.polylines(base_bg, [pts], True, (130, 130, 130), 2)
        # Subtle empty-bay floor shadow texture on P2 and P8 to test clutter robustness
        if roi.slot_id in ("P2", "P8"):
            cx, cy = int(np.mean(pts[:, 0])), int(np.mean(pts[:, 1]))
            cv2.rectangle(base_bg, (cx - 28, cy - 16), (cx + 28, cy + 16), (170, 170, 170), -1)

    # Train MOG2 on clean empty lot frames with realistic sensor noise
    for _ in range(10):
        jitter = rng.integers(-3, 4, size=(720, 1280, 3), dtype=np.int16)
        bg_sample = np.clip(base_bg.astype(np.int16) + jitter, 0, 255).astype(np.uint8)
        motion.analyze(bg_sample, [])

    # Build occupied scene with vehicle footprints + ArUco roof markers
    occ_scene = base_bg.copy()
    for roi in rois:
        if roi.slot_id in occupied_truth:
            x, y, w, h = roi.facility_rect
            cam_poly = spatial.facility_to_camera([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])
            assert cam_poly is not None
            pts = np.round(cam_poly).astype(np.int32)
            cx, cy = int(np.mean(pts[:, 0])), int(np.mean(pts[:, 1]))
            cv2.rectangle(occ_scene, (cx - 40, cy - 42), (cx + 40, cy + 42), (45, 55, 72), -1)
            mid = occupied_truth[roi.slot_id]
            ms = 68
            occ_scene[cy - ms // 2 : cy + ms // 2, cx - ms // 2 : cx + ms // 2] = cv2.resize(markers[mid], (ms, ms))

    occ_times_ms, final_aruco, final_fg = [], {}, {}
    for _ in range(4):
        det_res = detector.detect_detailed(occ_scene)
        m_res = motion.analyze(occ_scene, det_res.detections)
        t0 = time.perf_counter()
        final_aruco = occ_aruco.analyze_frame(occ_scene, det_res.detections, spatial_mapper=spatial, foreground_mask=m_res.foreground_mask)
        occ_times_ms.append((time.perf_counter() - t0) * 1000.0)
        final_fg = occ_fg.analyze_frame(occ_scene, det_res.detections, spatial_mapper=spatial, foreground_mask=m_res.foreground_mask)

    tp = tn = fp = fn = 0
    ftp = ftn = ffp = ffn = 0
    for roi in rois:
        gt = roi.slot_id in occupied_truth
        a_obs = final_aruco[roi.slot_id]
        a_pred = a_obs.status == "occupied"
        tp += int(gt and a_pred)
        tn += int((not gt) and (not a_pred))
        fp += int((not gt) and a_pred)
        fn += int(gt and (not a_pred))

        f_obs = final_fg[roi.slot_id]
        f_pred = f_obs.status == "occupied"
        ftp += int(gt and f_pred)
        ftn += int((not gt) and (not f_pred))
        ffp += int((not gt) and f_pred)
        ffn += int(gt and (not f_pred))

    def _prf(tp_v: int, fp_v: int, fn_v: int, tn_v: int) -> Dict[str, object]:
        p = tp_v / (tp_v + fp_v) if (tp_v + fp_v) > 0 else 0.0
        r = tp_v / (tp_v + fn_v) if (tp_v + fn_v) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        return {
            "correct_occupied_tp": tp_v,
            "correct_available_tn": tn_v,
            "false_occupied_fp": fp_v,
            "false_available_fn": fn_v,
            "confusion_matrix": [[tn_v, fp_v], [fn_v, tp_v]],
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1_score": round(f1, 4),
        }

    return {
        "test_condition": "controlled_textured_12slot_overhead_view",
        "methodology_limitation": (
            "Evaluated on synthetic textured bay images with MOG2 background reference and lighting noise; "
            "live physical webcam validation requires real parking surface ROIs."
        ),
        "aruco_roi_occupancy": _prf(tp, fp, fn, tn),
        "foreground_mog2_occupancy": _prf(ftp, ffp, ffn, ftn),
        "mean_occupancy_ms": round(float(np.mean(occ_times_ms)), 3),
    }


def evaluate_pipeline_performance() -> Dict[str, object]:
    """Benchmark end-to-end per-frame CV pipeline latency and FPS."""
    detector = VehicleMarkerDetector(preprocess_config=PreprocessConfig(mode=config.PREPROCESS_DEFAULT_MODE))
    saved = load_calibration()
    if saved is not None:
        calib = saved
    else:
        board = _build_synthetic_chessboard()
        bh, bw = board.shape[:2]
        src_pts = np.float32([[0, 0], [bw, 0], [bw, bh], [0, bh]])
        calib_views = [
            cv2.warpPerspective(
                board, cv2.getPerspectiveTransform(src_pts, np.float32(dst)), (1280, 720), borderValue=(220, 220, 220)
            )
            for dst in [
                [(180, 110), (1040, 130), (1010, 610), (200, 600)],
                [(220, 90), (1060, 150), (990, 640), (160, 580)],
                [(150, 140), (980, 95), (1050, 590), (230, 635)],
                [(240, 130), (1010, 115), (960, 570), (260, 590)],
            ]
        ]
        calib = CameraCalibrator().calibrate_from_images(calib_views, min_views=4)

    pose_est = PoseEstimator(calibration=calib, auto_load=False)
    spatial = SpatialMapper(auto_load=False)
    spatial.estimate_from_points([(80.0, 60.0), (1200.0, 60.0), (1200.0, 660.0), (80.0, 660.0)], FACILITY_CORNERS)
    motion = MotionAnalyzer()
    tracker = VehicleTracker()
    occ = OccupancyDetector()

    m0 = _load_or_build_marker(0)
    frame = _render_marker_on_canvas(m0, size_px=150)

    pre_ms, det_ms, pose_ms, mot_ms, trk_ms, occ_ms, tot_ms = [], [], [], [], [], [], []
    for _ in range(25):
        t0 = time.perf_counter()
        d_res = detector.detect_detailed(frame)
        t1 = time.perf_counter()
        pose_est.estimate_poses(d_res.detections)
        t2 = time.perf_counter()
        m_res = motion.analyze(frame, d_res.detections)
        t3 = time.perf_counter()
        tracker.update(d_res.detections, dt=1.0 / 30.0, spatial_mapper=spatial)
        t4 = time.perf_counter()
        occ.analyze_frame(frame, d_res.detections, spatial_mapper=spatial, foreground_mask=m_res.foreground_mask)
        t5 = time.perf_counter()

        pre_ms.append(d_res.preprocess_ms)
        det_ms.append(d_res.detect_ms)
        pose_ms.append((t2 - t1) * 1000.0)
        mot_ms.append((t3 - t2) * 1000.0)
        trk_ms.append((t4 - t3) * 1000.0)
        occ_ms.append((t5 - t4) * 1000.0)
        tot_ms.append((t5 - t0) * 1000.0)

    avg_total = float(np.mean(tot_ms))
    return {
        "frames_benchmarked": 25,
        "resolution": "1280x720",
        "avg_frame_ms": round(avg_total, 3),
        "avg_fps": round(1000.0 / avg_total, 2) if avg_total > 0 else 0.0,
        "stages_ms": {
            "preprocess_ms": round(float(np.mean(pre_ms)), 3),
            "aruco_detect_ms": round(float(np.mean(det_ms)), 3),
            "pose_estimation_ms": round(float(np.mean(pose_ms)), 3),
            "motion_analysis_ms": round(float(np.mean(mot_ms)), 3),
            "tracking_ms": round(float(np.mean(trk_ms)), 3),
            "occupancy_ms": round(float(np.mean(occ_ms)), 3),
        },
    }


def run_full_evaluation(output_dir: Path = config.EVALUATION_DIR) -> Dict[str, object]:
    """Run all quantitative CV benchmarks and save JSON, CSV, and CV charts."""
    detector = VehicleMarkerDetector()
    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "aruco_detection": evaluate_aruco_detection(detector),
        "calibration_and_pose": evaluate_calibration_pose_and_homography(detector),
        "tracking_and_motion": evaluate_tracking_and_motion(detector),
        "occupancy_detection": evaluate_occupancy(detector),
        "pipeline_performance": evaluate_pipeline_performance(),
        "aerial_infrastructure": evaluate_aerial_infrastructure(),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "cv_evaluation_report.json"
    csv_path = output_dir / "cv_evaluation_summary.csv"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    ar = report["aruco_detection"]
    cp = report["calibration_and_pose"]
    tr = report["tracking_and_motion"]
    oc = report["occupancy_detection"]["aruco_roi_occupancy"]
    pf = report["pipeline_performance"]

    rows = [
        ("aruco_detection", "overall_detection_rate", ar["overall_detection_rate"], ar["test_condition"]),
        ("aruco_detection", "mean_frame_ms", ar["mean_frame_ms"], ar["test_condition"]),
        ("calibration_and_pose", "reprojection_error_px", cp["reprojection_error_px"], cp["calibration_source"]),
        ("calibration_and_pose", "tvec_std_m", cp["tvec_std_m"], cp["calibration_source"]),
        ("calibration_and_pose", "yaw_std_deg", cp["yaw_std_deg"], cp["calibration_source"]),
        ("spatial_mapping", "homography_reprojection_error_px", cp["homography_reprojection_error_px"], "4-point planar mapping"),
        ("tracking", "continuity_rate", tr["continuity_rate"], tr["test_condition"]),
        ("tracking", "recovery_rate", tr["recovery_rate"], tr["test_condition"]),
        ("tracking", "mean_center_error_px", tr["mean_center_error_px"], tr["test_condition"]),
        ("occupancy_aruco_roi", "precision", oc["precision"], report["occupancy_detection"]["test_condition"]),
        ("occupancy_aruco_roi", "recall", oc["recall"], report["occupancy_detection"]["test_condition"]),
        ("occupancy_aruco_roi", "f1_score", oc["f1_score"], report["occupancy_detection"]["test_condition"]),
        ("pipeline_performance", "avg_fps", pf["avg_fps"], pf["resolution"]),
        ("pipeline_performance", "avg_frame_ms", pf["avg_frame_ms"], pf["resolution"]),
    ]

    ae = report.get("aerial_infrastructure", {})
    if ae.get("available"):
        sp_m = ae.get("parking_space_detection", {})
        so_m = ae.get("static_occupancy_classification", {})
        rows.extend([
            ("aerial_aoi", "marker_detection_rate", ae.get("aoi_marker_detection_rate", 0.0), str(ae.get("aoi_marker_hits", ""))),
            ("aerial_space_detection", "precision", sp_m.get("precision", 0.0), "vs_manual_ground_truth"),
            ("aerial_space_detection", "recall", sp_m.get("recall", 0.0), "vs_manual_ground_truth"),
            ("aerial_space_detection", "f1_score", sp_m.get("f1_score", 0.0), "vs_manual_ground_truth"),
            ("aerial_space_detection", "mean_polygon_iou", sp_m.get("mean_polygon_iou", 0.0), "vs_manual_ground_truth"),
            ("aerial_static_occupancy", "accuracy", so_m.get("accuracy", 0.0), "real_aerial_aoi_photo"),
            ("aerial_static_occupancy", "f1_score", so_m.get("f1_score", 0.0), "real_aerial_aoi_photo"),
        ])

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["category", "metric", "value", "condition_or_source"])
        writer.writerows(rows)

    print("\n" + "=" * 66)
    print("  COMPUTER VISION QUANTITATIVE EVALUATION SUMMARY")
    print("=" * 66)
    print(f"  ArUco Detection Rate         : {ar['overall_detection_rate']*100:.1f}% ({ar['total_detected']}/{ar['total_trials']})")
    print(f"  Calibration Reproj. Error    : {cp['reprojection_error_px']} px ({cp['calibration_source']})")
    print(f"  Pose Stability (tvec/yaw)    : {cp['tvec_std_m']} m / {cp['yaw_std_deg']} deg")
    print(f"  Homography Mapping Error     : {cp['homography_reprojection_error_px']} px")
    print(f"  Tracking Continuity/Recovery : {tr['continuity_rate']*100:.1f}% | Recovery={tr['recovery_rate']*100:.1f}%")
    print(f"  Occupancy (ArUco ROI) P/R/F1 : {oc['precision']} / {oc['recall']} / {oc['f1_score']}")
    if ae.get("available") and ae.get("parking_space_detection", {}).get("gt_available"):
        spd = ae["parking_space_detection"]
        soc = ae["static_occupancy_classification"]
        print(f"  Aerial AOI Refs ({ae['aoi_marker_hits']})    : {ae['aoi_marker_detection_rate']*100:.1f}%")
        print(f"  Aerial Bays P/R/F1/IoU       : {spd['precision']} / {spd['recall']} / {spd['f1_score']} / IoU={spd['mean_polygon_iou']}")
        print(f"  Aerial Photo Occ Acc/F1      : {soc['accuracy']} / {soc['f1_score']}")
    print(f"  Full CV Pipeline Speed       : {pf['avg_fps']} FPS ({pf['avg_frame_ms']} ms/frame)")
    print("-" * 66)
    print(f"  Saved JSON: {json_path}")
    print(f"  Saved CSV : {csv_path}")
    print("=" * 66)

    return report


if __name__ == "__main__":
    run_full_evaluation()
