"""
Multi-Scale, Orientation-Aware Computer Vision Parking Space & Road Infrastructure Detector.

Operates STRICTLY inside the extracted AOI image, executing two clearly separated passes:
  Pass 1 — Permanent Parking-Space Geometry & Row Reasoning:
    1. Multi-representation preprocessing: bilateral-filtered luma + CLAHE, Lab b*-channel
       and HSV yellow/white paint enhancement, adaptive thresholding, thin-ridge car-glare
       suppression, Canny edges, and green-only vegetation masking.
    2. Multi-scale line extraction (scales 1.0x and 0.75x) using Probabilistic Hough
       Transform over both paint masks and paint-guided Canny edges, plus closed-bay contour
       candidates.
    3. Orientation-aware coordinate alignment (rotating to the dominant parallel divider axis
       so vertical, horizontal, and angled/herringbone parking stalls share one unified model).
    4. Periodic row-lattice fitting to filter vehicle side-edge artifacts, snap true stall
       depths/endpoints, and geometrically propose occluded interior dividers with explicit
       `is_inferred=True` provenance and evidence-backed confidence scores (0.0..1.0).
    5. Polygon NMS deduplication across scales and candidates.

  Pass 2 — Independent Static Occupancy Classification:
    Evaluates the shrunk interior of each finalized bay against its local row asphalt
    baseline (`AVAILABLE`, `OCCUPIED`, or `UNKNOWN`), so parked cars covering stripes do not
    erase permanent bay geometry.
"""

from dataclasses import dataclass, field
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
from src.facility_data_manager import (
    ParkingSpaceRecord,
    RoadNodeRecord,
    RoadSegmentRecord,
    save_facility_metadata,
    save_parking_layout,
    save_road_network,
)


@dataclass
class InfrastructureDetectionResult:
    """Outputs and visual CV stage frames from AOI infrastructure analysis."""

    aoi_dimensions: Tuple[int, int]
    spaces: List[ParkingSpaceRecord]
    nodes: List[RoadNodeRecord]
    segments: List[RoadSegmentRecord]
    entry_node: str
    exit_node: str
    controlled_nodes: List[str]
    hough_line_count: int
    stage_frames: Dict[str, np.ndarray] = field(default_factory=dict)
    dominant_orientation_deg: float = 90.0
    estimated_bay_width_px: float = 0.0
    estimated_bay_depth_px: float = 0.0
    candidate_count: int = 0
    direct_count: int = 0
    inferred_count: int = 0
    quality_warning: Optional[str] = None


@dataclass
class _LineSegment2D:
    x1: float
    y1: float
    x2: float
    y2: float
    theta_deg: float
    length: float
    paint_support: float
    scale: float


@dataclass
class _DividerCluster:
    u: float
    v_min: float
    v_max: float
    support: float
    member_count: int


def cx_cy_shrink(pts: np.ndarray, factor: float = 0.72) -> np.ndarray:
    c = np.mean(pts, axis=0)
    return c + (pts - c) * factor


def _polygon_iou_fast(poly_a: Sequence[Sequence[float]], poly_b: Sequence[Sequence[float]], hw: Tuple[int, int]) -> float:
    pa = np.asarray(poly_a, dtype=np.float32)
    pb = np.asarray(poly_b, dtype=np.float32)
    ax0, ay0 = np.min(pa, axis=0)
    ax1, ay1 = np.max(pa, axis=0)
    bx0, by0 = np.min(pb, axis=0)
    bx1, by1 = np.max(pb, axis=0)
    if ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0:
        return 0.0
    ix0 = max(0, int(math.floor(min(ax0, bx0))))
    iy0 = max(0, int(math.floor(min(ay0, by0))))
    ix1 = min(hw[1], int(math.ceil(max(ax1, bx1))) + 1)
    iy1 = min(hw[0], int(math.ceil(max(ay1, by1))) + 1)
    bw, bh = ix1 - ix0, iy1 - iy0
    if bw <= 1 or bh <= 1:
        return 0.0
    ma = np.zeros((bh, bw), dtype=np.uint8)
    mb = np.zeros((bh, bw), dtype=np.uint8)
    off = np.array([[ix0, iy0]], dtype=np.int32)
    cv2.fillPoly(ma, [np.round(pa).astype(np.int32) - off], 255)
    cv2.fillPoly(mb, [np.round(pb).astype(np.int32) - off], 255)
    inter = int(cv2.countNonZero(cv2.bitwise_and(ma, mb)))
    if inter == 0:
        return 0.0
    union = int(cv2.countNonZero(cv2.bitwise_or(ma, mb)))
    return float(inter) / float(union) if union > 0 else 0.0


def _rotate_pts(pts: np.ndarray, center: Tuple[float, float], angle_deg: float) -> np.ndarray:
    """Rotate Nx2 points counter-clockwise by angle_deg around center."""
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    shifted = np.asarray(pts, dtype=np.float64) - np.array([center[0], center[1]], dtype=np.float64)
    out = np.empty_like(shifted)
    out[:, 0] = shifted[:, 0] * c - shifted[:, 1] * s + center[0]
    out[:, 1] = shifted[:, 0] * s + shifted[:, 1] * c + center[1]
    return out


def _apply_affine_pts(pts: np.ndarray, mat_2x3: np.ndarray) -> np.ndarray:
    """Apply a 2x3 affine matrix cleanly to Nx2 float64 coordinates."""
    arr = np.asarray(pts, dtype=np.float64)
    ones = np.ones((arr.shape[0], 1), dtype=np.float64)
    hom = np.hstack([arr, ones])
    return hom @ mat_2x3.T


def _compute_row_frame_affine(
    segments: List[_LineSegment2D],
    theta_stall: float,
    hw: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int], bool]:
    """
    Build forward (AOI -> canonical row frame where dividers are vertical & rows horizontal)
    and inverse 2x3 affine transforms + padded bounds, supporting:
      - Vertical 90 deg stalls (exact identity)
      - Horizontal 0 deg stalls
      - Camera-rotated rectangular stalls
      - Slanted/echelon/herringbone parallelogram stalls (45/60 deg dividers along horizontal aisles)
    Returns (M_fwd, M_inv, (rot_w, rot_h), is_identity).
    """
    h, w = hw
    # Find dominant cross-row axis among lines angled >= 25 deg from theta_stall
    cross_hist = np.zeros(180, dtype=np.float64)
    for seg in segments:
        ang_diff = abs(((seg.theta_deg - theta_stall + 90.0) % 180.0) - 90.0)
        if ang_diff >= 25.0:
            b = int(round(seg.theta_deg)) % 180
            cross_hist[b] += seg.length * (0.4 + 0.6 * seg.paint_support)

    ortho_row = (theta_stall + 90.0) % 180.0
    if float(np.max(cross_hist)) > 0.0:
        ext = np.concatenate([cross_hist[-4:], cross_hist, cross_hist[:4]])
        sm = np.convolve(ext, np.ones(9) / 9.0, mode="valid")
        peak_cross = float(int(np.argmax(sm)))
        aligned_cross = [
            seg for seg in segments
            if abs(((seg.theta_deg - peak_cross + 90.0) % 180.0) - 90.0) <= 12.0
        ]
        if aligned_cross:
            vx = sum(s.length * s.paint_support * math.cos(2.0 * math.radians(s.theta_deg)) for s in aligned_cross)
            vy = sum(s.length * s.paint_support * math.sin(2.0 * math.radians(s.theta_deg)) for s in aligned_cross)
            if abs(vx) > 1e-6 or abs(vy) > 1e-6:
                peak_cross = (0.5 * math.degrees(math.atan2(vy, vx))) % 180.0
        theta_row = peak_cross
    else:
        theta_row = ortho_row

    # Identity shortcut for standard axis-aligned vertical stalls
    if abs(((theta_stall - 90.0 + 90.0) % 180.0) - 90.0) <= 6.0 and abs(((theta_row - 0.0 + 90.0) % 180.0) - 90.0) <= 8.0:
        eye = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        return eye, eye.copy(), (w, h), True

    e_row = np.array([math.cos(math.radians(theta_row)), math.sin(math.radians(theta_row))], dtype=np.float64)
    if e_row[0] < -0.25 or (abs(e_row[0]) <= 0.25 and e_row[1] < 0):
        e_row = -e_row

    # If row axis is within 12 deg of perpendicular to divider, snap to exact perpendicular (no artificial shear)
    e_div = np.array([math.cos(math.radians(theta_stall)), math.sin(math.radians(theta_stall))], dtype=np.float64)
    if abs(float(np.dot(e_row, e_div))) <= 0.21:
        e_div = np.array([-e_row[1], e_row[0]], dtype=np.float64)
    # Orient e_div right-handed (det > 0 in image coords means e_div points downward/away properly)
    if (e_row[0] * e_div[1] - e_row[1] * e_div[0]) < 0:
        e_div = -e_div

    basis = np.column_stack([e_row, e_div])  # p_aoi = B @ [u, v]^T
    inv_2x2 = np.linalg.inv(basis)

    corners = np.array([[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]], dtype=np.float64)
    mapped = corners @ inv_2x2.T
    u_min, v_min = float(np.min(mapped[:, 0])), float(np.min(mapped[:, 1]))
    u_max, v_max = float(np.max(mapped[:, 0])), float(np.max(mapped[:, 1]))

    pad = 8.0
    rot_w = max(120, int(math.ceil(u_max - u_min + 2 * pad)))
    rot_h = max(120, int(math.ceil(v_max - v_min + 2 * pad)))
    tx = -u_min + pad
    ty = -v_min + pad

    m_fwd = np.array(
        [[inv_2x2[0, 0], inv_2x2[0, 1], tx], [inv_2x2[1, 0], inv_2x2[1, 1], ty]],
        dtype=np.float64,
    )
    m_inv_full = np.linalg.inv(np.vstack([m_fwd, [0.0, 0.0, 1.0]]))
    m_inv = m_inv_full[:2, :].copy()
    return m_fwd, m_inv, (rot_w, rot_h), False


def _preprocess_aoi(aoi_bgr: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Build multi-representation CV maps preserving narrow paint lines (white or yellow)
    across shadows while suppressing wide uniform vehicle body glare and green vegetation.
    """
    h, w = aoi_bgr.shape[:2]
    gray = cv2.cvtColor(aoi_bgr, cv2.COLOR_BGR2GRAY)
    bilat = cv2.bilateralFilter(gray, 5, 32, 32)
    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8)).apply(bilat)

    hsv = cv2.cvtColor(aoi_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(aoi_bgr, cv2.COLOR_BGR2Lab)

    # Pure green vegetation mask (H >= 36 avoids suppressing warm yellow paint lines)
    grass_mask = cv2.inRange(hsv, (36, 45, 20), (92, 255, 228))
    grass_mask = cv2.morphologyEx(
        grass_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )
    grass_excl = cv2.dilate(grass_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    not_grass = cv2.bitwise_not(grass_excl)

    # 1. Thin yellow paint cue (HSV + Lab b*-channel gated by saturation so warm tan/grey concrete never fires)
    k_thin = max(7, min(15, int(round(min(h, w) * 0.016)) | 1))
    k_elem = cv2.getStructuringElement(cv2.MORPH_RECT, (k_thin, k_thin))
    yellow_hsv_raw = cv2.inRange(hsv, (12, 42, 75), (34, 255, 255))
    b_tophat = cv2.morphologyEx(lab[:, :, 2], cv2.MORPH_TOPHAT, k_elem)
    luma_tophat = cv2.morphologyEx(clahe, cv2.MORPH_TOPHAT, k_elem)
    yellow_sat = np.where(hsv[:, :, 1] >= 42, np.uint8(255), np.uint8(0))
    yellow_lab = cv2.bitwise_and(cv2.inRange(b_tophat, 10, 255), yellow_sat)
    # Require yellow mask pixels to be narrow paint structures rather than wide orange/yellow cars
    yellow_thin_filter = np.where((b_tophat >= 7) | (luma_tophat >= 12), np.uint8(255), np.uint8(0))
    yellow_mask = cv2.bitwise_and(
        cv2.bitwise_or(cv2.bitwise_and(yellow_hsv_raw, yellow_thin_filter), yellow_lab),
        not_grass,
    )

    # 2. Narrow white/bright stripe cue (Top-Hat + symmetric thin ridge filter)
    tophat = luma_tophat
    adapt = cv2.adaptiveThreshold(
        clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, -8
    )

    f = cv2.GaussianBlur(clahe, (3, 3), 0).astype(np.float32)
    d = max(5, min(11, k_thin // 2 + 1))
    pad_f = cv2.copyMakeBorder(f, d, d, d, d, cv2.BORDER_REPLICATE)
    center = pad_f[d : d + h, d : d + w]
    r_x = np.minimum(center - pad_f[d : d + h, :w], center - pad_f[d : d + h, 2 * d :])
    r_y = np.minimum(center - pad_f[:h, d : d + w], center - pad_f[2 * d :, d : d + w])
    r_d1 = np.minimum(center - pad_f[:h, :w], center - pad_f[2 * d :, 2 * d :])
    r_d2 = np.minimum(center - pad_f[:h, 2 * d :], center - pad_f[2 * d :, :w])
    ridge_max = np.clip(np.maximum.reduce([r_x, r_y, r_d1, r_d2]), 0.0, 255.0).astype(np.uint8)

    ridge_bin = np.where(ridge_max >= 16, np.uint8(255), np.uint8(0))
    tophat_bin = np.where(tophat >= 22, np.uint8(255), np.uint8(0))
    # Suppress wide bright car hoods by requiring either narrow ridge OR thin top-hat + adaptive peak
    white_thin = cv2.bitwise_or(
        cv2.bitwise_and(tophat_bin, ridge_bin),
        cv2.bitwise_and(tophat_bin, adapt),
    )
    white_thin = cv2.bitwise_and(white_thin, not_grass)

    # Also keep strong narrow ridges even when local background contrast is muted
    faint_ridge = cv2.bitwise_and(np.where(ridge_max >= 26, np.uint8(255), np.uint8(0)), not_grass)
    paint_binary = cv2.bitwise_or(cv2.bitwise_or(yellow_mask, white_thin), faint_ridge)
    paint_binary = cv2.morphologyEx(
        paint_binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    )

    edges = cv2.Canny(clahe, 45, 135)
    edges = cv2.bitwise_and(edges, not_grass)

    # Unified continuous stripe evidence map (0..1) for scoring candidate lines
    paint_score = np.clip(
        np.maximum.reduce([
            (tophat.astype(np.float32) / 55.0) * (ridge_max.astype(np.float32) > 8),
            ridge_max.astype(np.float32) / 48.0,
            (yellow_mask.astype(np.float32) / 255.0) * 0.92,
        ]),
        0.0,
        1.0,
    )

    # Color preview highlighting paint & edge features over darkened source
    pre_vis = cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)
    pre_vis[white_thin > 0] = (230, 235, 240)
    pre_vis[yellow_mask > 0] = (45, 215, 255)
    pre_vis[grass_mask > 0] = (40, 120, 40)

    return {
        "gray": gray,
        "clahe": clahe,
        "lab": lab,
        "hsv": hsv,
        "grass_mask": grass_mask,
        "not_grass": not_grass,
        "tophat": tophat,
        "tophat_binary": paint_binary,
        "white_thin": white_thin,
        "yellow_mask": yellow_mask,
        "ridge_max": ridge_max,
        "canny_edges": edges,
        "paint_score": paint_score,
        "preprocessed": pre_vis,
    }


def _segment_paint_support(
    paint_score: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    radius_px: int = 2,
) -> float:
    """Measure average stripe evidence (0..1) along a line segment."""
    h, w = paint_score.shape[:2]
    n = max(6, int(math.hypot(x2 - x1, y2 - y1) / 3.0))
    xs = np.clip(np.round(np.linspace(x1, x2, n)).astype(int), 0, w - 1)
    ys = np.clip(np.round(np.linspace(y1, y2, n)).astype(int), 0, h - 1)
    vals: List[float] = []
    for px, py in zip(xs, ys):
        patch = paint_score[max(0, py - radius_px) : min(h, py + radius_px + 1), max(0, px - radius_px) : min(w, px + radius_px + 1)]
        vals.append(float(np.max(patch)) if patch.size else 0.0)
    return float(np.mean(vals)) if vals else 0.0


def _extract_multiscale_segments(prep: Dict[str, np.ndarray], hw: Tuple[int, int]) -> List[_LineSegment2D]:
    """
    Extract oriented paint & paint-guided edge line segments across 1.0x and 0.75x scales,
    filtering isolated wide-car reflections while keeping genuine divider lines.
    """
    h, w = hw
    paint_bin = prep["tophat_binary"]
    edges = prep["canny_edges"]
    paint_score = prep["paint_score"]

    # Paint-guided edge map catches crisp double-edges of yellow/white stripes
    paint_dil = cv2.dilate(paint_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    guided_edges = cv2.bitwise_and(edges, paint_dil)
    combined_bin = cv2.bitwise_or(paint_bin, guided_edges)

    raw_segments: List[_LineSegment2D] = []
    for scale in (1.0, 0.75):
        if scale < 0.99:
            sw, sh = max(120, int(round(w * scale))), max(120, int(round(h * scale)))
            src_paint = cv2.resize(paint_bin, (sw, sh), interpolation=cv2.INTER_AREA)
            src_paint = np.where(src_paint > 64, np.uint8(255), np.uint8(0))
            src_comb = cv2.resize(combined_bin, (sw, sh), interpolation=cv2.INTER_AREA)
            src_comb = np.where(src_comb > 64, np.uint8(255), np.uint8(0))
        else:
            sw, sh = w, h
            src_paint = paint_bin
            src_comb = combined_bin

        min_len = max(18, int(round(min(sw, sh) * 0.042)))
        max_gap = max(8, int(round(min(sw, sh) * 0.032)))
        thresh = max(18, int(round(min_len * 0.72)))

        for src_img in (src_paint, src_comb):
            lines = cv2.HoughLinesP(src_img, rho=1, theta=np.pi / 180.0, threshold=thresh, minLineLength=min_len, maxLineGap=max_gap)
            if lines is None:
                continue
            inv_s = 1.0 / scale
            for lx1, ly1, lx2, ly2 in lines[:, 0]:
                x1, y1 = float(lx1) * inv_s, float(ly1) * inv_s
                x2, y2 = float(lx2) * inv_s, float(ly2) * inv_s
                dx, dy = x2 - x1, y2 - y1
                length = math.hypot(dx, dy)
                if length < max(20.0, min(h, w) * 0.04):
                    continue
                theta = (math.degrees(math.atan2(dy, dx))) % 180.0
                sup = _segment_paint_support(paint_score, x1, y1, x2, y2, radius_px=2)
                if sup < 0.14:
                    continue
                raw_segments.append(_LineSegment2D(x1, y1, x2, y2, theta, length, sup, scale))

    return raw_segments


def _cluster_angle_coords(coords: List[Tuple[float, float]], tol: float) -> int:
    if not coords:
        return 0
    vals = sorted(c[0] for c in coords)
    groups = 1
    prev = vals[0]
    for v in vals[1:]:
        if v - prev > tol:
            groups += 1
        prev = v
    return groups


def _find_dominant_divider_angle(
    segments: List[_LineSegment2D],
    hw: Tuple[int, int],
) -> Optional[float]:
    """
    Identify the principal orientation angle (0..180 deg) of parallel parking dividers,
    scoring periodic comb consistency so dense bay dividers beat outer curbs or long aisles.
    """
    if not segments:
        return None

    h, w = hw
    hist = np.zeros(180, dtype=np.float64)
    for seg in segments:
        if seg.length > max(w, h) * 0.72:
            continue
        b = int(round(seg.theta_deg)) % 180
        hist[b] += seg.length * (0.4 + 0.6 * seg.paint_support)

    if float(np.max(hist)) <= 0.0:
        for seg in segments:
            b = int(round(seg.theta_deg)) % 180
            hist[b] += seg.length * seg.paint_support
    if float(np.max(hist)) <= 0.0:
        return None

    ext = np.concatenate([hist[-4:], hist, hist[:4]])
    smooth = np.convolve(ext, np.ones(9) / 9.0, mode="valid")
    top_angle = float(int(np.argmax(smooth)))
    ortho_angle = (top_angle + 90.0) % 180.0

    center = (0.5 * w, 0.5 * h)
    span = float(max(w, h))

    def _angle_comb_score(cand_theta: float) -> float:
        rot_ang = 90.0 - cand_theta
        pts_u_v: List[Tuple[float, float, float]] = []
        for seg in segments:
            diff = abs(((seg.theta_deg - cand_theta + 90.0) % 180.0) - 90.0)
            if diff <= 12.0 and seg.length <= span * 0.65:
                rot_p = _rotate_pts(np.array([[seg.x1, seg.y1], [seg.x2, seg.y2]]), center, rot_ang)
                uc = 0.5 * float(rot_p[0, 0] + rot_p[1, 0])
                vc = 0.5 * float(rot_p[0, 1] + rot_p[1, 1])
                pts_u_v.append((uc, vc, seg.paint_support))
        if len(pts_u_v) < 2:
            return 0.0

        # Slice along V strips so parallel stalls in separate rows don't merge along U
        v_slice_h = max(60.0, span * 0.16)
        slices: Dict[int, List[Tuple[float, float]]] = {}
        for uc, vc, sup in pts_u_v:
            sid = int(round(vc / v_slice_h))
            slices.setdefault(sid, []).append((uc, sup))

        periodic_gaps: List[float] = []
        total_clusters = 0
        cluster_tol = max(12.0, min(w, h) * 0.018)
        min_gap = max(24.0, min(w, h) * 0.030)
        max_gap = max(130.0, span * 0.18)

        for items in slices.values():
            items.sort(key=lambda x: x[0])
            cs: List[float] = [items[0][0]]
            for u_v, _ in items[1:]:
                if u_v - cs[-1] <= cluster_tol:
                    cs[-1] = 0.5 * (cs[-1] + u_v)
                else:
                    cs.append(u_v)
            total_clusters += len(cs)
            for a, b in zip(cs[:-1], cs[1:]):
                g = b - a
                if min_gap <= g <= max_gap:
                    periodic_gaps.append(g)

        if not periodic_gaps:
            return float(total_clusters)
        med_g = float(np.median(periodic_gaps))
        tight_periodic = sum(1 for g in periodic_gaps if abs(g - med_g) <= 0.25 * med_g)
        return float(tight_periodic) * 100.0 + float(len(periodic_gaps)) * 20.0 + float(total_clusters)

    s_top = _angle_comb_score(top_angle)
    s_orth = _angle_comb_score(ortho_angle)
    chosen = top_angle if s_top >= s_orth else ortho_angle

    aligned = [
        seg for seg in segments
        if abs(((seg.theta_deg - chosen + 90.0) % 180.0) - 90.0) <= 10.0 and seg.length <= span * 0.72
    ]
    if aligned:
        vx = sum(seg.length * seg.paint_support * math.cos(2.0 * math.radians(seg.theta_deg)) for seg in aligned)
        vy = sum(seg.length * seg.paint_support * math.sin(2.0 * math.radians(seg.theta_deg)) for seg in aligned)
        if abs(vx) > 1e-6 or abs(vy) > 1e-6:
            chosen = (0.5 * math.degrees(math.atan2(vy, vx))) % 180.0
    return chosen


def _segment_row_bands(
    dividers_rot: List[Tuple[float, float, float, float, _LineSegment2D]],
    cross_rot: List[Tuple[float, float, float, float, _LineSegment2D]],
    grass_rot: np.ndarray,
    hw: Tuple[int, int],
) -> List[Tuple[float, float]]:
    """
    Identify distinct parking row bands [v0, v1] in canonical row frame, snapping
    endpoints cleanly to divider extents and nearby row border / stop bars.
    """
    h, w = hw
    rot_h, rot_w = grass_rot.shape[:2]
    v_hist = np.zeros(rot_h, dtype=np.float64)
    for u0, u1, v0, v1, seg in dividers_rot:
        iv0 = max(0, int(round(min(v0, v1))))
        iv1 = min(rot_h, int(round(max(v0, v1))))
        if iv1 > iv0:
            v_hist[iv0:iv1] += max(0.3, seg.paint_support)

    # Zero out grass-heavy bands (medians/islands separating facing rows)
    grass_row_frac = np.mean(grass_rot > 0, axis=1)
    v_hist[grass_row_frac >= 0.28] = 0.0

    # Mild smooth along V to connect small car-bumper breaks
    v_hist = np.convolve(v_hist, np.ones(7) / 7.0, mode="same")
    max_val = float(np.max(v_hist))
    if max_val < 1.2:
        return []

    thresh = max(1.0, max_val * 0.24)
    active = v_hist >= thresh
    min_band_h = max(38, int(round(min(h, w) * 0.07)))
    raw_bands: List[Tuple[int, int]] = []
    in_b = False
    b0 = 0
    for yy in range(rot_h):
        if active[yy] and not in_b:
            in_b = True
            b0 = yy
        elif not active[yy] and in_b:
            in_b = False
            if yy - b0 >= min_band_h:
                raw_bands.append((b0, yy))
    if in_b and rot_h - b0 >= min_band_h:
        raw_bands.append((b0, rot_h))

    # Expand & snap each band's [v0, v1] accurately to the median observed divider endpoints + cross bars
    refined_bands: List[Tuple[float, float]] = []
    cross_vs = [0.5 * (c[2] + c[3]) for c in cross_rot if abs(c[1] - c[0]) >= max(45.0, rot_w * 0.12)]

    for yb0, yb1 in raw_bands:
        band_h = float(yb1 - yb0)
        yc = 0.5 * (yb0 + yb1)
        members = []
        for u0, u1, v0, v1, seg in dividers_rot:
            sv0, sv1 = min(v0, v1), max(v0, v1)
            ov = min(sv1, float(yb1) + 28.0) - max(sv0, float(yb0) - 28.0)
            if ov >= max(16.0, 0.35 * band_h):
                members.append((sv0, sv1, seg.paint_support))
        if len(members) < 2:
            continue

        v_starts = sorted(m[0] for m in members)
        v_ends = sorted(m[1] for m in members)
        rv0 = float(np.percentile(v_starts, 22))
        rv1 = float(np.percentile(v_ends, 78))

        # Snap gently if a strong perpendicular stop/curb bar sits right near the boundary
        top_cross = [c for c in cross_vs if abs(c - rv0) <= 12.0]
        bot_cross = [c for c in cross_vs if abs(c - rv1) <= 12.0]
        if top_cross:
            rv0 = 0.4 * rv0 + 0.6 * float(np.median(top_cross))
        if bot_cross:
            rv1 = 0.4 * rv1 + 0.6 * float(np.median(bot_cross))

        rv0 = max(2.0, rv0)
        rv1 = min(float(rot_h - 2), rv1)
        if rv1 - rv0 >= min_band_h:
            refined_bands.append((round(rv0, 1), round(rv1, 1)))

    # Merge accidentally split overlapping bands
    refined_bands.sort(key=lambda b: b[0])
    merged: List[Tuple[float, float]] = []
    for b in refined_bands:
        if merged and b[0] <= merged[-1][1] - 10.0:
            merged[-1] = (min(merged[-1][0], b[0]), max(merged[-1][1], b[1]))
        else:
            merged.append(b)
    return merged


def _cluster_dividers_in_row(
    dividers_rot: List[Tuple[float, float, float, float, _LineSegment2D]],
    rv0: float,
    rv1: float,
    merge_tol: float,
) -> List[_DividerCluster]:
    """Group multi-scale line segments overlapping row [rv0, rv1] along U."""
    row_h = max(1.0, rv1 - rv0)
    raw: List[Tuple[float, float, float, float]] = []
    for u0, u1, v0, v1, seg in dividers_rot:
        sv0, sv1 = min(v0, v1), max(v0, v1)
        ov = min(sv1, rv1 + 12.0) - max(sv0, rv0 - 12.0)
        if ov < max(12.0, 0.28 * row_h):
            continue
        uc = 0.5 * (u0 + u1)
        cov = min(1.0, ov / row_h)
        w_sup = seg.paint_support * (0.45 + 0.55 * cov)
        raw.append((uc, sv0, sv1, w_sup))

    if not raw:
        return []
    raw.sort(key=lambda x: x[0])

    groups: List[List[Tuple[float, float, float, float]]] = [[raw[0]]]
    for item in raw[1:]:
        cur_mean = sum(x[0] * x[3] for x in groups[-1]) / max(1e-6, sum(x[3] for x in groups[-1]))
        if abs(item[0] - cur_mean) <= merge_tol:
            groups[-1].append(item)
        else:
            groups.append([item])

    clusters: List[_DividerCluster] = []
    for g in groups:
        tot_w = sum(x[3] for x in g)
        u_mean = sum(x[0] * x[3] for x in g) / max(1e-6, tot_w)
        vmin = min(x[1] for x in g)
        vmax = max(x[2] for x in g)
        cov = min(1.0, max(0.0, (min(vmax, rv1) - max(vmin, rv0)) / row_h))
        best_sup = max(x[3] for x in g)
        sup = min(1.0, 0.55 * best_sup + 0.45 * cov)
        clusters.append(_DividerCluster(u=float(u_mean), v_min=float(vmin), v_max=float(vmax), support=float(sup), member_count=len(g)))
    return clusters


def _estimate_nominal_bay_width(
    row_clusters: List[List[_DividerCluster]],
    rot_w: int,
) -> float:
    """Estimate consistent global bay pitch W_bay via weighted KDE mode of cluster gaps."""
    min_du = max(22.0, rot_w * 0.025)
    max_du = max(135.0, rot_w * 0.22)
    samples: List[Tuple[float, float]] = []
    for cls in row_clusters:
        for a, b in zip(cls[:-1], cls[1:]):
            du = b.u - a.u
            if min_du <= du <= max_du:
                w_pair = min(a.support, b.support)
                if w_pair >= 0.22:
                    samples.append((du, w_pair))

    if not samples:
        # Pairwise difference up to 2 neighbors if rows are short/sparse
        for cls in row_clusters:
            for i in range(len(cls)):
                for j in range(i + 1, min(i + 3, len(cls))):
                    du = cls[j].u - cls[i].u
                    if min_du <= du <= max_du:
                        samples.append((du, min(cls[i].support, cls[j].support)))

    if not samples:
        return round(rot_w * 0.055, 1)

    widths = np.array([s[0] for s in samples], dtype=np.float64)
    weights = np.array([s[1] for s in samples], dtype=np.float64)

    # Smooth 1D density mode to pick true pitch (immune to half-width car-edge sub-splits)
    grid = np.linspace(float(min_du), float(max_du), num=200)
    sigma = max(4.0, float(np.median(widths)) * 0.08)
    scores = np.sum(weights[None, :] * np.exp(-0.5 * ((grid[:, None] - widths[None, :]) / sigma) ** 2), axis=1)
    best_w = float(grid[int(np.argmax(scores))])
    # Refine locally with weighted mean within +/- 18% of peak
    inliers = np.abs(widths - best_w) <= best_w * 0.18
    if np.any(inliers):
        best_w = float(np.sum(widths[inliers] * weights[inliers]) / np.sum(weights[inliers]))
    return best_w


def _regularize_row_dividers(
    clusters: List[_DividerCluster],
    w_bay: float,
    rv0: float,
    rv1: float,
    grass_rot: np.ndarray,
) -> List[Tuple[float, float, bool]]:
    """
    Align observed divider clusters onto a regular row lattice with pitch ~W_bay:
      1. Deduplicate tight spurious car-side edges (< 0.56 * W_bay apart) by keeping best
         lattice match / highest paint support.
      2. Recover single occluded interior dividers (~2.0 * W_bay gap between valid
         neighbors) marked explicitly as inferred (never across grass islands).
    Returns sorted list of (u_coord, support_score, is_inferred_divider).
    """
    if len(clusters) < 2:
        return [(c.u, c.support, False) for c in clusters]

    rot_h, rot_w = grass_rot.shape[:2]
    # 1. Remove tight sub-cell car-glint duplicates greedily using global pitch anchor
    best_anchor = clusters[0].u
    best_pitch = w_bay
    best_score = -1.0
    for c_anchor in clusters:
        if c_anchor.support < 0.35:
            continue
        for dp_factor in (0.94, 0.97, 1.0, 1.03, 1.06):
            pitch = w_bay * dp_factor
            sc = 0.0
            used_cells = set()
            for c in clusters:
                k = int(round((c.u - c_anchor.u) / pitch))
                err = abs(c.u - (c_anchor.u + k * pitch))
                if err <= 0.24 * pitch and k not in used_cells:
                    used_cells.add(k)
                    sc += c.support * (1.0 - err / (0.30 * pitch))
            if sc > best_score:
                best_score = sc
                best_anchor = c_anchor.u
                best_pitch = pitch

    # Keep only strong dividers OR best representative per lattice cell
    cell_best: Dict[int, _DividerCluster] = {}
    kept_unmatched: List[_DividerCluster] = []
    for c in clusters:
        k = int(round((c.u - best_anchor) / best_pitch))
        err = abs(c.u - (best_anchor + k * best_pitch))
        if err <= 0.32 * best_pitch:
            if k not in cell_best or c.support > cell_best[k].support:
                cell_best[k] = c
        elif c.support >= 0.62:
            kept_unmatched.append(c)

    filtered: List[_DividerCluster] = sorted(list(cell_best.values()) + kept_unmatched, key=lambda x: x.u)
    # Final spacing check: never keep two dividers < 0.56 * W_bay apart
    clean: List[_DividerCluster] = []
    for c in filtered:
        if clean and (c.u - clean[-1].u) < 0.56 * best_pitch:
            if c.support > clean[-1].support:
                clean[-1] = c
        else:
            clean.append(c)

    if len(clean) < 2:
        return [(c.u, c.support, False) for c in clean]

    # 2. Recover occluded single missing interior divider (gap ~ 1.65..2.35 * pitch)
    result: List[Tuple[float, float, bool]] = [(clean[0].u, clean[0].support, False)]
    y0_i, y1_i = max(0, int(round(rv0))), min(rot_h, int(round(rv1)))
    for nxt in clean[1:]:
        prev_u = result[-1][0]
        gap = nxt.u - prev_u
        if 1.65 * best_pitch <= gap <= 2.38 * best_pitch and len(clean) >= 3:
            mid_u = 0.5 * (prev_u + nxt.u)
            mx0 = max(0, int(round(mid_u - 0.28 * best_pitch)))
            mx1 = min(rot_w, int(round(mid_u + 0.28 * best_pitch)))
            g_patch = grass_rot[y0_i:y1_i, mx0:mx1]
            grass_frac = float(cv2.countNonZero(g_patch)) / max(1.0, float(g_patch.size))
            if grass_frac < 0.22:
                result.append((mid_u, 0.0, True))
        result.append((nxt.u, nxt.support, False))

    return result


def _measure_end_paint_support(
    prep: Dict[str, np.ndarray],
    m_inv: np.ndarray,
    u0: float,
    u1: float,
    rv0: float,
    rv1: float,
) -> float:
    """Measure stop-bar / end-line support along top [rv0] or bottom [rv1] edge of bay."""
    samples: List[float] = []
    score_map = prep["paint_score"]
    h, w = score_map.shape[:2]
    for vv in (rv0, rv1):
        pts_rot = np.array([[u0 + t * (u1 - u0), vv] for t in (0.2, 0.35, 0.5, 0.65, 0.8)])
        pts_aoi = _apply_affine_pts(pts_rot, m_inv)
        hits = []
        for px, py in pts_aoi:
            ix, iy = int(round(px)), int(round(py))
            if 0 <= ix < w and 0 <= iy < h:
                patch = score_map[max(0, iy - 4) : min(h, iy + 5), max(0, ix - 2) : min(w, ix + 3)]
                hits.append(float(np.max(patch)) if patch.size else 0.0)
        if hits:
            samples.append(float(np.mean(hits)))
    return max(samples) if samples else 0.0


def _extract_contour_bay_candidates(
    prep: Dict[str, np.ndarray],
    w_bay: float,
    d_bay: float,
    hw: Tuple[int, int],
) -> List[Tuple[List[List[float]], Tuple[float, float], float, float, float, float]]:
    """
    Detect standalone quadrilateral parking pockets via adaptive threshold + morphological
    paint pocket closure for non-grid/irregular corners.
    Returns list of (poly, centroid, orient_deg, bw, bh, conf).
    """
    if w_bay <= 12.0 or d_bay <= 20.0:
        return []
    h, w = hw
    paint_bin = prep["tophat_binary"]
    edges = prep["canny_edges"]
    closed = cv2.morphologyEx(
        cv2.bitwise_or(paint_bin, cv2.bitwise_and(edges, prep["not_grass"])),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
    )
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    target_area = w_bay * d_bay
    grass = prep["grass_mask"]
    found: List[Tuple[List[List[float]], Tuple[float, float], float, float, float, float]] = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (0.58 * target_area <= area <= 1.48 * target_area):
            continue
        rect = cv2.minAreaRect(cnt)
        (cx, cy), (rw, rh), angle = rect
        s_min, s_max = sorted((rw, rh))
        if s_min < 0.65 * w_bay or s_min > 1.38 * w_bay:
            continue
        if s_max < 0.65 * d_bay or s_max > 1.40 * d_bay:
            continue
        box = cv2.boxPoints(rect)
        # Verify low grass contamination
        bx0, by0 = max(0, int(np.min(box[:, 0]))), max(0, int(np.min(box[:, 1])))
        bx1, by1 = min(w, int(np.max(box[:, 0]))), min(h, int(np.max(box[:, 1])))
        g_patch = grass[by0:by1, bx0:bx1]
        if g_patch.size == 0 or float(cv2.countNonZero(g_patch)) / float(g_patch.size) >= 0.25:
            continue

        rect_fill = area / max(1.0, rw * rh)
        if rect_fill < 0.72:
            continue
        poly = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in box]
        orient = float(angle + 90.0 if rw < rh else angle)
        conf = round(min(0.84, 0.45 + 0.35 * rect_fill), 3)
        found.append((poly, (round(float(cx), 1), round(float(cy), 1)), orient, float(s_min), float(s_max), conf))
    return found


def _classify_static_bay_occupancy(
    aoi_bgr: np.ndarray,
    gray: np.ndarray,
    canny_edges: np.ndarray,
    lab_img: np.ndarray,
    local_asphalt_bgr: np.ndarray,
    local_asphalt_luma: float,
    local_asphalt_lab: np.ndarray,
    polygon: List[List[float]],
) -> str:
    """
    Classify static image occupancy inside a finalized bay polygon ('AVAILABLE',
    'OCCUPIED', or 'UNKNOWN') against local row asphalt — handles dark cars, white/silver
    cars, colored vehicles, and avoids false triggers on subtle pavement oil spots.
    """
    h, w = gray.shape[:2]
    pts = np.asarray(polygon, dtype=np.float32)
    inner_pts = np.round(cx_cy_shrink(pts, 0.66)).astype(np.int32)
    x, y, bw, bh = cv2.boundingRect(inner_pts)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + bw), min(h, y + bh)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return "UNKNOWN"

    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(mask, [inner_pts - np.array([[x0, y0]], dtype=np.int32)], 255)
    area = int(cv2.countNonZero(mask))
    if area < 40:
        return "UNKNOWN"

    patch_bgr = aoi_bgr[y0:y1, x0:x1]
    patch_gray = gray[y0:y1, x0:x1]
    patch_edge = canny_edges[y0:y1, x0:x1]
    patch_lab = lab_img[y0:y1, x0:x1]

    mean_bgr = np.array(cv2.mean(patch_bgr, mask=mask)[:3], dtype=np.float32)
    mean_lab = np.array(cv2.mean(patch_lab, mask=mask)[:3], dtype=np.float32)
    mean_luma = float(cv2.mean(patch_gray, mask=mask)[0])
    _, std_g = cv2.meanStdDev(patch_gray, mask=mask)
    interior_std = float(std_g[0, 0])
    edge_density = float(cv2.countNonZero(cv2.bitwise_and(patch_edge, mask))) / float(area)

    color_shift = float(np.linalg.norm(mean_bgr - local_asphalt_bgr))
    chroma_shift = float(math.hypot(float(mean_lab[1] - local_asphalt_lab[1]), float(mean_lab[2] - local_asphalt_lab[2])))
    luma_shift = abs(mean_luma - local_asphalt_luma)

    if (
        color_shift >= 74.0
        or luma_shift >= 44.0
        or chroma_shift >= 17.0
        or interior_std >= 27.0
        or (interior_std >= 17.5 and edge_density >= 0.042)
    ):
        return "OCCUPIED"
    return "AVAILABLE"


def _synthesize_adaptive_road_network(
    row_bands: List[Tuple[float, float]],
    spaces: List[ParkingSpaceRecord],
    grass_rot: np.ndarray,
    m_fwd: np.ndarray,
    m_inv: np.ndarray,
    is_identity: bool,
    hw: Tuple[int, int],
) -> Tuple[List[RoadNodeRecord], List[RoadSegmentRecord], List[str]]:
    """
    Build clean traversable driving aisles around detected parking rows (interior gaps or
    perimeter lanes) in canonical row coordinates, then transform all nodes cleanly into AOI coords.
    """
    h, w = hw
    rot_h, rot_w = grass_rot.shape[:2]

    def _to_aoi(pt_rot: Tuple[float, float], clamp_bounds: bool = True) -> Tuple[float, float]:
        if is_identity:
            return (round(float(pt_rot[0]), 1), round(float(pt_rot[1]), 1))
        arr = _apply_affine_pts(np.array([pt_rot]), m_inv)[0]
        if not clamp_bounds:
            return (round(float(arr[0]), 1), round(float(arr[1]), 1))
        return (
            round(max(4.0, min(float(w - 4), float(arr[0]))), 1),
            round(max(4.0, min(float(h - 4), float(arr[1]))), 1),
        )

    def _to_rot(pt_aoi: Tuple[float, float]) -> Tuple[float, float]:
        if is_identity:
            return pt_aoi
        arr = _apply_affine_pts(np.array([pt_aoi]), m_fwd)[0]
        return (float(arr[0]), float(arr[1]))

    # Discover clean open-asphalt horizontal driving corridors in rotated frame
    candidate_aisles: List[float] = []
    ordered_rows = sorted(row_bands, key=lambda b: b[0])
    if ordered_rows:
        # 1) Upper exterior lane if spacious asphalt exists above row 0
        if ordered_rows[0][0] >= 44.0:
            candidate_aisles.append(round(0.5 * ordered_rows[0][0], 1))
        # 2) Interior lanes between rows where grass/tree contamination is low
        for (y0_a, y1_a), (y0_b, y1_b) in zip(ordered_rows[:-1], ordered_rows[1:]):
            gap = y0_b - y1_a
            if gap >= max(36.0, rot_h * 0.06):
                g_band = grass_rot[max(0, int(y1_a)) : min(rot_h, int(y0_b)), :]
                g_frac = float(cv2.countNonZero(g_band)) / max(1.0, float(g_band.size))
                # Also check tree blobs near edges along gap
                if g_frac < 0.16 and (gap >= max(64.0, rot_h * 0.09) or not candidate_aisles):
                    candidate_aisles.append(round(0.5 * (y1_a + y0_b), 1))
        # 3) Lower exterior lane if spacious asphalt exists below final row
        if (rot_h - ordered_rows[-1][1]) >= 44.0:
            candidate_aisles.append(round(0.5 * (ordered_rows[-1][1] + rot_h), 1))

    if not candidate_aisles:
        candidate_aisles = [round(rot_h * 0.23, 1), round(rot_h * 0.77, 1)]

    upper_v = candidate_aisles[0]
    lower_v = candidate_aisles[-1]
    if len(candidate_aisles) == 1:
        upper_v = candidate_aisles[0]
        lower_v = min(float(rot_h - 14), upper_v + 12.0)

    # Determine bay X extent so West/East connecting corridors stay strictly clear of parked stalls.
    # If the cropped AOI lacks an outer asphalt shoulder (<38px), offset into an exterior apron
    # lane so vehicles never cut across outer corner bays or real parked cars.
    min_poly_u = min([_to_rot(tuple(pt))[0] for sp in spaces for pt in sp.polygon], default=40.0)
    max_poly_u = max([_to_rot(tuple(pt))[0] for sp in spaces for pt in sp.polygon], default=float(rot_w - 40))

    west_u = max(16.0, round(0.5 * min_poly_u, 1)) if min_poly_u >= 38.0 else round(min_poly_u - 30.0, 1)
    east_u = (
        min(float(rot_w - 16), round(0.5 * (max_poly_u + rot_w), 1))
        if (rot_w - max_poly_u) >= 38.0
        else round(max_poly_u + 30.0, 1)
    )
    if east_u - west_u < 120.0:
        west_u = round(min_poly_u - 30.0, 1)
        east_u = round(max_poly_u + 30.0, 1)

    p_wn = _to_aoi((west_u, upper_v), clamp_bounds=False)
    p_ws = _to_aoi((west_u, lower_v), clamp_bounds=False)
    p_en = _to_aoi((east_u, upper_v), clamp_bounds=False)
    p_es = _to_aoi((east_u, lower_v), clamp_bounds=False)
    p_ent = _to_aoi((west_u - 32.0, lower_v), clamp_bounds=False)
    p_ext = _to_aoi((east_u + 32.0, lower_v), clamp_bounds=False)

    road_nodes: List[RoadNodeRecord] = [
        RoadNodeRecord("ENTRANCE", p_ent, "entry"),
        RoadNodeRecord("EXIT", p_ext, "exit"),
        RoadNodeRecord("W_N", p_wn, "intersection"),
        RoadNodeRecord("W_S", p_ws, "intersection"),
        RoadNodeRecord("E_N", p_en, "intersection"),
        RoadNodeRecord("E_S", p_es, "intersection"),
    ]
    road_segments: List[RoadSegmentRecord] = [
        RoadSegmentRecord(None, "ENTRANCE", "W_S", [list(p_ent), list(p_ws)], math.hypot(p_ws[0] - p_ent[0], p_ws[1] - p_ent[1]), direction="oneway"),
        RoadSegmentRecord(None, "E_S", "EXIT", [list(p_es), list(p_ext)], math.hypot(p_ext[0] - p_es[0], p_ext[1] - p_es[1]), direction="oneway"),
        RoadSegmentRecord("West-Link", "W_S", "W_N", [list(p_ws), list(p_wn)], math.hypot(p_wn[0] - p_ws[0], p_wn[1] - p_ws[1])),
        RoadSegmentRecord("East-Link", "E_N", "E_S", [list(p_en), list(p_es)], math.hypot(p_es[0] - p_en[0], p_es[1] - p_en[1])),
    ]

    upper_access: List[Tuple[float, RoadNodeRecord]] = []
    lower_access: List[Tuple[float, RoadNodeRecord]] = []

    for sp in spaces:
        su, sv = _to_rot(sp.centroid)
        use_upper = abs(sv - upper_v) <= abs(sv - lower_v)
        acc_list = upper_access if use_upper else lower_access
        av = upper_v if use_upper else lower_v
        clamped_u = max(west_u + 8.0, min(east_u - 8.0, su))

        matched: Optional[str] = None
        for exist_u, nrec in acc_list:
            if abs(exist_u - clamped_u) <= 22.0:
                matched = nrec.node_id
                break
        if matched is None:
            matched = f"{'U' if use_upper else 'L'}_{len(acc_list) + 1:02d}"
            acc_list.append(
                (clamped_u, RoadNodeRecord(matched, _to_aoi((clamped_u, av)), "slot_access"))
            )
        sp.access_node_id = matched

    def _chain(acc_list: List[Tuple[float, RoadNodeRecord]], left_nid: str, left_pt: Tuple[float, float], right_nid: str, right_pt: Tuple[float, float], w_name: str, e_name: str) -> None:
        ordered = [item[1] for item in sorted(acc_list, key=lambda x: x[0])]
        road_nodes.extend(ordered)
        chain = [RoadNodeRecord(left_nid, left_pt, "intersection")] + ordered + [RoadNodeRecord(right_nid, right_pt, "intersection")]
        mid_u = 0.5 * (west_u + east_u)
        for a, b in zip(chain[:-1], chain[1:]):
            mu = 0.5 * (_to_rot(a.pos)[0] + _to_rot(b.pos)[0])
            sname = w_name if mu <= mid_u else e_name
            road_segments.append(
                RoadSegmentRecord(sname, a.node_id, b.node_id, [list(a.pos), list(b.pos)], math.hypot(b.pos[0] - a.pos[0], b.pos[1] - a.pos[1]))
            )

    _chain(upper_access, "W_N", p_wn, "E_N", p_en, "Upper-West", "Upper-East")
    _chain(lower_access, "W_S", p_ws, "E_S", p_es, "Lower-West", "Lower-East")
    return road_nodes, road_segments, ["W_N", "W_S", "E_N", "E_S"]


def detect_parking_infrastructure(
    aoi_bgr: np.ndarray,
    save_json: bool = True,
) -> InfrastructureDetectionResult:
    """
    Detect permanent parking-space polygons, confidence scores, directly observed vs.
    geometrically inferred provenance, independent static occupancy, driving aisles,
    and NetworkX road-network candidates INSIDE the extracted AOI image.
    """
    h, w = aoi_bgr.shape[:2]
    center = (0.5 * w, 0.5 * h)
    prep = _preprocess_aoi(aoi_bgr)
    segments = _extract_multiscale_segments(prep, (h, w))
    theta_stall = _find_dominant_divider_angle(segments, (h, w))

    # Debug visualization frames
    ms_line_vis = aoi_bgr.copy()
    for seg in segments:
        col = (0, 235, 140) if seg.scale >= 0.99 else (255, 190, 50)
        cv2.line(ms_line_vis, (int(seg.x1), int(seg.y1)), (int(seg.x2), int(seg.y2)), col, 2, cv2.LINE_AA)

    if theta_stall is None or len(segments) < 2:
        return InfrastructureDetectionResult(
            aoi_dimensions=(w, h),
            spaces=[],
            nodes=[],
            segments=[],
            entry_node="ENTRANCE",
            exit_node="EXIT",
            controlled_nodes=[],
            hough_line_count=len(segments),
            stage_frames={
                "gray": prep["gray"],
                "preprocessed": prep["preprocessed"],
                "tophat_binary": prep["tophat_binary"],
                "canny_edges": prep["canny_edges"],
                "grass_mask": prep["grass_mask"],
                "hough_lines": ms_line_vis,
                "candidate_polygons": aoi_bgr.copy(),
                "detected_overlay": aoi_bgr.copy(),
                "confidence_overlay": aoi_bgr.copy(),
                "inferred_vs_detected": aoi_bgr.copy(),
            },
            quality_warning="Insufficient visible parking markings detected inside AOI.",
        )

    # Transform line segments & vegetation mask into canonical row frame (supporting any orientation/shear)
    m_fwd, m_inv, (rot_w, rot_h), is_identity = _compute_row_frame_affine(segments, theta_stall, (h, w))

    dividers_rot: List[Tuple[float, float, float, float, _LineSegment2D]] = []
    cross_rot: List[Tuple[float, float, float, float, _LineSegment2D]] = []
    for seg in segments:
        diff_d = abs(((seg.theta_deg - theta_stall + 90.0) % 180.0) - 90.0)
        pts = _apply_affine_pts(np.array([[seg.x1, seg.y1], [seg.x2, seg.y2]]), m_fwd)
        u0, v0 = float(pts[0, 0]), float(pts[0, 1])
        u1, v1 = float(pts[1, 0]), float(pts[1, 1])
        if diff_d <= 14.0:
            dividers_rot.append((u0, u1, v0, v1, seg))
        elif abs(v1 - v0) <= 0.25 * max(1.0, abs(u1 - u0)):
            cross_rot.append((u0, u1, v0, v1, seg))

    if is_identity:
        grass_rot = prep["grass_mask"]
    else:
        grass_rot = cv2.warpAffine(prep["grass_mask"], m_fwd, (rot_w, rot_h), flags=cv2.INTER_NEAREST)

    row_bands = _segment_row_bands(dividers_rot, cross_rot, grass_rot, (h, w))
    merge_tol = max(11.0, min(26.0, rot_w * 0.015))
    raw_row_clusters = [_cluster_dividers_in_row(dividers_rot, rv0, rv1, merge_tol) for rv0, rv1 in row_bands]
    w_bay = _estimate_nominal_bay_width(raw_row_clusters, rot_w)
    d_bay = float(np.median([rv1 - rv0 for rv0, rv1 in row_bands])) if row_bands else 2.0 * w_bay

    min_bay_w = 0.62 * w_bay
    max_bay_w = 1.44 * w_bay

    # Collect raw bay candidates (lattice + contour fallback) before NMS & confidence validation
    raw_candidates: List[Tuple[List[List[float]], Tuple[float, float], float, float, float, int, int, float, str, bool]] = []
    grass = prep["grass_mask"]

    for r_idx, ((rv0, rv1), clusters) in enumerate(zip(row_bands, raw_row_clusters)):
        reg = _regularize_row_dividers(clusters, w_bay, rv0, rv1, grass_rot)
        if len(reg) < 2:
            continue
        col_i = 0
        for (u_l, sup_l, inf_l), (u_r, sup_r, inf_r) in zip(reg[:-1], reg[1:]):
            sw = u_r - u_l
            if not (min_bay_w <= sw <= max_bay_w):
                continue

            corners_rot = np.array([[u_l, rv0], [u_r, rv0], [u_r, rv1], [u_l, rv1]], dtype=np.float64)
            corners_aoi = _apply_affine_pts(corners_rot, m_inv)
            corners_aoi[:, 0] = np.clip(corners_aoi[:, 0], 1.0, float(w - 2))
            corners_aoi[:, 1] = np.clip(corners_aoi[:, 1], 1.0, float(h - 2))

            poly = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in corners_aoi]
            cx = float(np.mean(corners_aoi[:, 0]))
            cy = float(np.mean(corners_aoi[:, 1]))

            # Reject if mostly on vegetation island
            bx0, by0 = max(0, int(np.min(corners_aoi[:, 0]))), max(0, int(np.min(corners_aoi[:, 1])))
            bx1, by1 = min(w, int(np.max(corners_aoi[:, 0]))), min(h, int(np.max(corners_aoi[:, 1])))
            g_patch = grass[by0:by1, bx0:bx1]
            if g_patch.size == 0 or float(cv2.countNonZero(g_patch)) / float(g_patch.size) >= 0.28:
                continue

            # Evidence-based confidence calculation
            is_inf = bool(inf_l or inf_r or (min(sup_l, sup_r) < 0.20))
            end_sup = _measure_end_paint_support(prep, m_inv, u_l, u_r, rv0, rv1)
            # Outer-edge candidates touching the AOI border must not bridge an unpainted empty
            # perimeter turn lane: keep only when strongly enclosed or backed by yellow paint / car evidence
            if u_l <= 14.0 or u_r >= rot_w - 14.0:
                mid_curb = any(
                    (u_l + 0.25 * sw) <= cl.u <= (u_r - 0.25 * sw) and cl.support >= 0.42
                    for cl in clusters
                )
                ex0 = max(0, int(round(bx0 - 3))) if u_l <= 14.0 else max(0, int(round(bx1 - 9)))
                ex1 = min(w, ex0 + 14)
                y_edge = int(cv2.countNonZero(prep["yellow_mask"][by0:by1, ex0:ex1]))
                inner_e = prep["canny_edges"][by0:by1, bx0:bx1]
                inner_g = prep["gray"][by0:by1, bx0:bx1]
                edens = float(cv2.countNonZero(inner_e)) / max(1.0, float(inner_e.size))
                g_std = float(np.std(inner_g)) if inner_g.size else 0.0
                has_car_or_yellow = (y_edge >= 18) or (edens >= 0.042 and g_std >= 24.0)
                if not has_car_or_yellow and (end_sup < 0.65 or mid_curb):
                    continue
            width_fit = max(0.0, 1.0 - abs(sw - w_bay) / max(10.0, 0.36 * w_bay))
            if is_inf:
                # Geometrically inferred space: bounded confidence strictly below directly observed bays
                known_sup = max(sup_l, sup_r)
                conf = round(min(0.64, 0.34 + 0.16 * known_sup + 0.08 * width_fit + 0.06 * end_sup), 3)
                method = "inferred_row_geometry"
            else:
                div_mean = 0.5 * (sup_l + sup_r)
                div_min = min(sup_l, sup_r)
                conf = round(min(0.98, 0.38 * div_mean + 0.28 * div_min + 0.16 * width_fit + 0.16 * end_sup), 3)
                method = "stripe_pair_lattice"

            if conf < 0.30:
                continue

            sh = float(rv1 - rv0)
            raw_candidates.append(
                (poly, (round(cx, 1), round(cy, 1)), round(theta_stall, 1), round(sw, 1), round(sh, 1), r_idx, col_i, conf, method, is_inf)
            )
            col_i += 1

    # Add clean contour candidates strictly outside overlapping row grid
    for c_poly, c_cent, c_ori, c_w, c_h, c_conf in _extract_contour_bay_candidates(prep, w_bay, d_bay, (h, w)):
        raw_candidates.append((c_poly, c_cent, c_ori, c_w, c_h, len(row_bands), 0, c_conf, "contour_quad", False))

    # Candidate visualization BEFORE polygon NMS
    cand_vis = aoi_bgr.copy()
    for poly, (cx, cy), _, _, _, _, _, conf, _, is_inf in raw_candidates:
        pts = np.round(np.array(poly)).astype(np.int32)
        col = (0, 195, 255) if is_inf else (80, 230, 140)
        cv2.polylines(cand_vis, [pts], True, col, 2, cv2.LINE_AA)
        cv2.putText(cand_vis, f"{int(round(conf*100))}%", (int(cx) - 16, int(cy) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

    # Polygon NMS keeping directly observed higher-confidence bays cleanly
    raw_candidates.sort(key=lambda c: (not c[9], c[7]), reverse=True)
    kept_candidates = []
    for cand in raw_candidates:
        if any(_polygon_iou_fast(cand[0], prev[0], (h, w)) >= 0.32 for prev in kept_candidates):
            continue
        kept_candidates.append(cand)

    # Deterministic spatial ordering: row_idx -> along row U coordinate
    kept_candidates.sort(
        key=lambda c: (c[5], _apply_affine_pts(np.array([c[1]]), m_fwd)[0, 0])
    )

    spaces: List[ParkingSpaceRecord] = []
    row_col_counters: Dict[int, int] = {}
    for idx, (poly, cent, ori, sw, sh, r_idx, _, conf, method, is_inf) in enumerate(kept_candidates, start=1):
        c_num = row_col_counters.get(r_idx, 0)
        row_col_counters[r_idx] = c_num + 1
        spaces.append(
            ParkingSpaceRecord(
                space_id=f"A{idx:02d}",
                row=r_idx,
                col=c_num,
                polygon=poly,
                centroid=cent,
                orientation_deg=ori,
                width_px=sw,
                height_px=sh,
                static_occupancy="UNKNOWN",  # Computed strictly AFTER geometry in Pass 2
                access_node_id="W_S",
                detection_source="inferred_row_geometry" if is_inf else "cv_detected",
                confidence=conf,
                detection_method=method,
                is_inferred=is_inf,
            )
        )

    # Synthesize adaptive driving aisles & NetworkX road network cleanly around bays
    road_nodes, road_segments, controlled = _synthesize_adaptive_road_network(
        row_bands, spaces, grass_rot, m_fwd, m_inv, is_identity, (h, w)
    )

    # PASS 2: Independent Static Occupancy Classification against local row asphalt
    asphalt_mask = cv2.bitwise_and(prep["not_grass"], cv2.bitwise_not(prep["tophat_binary"]))
    asphalt_pixels = aoi_bgr[asphalt_mask > 0]
    asphalt_lab_pixels = prep["lab"][asphalt_mask > 0]
    global_bgr = np.median(asphalt_pixels, axis=0).astype(np.float32) if len(asphalt_pixels) else np.array([140.0, 140.0, 140.0], dtype=np.float32)
    global_lab = np.median(asphalt_lab_pixels, axis=0).astype(np.float32) if len(asphalt_lab_pixels) else np.array([140.0, 128.0, 128.0], dtype=np.float32)
    global_luma = float(np.median(prep["gray"][asphalt_mask > 0])) if int(cv2.countNonZero(asphalt_mask)) else 140.0

    node_lookup = {n.node_id: n.pos for n in road_nodes}
    for sp in spaces:
        ap = node_lookup.get(sp.access_node_id, sp.centroid)
        ax0, ay0 = max(0, int(round(sp.centroid[0] - w_bay))), max(0, int(round(ap[1] - 24)))
        ax1, ay1 = min(w, int(round(sp.centroid[0] + w_bay))), min(h, int(round(ap[1] + 24)))
        win_mask = asphalt_mask[ay0:ay1, ax0:ax1]
        if int(cv2.countNonZero(win_mask)) >= 80:
            loc_bgr_px = aoi_bgr[ay0:ay1, ax0:ax1][win_mask > 0]
            loc_lab_px = prep["lab"][ay0:ay1, ax0:ax1][win_mask > 0]
            loc_gray_px = prep["gray"][ay0:ay1, ax0:ax1][win_mask > 0]
            loc_bgr = np.median(loc_bgr_px, axis=0).astype(np.float32)
            loc_lab = np.median(loc_lab_px, axis=0).astype(np.float32)
            loc_luma = float(np.median(loc_gray_px))
        else:
            loc_bgr, loc_lab, loc_luma = global_bgr, global_lab, global_luma

        sp.static_occupancy = _classify_static_bay_occupancy(
            aoi_bgr,
            prep["gray"],
            prep["canny_edges"],
            prep["lab"],
            loc_bgr,
            loc_luma,
            loc_lab,
            sp.polygon,
        )

    # Render rich CV review & overlay frames
    detected_overlay = aoi_bgr.copy()
    conf_overlay = aoi_bgr.copy()
    inferred_vis = aoi_bgr.copy()

    for sp in spaces:
        pts = np.round(np.array(sp.polygon)).astype(np.int32)
        occ_col = (60, 75, 240) if sp.static_occupancy == "OCCUPIED" else (40, 210, 110)
        cv2.polylines(detected_overlay, [pts], True, occ_col, 2, cv2.LINE_AA)
        cv2.circle(detected_overlay, (int(sp.centroid[0]), int(sp.centroid[1])), 3, occ_col, -1)
        cv2.putText(
            detected_overlay,
            sp.space_id,
            (int(sp.centroid[0]) - 14, int(sp.centroid[1]) - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        # Confidence overlay: green (>= 75%), amber (55-74%), red/orange (< 55% low conf)
        if sp.confidence >= 0.75:
            cc = (40, 215, 115)
        elif sp.confidence >= 0.55:
            cc = (0, 200, 255)
        else:
            cc = (60, 110, 245)
        cv2.polylines(conf_overlay, [pts], True, cc, 2, cv2.LINE_AA)
        cv2.putText(
            conf_overlay,
            f"{sp.space_id}:{int(round(sp.confidence * 100))}%",
            (int(sp.centroid[0]) - 24, int(sp.centroid[1]) + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.33,
            cc,
            1,
            cv2.LINE_AA,
        )

        # Direct vs Inferred distinction frame
        ic = (0, 195, 255) if sp.is_inferred else (40, 215, 115)
        cv2.polylines(inferred_vis, [pts], True, ic, 3 if sp.is_inferred else 2, cv2.LINE_AA)
        tag = f"{sp.space_id}{'*' if sp.is_inferred else ''}"
        cv2.putText(inferred_vis, tag, (int(sp.centroid[0]) - 14, int(sp.centroid[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, ic, 1, cv2.LINE_AA)

    for seg in road_segments:
        if seg.u in node_lookup and seg.v in node_lookup:
            p1, p2 = node_lookup[seg.u], node_lookup[seg.v]
            cv2.line(detected_overlay, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (255, 195, 50), 2)

    direct_n = sum(1 for s in spaces if not s.is_inferred)
    inferred_n = sum(1 for s in spaces if s.is_inferred)
    q_warn = None
    if not spaces:
        q_warn = "No valid parking bays passed confidence thresholds."
    elif len(spaces) < 4 or (direct_n == 0):
        q_warn = "Very low stripe visibility; review layout carefully."

    if save_json and spaces:
        save_parking_layout(spaces)
        save_road_network(road_nodes, road_segments, entry_node="ENTRANCE", exit_node="EXIT", controlled_nodes=controlled)
        save_facility_metadata((w, h), spaces, road_segments, entry_node="ENTRANCE", exit_node="EXIT", controlled_nodes=controlled)

    stages = {
        "gray": prep["gray"],
        "preprocessed": prep["preprocessed"],
        "tophat_binary": prep["tophat_binary"],
        "canny_edges": prep["canny_edges"],
        "grass_mask": prep["grass_mask"],
        "hough_lines": ms_line_vis,
        "candidate_polygons": cand_vis,
        "detected_overlay": detected_overlay,
        "confidence_overlay": conf_overlay,
        "inferred_vs_detected": inferred_vis,
    }
    return InfrastructureDetectionResult(
        aoi_dimensions=(w, h),
        spaces=spaces,
        nodes=road_nodes,
        segments=road_segments,
        entry_node="ENTRANCE",
        exit_node="EXIT",
        controlled_nodes=controlled,
        hough_line_count=len(segments),
        stage_frames=stages,
        dominant_orientation_deg=round(float(theta_stall), 2),
        estimated_bay_width_px=round(float(w_bay), 1),
        estimated_bay_depth_px=round(float(d_bay), 1),
        candidate_count=len(raw_candidates),
        direct_count=direct_n,
        inferred_count=inferred_n,
        quality_warning=q_warn,
    )
