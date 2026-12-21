"""
Vision-Based Parking Occupancy Detection Module.

Monitors configurable parking-slot regions of interest (ROIs), projects slot
polygons between facility coordinates and the camera view via SpatialMapper,
evaluates ArUco marker presence as the primary occupancy signal, evaluates
Canny edge density and optional foreground-mask ratio separately, and applies
temporal consistency validation before confirming slot states.
"""

from dataclasses import dataclass, field
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.marker_detector import (
    MarkerDetection,
    VehicleMarkerDetector,
    angular_diff_mod180,
    open_webcam,
)
from src.spatial_mapper import SpatialMapper
from src.vehicle_marker_manager import get_vehicle_id_for_marker


# Multi-condition parking verification lifecycle states (Part 6)
VERIF_PARKING_ALLOCATED = "PARKING_ALLOCATED"
VERIF_APPROACHING_SLOT = "APPROACHING_SLOT"
VERIF_ENTERING_SLOT = "ENTERING_SLOT"
VERIF_PARKING_MANOEUVRE = "PARKING_MANOEUVRE"
VERIF_POSITIONED_IN_SLOT = "POSITIONED_IN_SLOT"
VERIF_ALIGNMENT_CHECK = "ALIGNMENT_CHECK"
VERIF_CV_PARKED_VERIFIED = "CV_PARKED_VERIFIED"
VERIF_PARKING_REJECTED = "PARKING_REJECTED"


def _oriented_footprint_polygon(
    center_xy: Tuple[float, float],
    heading_deg: float,
    length_px: float,
    width_px: float,
) -> np.ndarray:
    """Return 4x2 float32 convex polygon of vehicle OBB footprint in facility space."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    hl = 0.5 * float(length_px)
    hw = 0.5 * float(width_px)
    rad = math.radians(float(heading_deg))
    ux, uy = math.cos(rad), -math.sin(rad)
    vx, vy = -uy, ux
    pts = [
        (cx + ux * hl + vx * hw, cy + uy * hl + vy * hw),
        (cx + ux * hl - vx * hw, cy + uy * hl - vy * hw),
        (cx - ux * hl - vx * hw, cy - uy * hl - vy * hw),
        (cx - ux * hl + vx * hw, cy - uy * hl + vy * hw),
    ]
    return np.asarray(pts, dtype=np.float32)


def _slot_polygon_array(slot: object) -> np.ndarray:
    """Extract ordered convex float32 Nx2 polygon for a ParkingSlot or SlotROI."""
    poly = getattr(slot, "polygon", None) or getattr(slot, "facility_polygon", None)
    if poly and len(poly) >= 3:
        arr = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
        return cv2.convexHull(arr).reshape(-1, 2)
    rect = getattr(slot, "rect", None) or getattr(slot, "facility_rect", (0, 0, 10, 10))
    rx, ry, rw, rh = [float(v) for v in rect]
    return np.array(
        [[rx, ry], [rx + rw, ry], [rx + rw, ry + rh], [rx, ry + rh]],
        dtype=np.float32,
    )


def _polygon_containment_ratio(
    footprint_poly: np.ndarray,
    bay_poly: np.ndarray,
) -> float:
    """Fraction of footprint polygon area enclosed inside `bay_poly` using exact convex intersection."""
    fp_hull = cv2.convexHull(footprint_poly.astype(np.float32))
    bay_hull = cv2.convexHull(bay_poly.astype(np.float32))
    fp_area = float(cv2.contourArea(fp_hull))
    if fp_area <= 1e-3:
        return 0.0
    inter_area, _ = cv2.intersectConvexConvex(fp_hull, bay_hull)
    return max(0.0, min(1.0, float(inter_area) / fp_area))


@dataclass
class ParkingVerificationResult:
    """Detailed multi-condition geometry, alignment & temporal verification report."""

    vehicle_id: int
    marker_id: int
    assigned_slot_id: str
    observed_slot_id: Optional[str]
    stage: str                      # VERIF_* stage
    legacy_state: str               # Compatible ParkingManager state ("CV_PARKED_VERIFIED", "PARKING_MISMATCH", etc.)
    verified: bool
    identity_valid: bool
    slot_match: bool
    pos_valid: bool
    angle_valid: bool
    containment_valid: bool
    adjacent_clear: bool
    stationary_valid: bool
    duration_valid: bool
    pose_reliable: bool
    center_error_px: float
    angular_error_deg: float
    footprint_containment: float
    adjacent_overlap_ratio: float
    speed_px: float
    stationary_duration_s: float
    consecutive_frames: int
    vehicle_center: Tuple[float, float]
    vehicle_heading_deg: Optional[float]
    slot_center: Tuple[float, float]
    slot_orientation_deg: float
    footprint_polygon: List[Tuple[float, float]] = field(default_factory=list)
    failure_reasons: List[str] = field(default_factory=list)


class ParkingManoeuvreVerifier:
    """
    Verifies parking alignment, containment, stability, orientation, and identity.
    No single ArUco detection, center point, or polygon overlap alone can confirm parking.
    """

    def __init__(
        self,
        vehicle_length_px: float = config.VEHICLE_LENGTH_PX,
        vehicle_width_px: float = config.VEHICLE_WIDTH_PX,
        min_containment: float = config.PARKING_VERIFY_MIN_CONTAINMENT,
        max_center_err_px: float = config.PARKING_VERIFY_MAX_CENTER_ERR_PX,
        orientation_tol_deg: float = config.PARKING_ORIENTATION_TOL_DEG,
        max_adjacent_overlap: float = config.PARKING_VERIFY_MAX_ADJACENT_OVERLAP,
        min_stationary_sec: float = config.PARKING_VERIFY_MIN_STATIONARY_SEC,
        confirm_frames: int = config.PARKING_VERIFY_CONFIRM_FRAMES,
        stationary_speed_px: float = config.TRACKER_STATIONARY_SPEED_PX,
    ) -> None:
        self.vehicle_length_px = float(vehicle_length_px)
        self.vehicle_width_px = float(vehicle_width_px)
        self.min_containment = float(min_containment)
        self.max_center_err_px = float(max_center_err_px)
        self.orientation_tol_deg = float(orientation_tol_deg)
        self.max_adjacent_overlap = float(max_adjacent_overlap)
        self.min_stationary_sec = float(min_stationary_sec)
        self.confirm_frames = max(2, int(confirm_frames))
        self.stationary_speed_px = float(stationary_speed_px)
        self._streaks: Dict[int, int] = {}
        self._stat_since: Dict[int, float] = {}

    def reset(self) -> None:
        self._streaks.clear()
        self._stat_since.clear()

    def clear_vehicle(self, vehicle_id: int) -> None:
        self._streaks.pop(int(vehicle_id), None)
        self._stat_since.pop(int(vehicle_id), None)

    def evaluate(
        self,
        vehicle_id: int,
        marker_id: int,
        assigned_slot: object,
        all_slots: Sequence[object],
        observed_slot: Optional[object],
        facility_pos: Tuple[float, float],
        heading_deg: Optional[float],
        speed_px: float,
        is_stationary: bool,
        stationary_duration_s: Optional[float] = None,
        detection_confidence: float = 1.0,
        pose_reliable: bool = True,
        track_state: str = "TRACKED",
        timestamp: Optional[float] = None,
        require_stationary_duration: bool = True,
        already_verified: bool = False,
        motion_mode: str = "FORWARD",
    ) -> ParkingVerificationResult:
        """Evaluate every independent condition required for confirmed parking."""
        slot_id = str(getattr(assigned_slot, "slot_id"))
        slot_center = tuple(float(v) for v in getattr(assigned_slot, "park_pos"))  # type: ignore[misc]
        slot_ori = float(getattr(assigned_slot, "orientation_deg", -90.0))
        bay_poly = _slot_polygon_array(assigned_slot)
        _, _, bay_w_rect, bay_h_rect = cv2.boundingRect(np.round(bay_poly).astype(np.int32))
        bay_long = max(float(bay_w_rect), float(bay_h_rect))
        bay_short = min(float(bay_w_rect), float(bay_h_rect))
        eff_len = min(self.vehicle_length_px, max(24.0, bay_long * 0.78))
        eff_wid = min(self.vehicle_width_px, max(14.0, bay_short * 0.68))

        ang_used = heading_deg if heading_deg is not None else slot_ori
        fp_poly = _oriented_footprint_polygon(facility_pos, ang_used, eff_len, eff_wid)
        fp_list = [(float(p[0]), float(p[1])) for p in fp_poly]

        center_err = math.hypot(facility_pos[0] - slot_center[0], facility_pos[1] - slot_center[1])
        ang_err = angular_diff_mod180(ang_used, slot_ori) if heading_deg is not None else 90.0
        containment = _polygon_containment_ratio(fp_poly, bay_poly)

        max_adj_ov = 0.0
        for other in all_slots:
            if str(getattr(other, "slot_id")) == slot_id:
                continue
            oc = tuple(float(v) for v in getattr(other, "park_pos"))  # type: ignore[misc]
            if math.hypot(oc[0] - facility_pos[0], oc[1] - facility_pos[1]) > eff_len * 2.2:
                continue
            ov = _polygon_containment_ratio(fp_poly, _slot_polygon_array(other))
            if ov > max_adj_ov:
                max_adj_ov = ov

        obs_id = str(getattr(observed_slot, "slot_id")) if observed_slot is not None else None
        expected_mid = get_vehicle_id_for_marker(marker_id)
        identity_ok = expected_mid is not None and expected_mid == vehicle_id
        slot_match = obs_id == slot_id

        # Derive max acceptable center error scaled cleanly to bay dimensions
        max_c_err = max(14.0, min(self.max_center_err_px, 0.32 * bay_long))
        pos_ok = slot_match and (center_err <= max_c_err)
        ang_ok = heading_deg is not None and (ang_err <= self.orientation_tol_deg)
        cont_ok = containment >= self.min_containment
        adj_ok = max_adj_ov <= self.max_adjacent_overlap
        stat_ok = bool(is_stationary and speed_px <= max(self.stationary_speed_px * 1.5, 8.0))
        reliable_ok = bool(
            pose_reliable
            and detection_confidence >= 0.35
            and track_state not in ("LOST_TEMP", "LOST")
            and heading_deg is not None
        )

        # Resolve effective stationary duration cleanly across live clocks & unit mocks
        if stationary_duration_s is not None:
            eff_stat_s = float(stationary_duration_s)
        elif timestamp is not None:
            if stat_ok and slot_match:
                if vehicle_id not in self._stat_since:
                    self._stat_since[vehicle_id] = float(timestamp)
                eff_stat_s = max(0.0, float(timestamp) - self._stat_since[vehicle_id])
            else:
                self._stat_since.pop(vehicle_id, None)
                eff_stat_s = 0.0
        else:
            eff_stat_s = 0.0

        dur_ok = (not require_stationary_duration) or (eff_stat_s >= self.min_stationary_sec)

        reasons: List[str] = []
        if not identity_ok:
            reasons.append("INVALID_IDENTITY")
        if obs_id is not None and not slot_match:
            reasons.append(f"WRONG_SLOT:{obs_id}")
        if not reliable_ok:
            reasons.append("UNCERTAIN_POSE")
        if slot_match and not cont_ok:
            reasons.append(f"PARTIAL_FOOTPRINT:{containment:.2f}")
        if slot_match and not pos_ok:
            reasons.append(f"OFFSET_CENTER:{center_err:.1f}px")
        if not adj_ok:
            reasons.append(f"ADJACENT_OVERLAP:{max_adj_ov:.2f}")
        if not ang_ok:
            reasons.append(f"BAD_ALIGNMENT:{ang_err:.1f}deg")
        if not stat_ok:
            reasons.append("MOVING")
        elif not dur_ok:
            reasons.append("SHORT_STATIONARY")

        all_spatial_ok = identity_ok and pos_ok and ang_ok and cont_ok and adj_ok and reliable_ok
        all_conds_frame = all_spatial_ok and stat_ok

        if all_conds_frame and dur_ok:
            streak = self._streaks.get(vehicle_id, 0) + 1
            self._streaks[vehicle_id] = streak
        else:
            # Preserve prior streak only when stationary duration is merely warming up with good spatial alignment
            if not all_conds_frame:
                self._streaks[vehicle_id] = 0
            streak = self._streaks.get(vehicle_id, 0)

        verified = already_verified or (all_conds_frame and dur_ok and streak >= self.confirm_frames)

        # Map detailed stage + backward-compatible ParkingManager legacy_state
        if obs_id is not None and not slot_match:
            stage = VERIF_PARKING_REJECTED
            legacy = "PARKING_MISMATCH"
        elif verified and slot_match and (
            already_verified or all_conds_frame
        ):
            if already_verified and (not stat_ok or center_err > max_c_err + config.PARKING_POST_VERIFY_MOVE_TOL_PX):
                stage = VERIF_PARKING_REJECTED
                legacy = "PARKING_REJECTED"
                reasons.append("POST_VERIFY_MOVEMENT")
                verified = False
                self._streaks[vehicle_id] = 0
            else:
                stage = VERIF_CV_PARKED_VERIFIED
                legacy = "CV_PARKED_VERIFIED"
        elif not reliable_ok and slot_match:
            stage = VERIF_PARKING_REJECTED if stat_ok else VERIF_ENTERING_SLOT
            legacy = "PARKING_REJECTED" if stat_ok else "ENTERING_SLOT"
        elif slot_match:
            if not stat_ok:
                stage = VERIF_PARKING_MANOEUVRE if motion_mode == "REVERSE" else VERIF_ENTERING_SLOT
                legacy = "ENTERING_SLOT"
            elif not (cont_ok and pos_ok and ang_ok and adj_ok):
                stage = VERIF_PARKING_REJECTED
                legacy = "PARKING_REJECTED"
            elif not dur_ok or streak < self.confirm_frames:
                stage = VERIF_ALIGNMENT_CHECK
                legacy = "PARKING_PENDING"
            else:
                stage = VERIF_POSITIONED_IN_SLOT
                legacy = "PARKING_PENDING"
        elif center_err <= bay_long * 1.4:
            stage = VERIF_PARKING_MANOEUVRE if motion_mode == "REVERSE" else VERIF_APPROACHING_SLOT
            legacy = "APPROACHING"
        else:
            stage = VERIF_APPROACHING_SLOT
            legacy = "APPROACHING"

        return ParkingVerificationResult(
            vehicle_id=vehicle_id,
            marker_id=marker_id,
            assigned_slot_id=slot_id,
            observed_slot_id=obs_id,
            stage=stage,
            legacy_state=legacy,
            verified=verified,
            identity_valid=identity_ok,
            slot_match=slot_match,
            pos_valid=pos_ok,
            angle_valid=ang_ok,
            containment_valid=cont_ok,
            adjacent_clear=adj_ok,
            stationary_valid=stat_ok,
            duration_valid=dur_ok,
            pose_reliable=reliable_ok,
            center_error_px=round(center_err, 2),
            angular_error_deg=round(ang_err, 2),
            footprint_containment=round(containment, 3),
            adjacent_overlap_ratio=round(max_adj_ov, 3),
            speed_px=round(speed_px, 2),
            stationary_duration_s=round(eff_stat_s, 3),
            consecutive_frames=streak,
            vehicle_center=(float(facility_pos[0]), float(facility_pos[1])),
            vehicle_heading_deg=heading_deg,
            slot_center=(slot_center[0], slot_center[1]),
            slot_orientation_deg=slot_ori,
            footprint_polygon=fp_list,
            failure_reasons=reasons,
        )


@dataclass
class SlotROI:
    """Region of interest definition for a parking bay (rect or polygon)."""

    slot_id: str
    facility_rect: Tuple[int, int, int, int]
    camera_polygon: Optional[np.ndarray] = None
    facility_polygon: Optional[List[Tuple[float, float]]] = None


@dataclass
class OccupancyObservation:
    """Temporal-validated CV occupancy classification for one parking slot."""

    slot_id: str
    status: str                       # "available", "occupied", or "unknown"
    raw_status: str
    marker_id: Optional[int]
    edge_density: float
    intensity_std: float
    foreground_ratio: float
    edge_based_occupied: bool
    fg_based_occupied: bool
    consecutive_count: int
    confirmed: bool
    vehicle_id: Optional[int] = None
    position: Optional[Tuple[float, float]] = None
    facility_pos: Optional[Tuple[float, float]] = None
    confidence: float = 0.0
    frame_seq: int = 0
    timestamp: float = 0.0
    source: str = "LIVE_CAMERA"


def slot_rois_from_parking_slots(slots: Sequence[object]) -> List[SlotROI]:
    """Build custom SlotROIs cleanly from Aerial Mode 2 ParkingSlot polygon geometry."""
    rois: List[SlotROI] = []
    for slot in slots:
        sid = str(getattr(slot, "slot_id"))
        rect = tuple(int(v) for v in getattr(slot, "rect"))  # type: ignore[misc]
        poly_raw = getattr(slot, "polygon", None)
        fac_poly = (
            [(float(p[0]), float(p[1])) for p in poly_raw]
            if poly_raw and len(poly_raw) >= 3
            else None
        )
        rois.append(SlotROI(slot_id=sid, facility_rect=rect, facility_polygon=fac_poly))  # type: ignore[arg-type]
    return rois


def default_slot_rois() -> List[SlotROI]:
    """Build the 12 SlotROI definitions aligned with ParkingManager's P1-P12 layout."""
    rois: List[SlotROI] = []
    slot_w, slot_h, gap_x, start_x = 80, 100, 14, 152
    slot_num = 1
    for top_y in (216, 416):
        for col_idx in range(6):
            x = start_x + col_idx * (slot_w + gap_x)
            rois.append(SlotROI(slot_id=f"P{slot_num}", facility_rect=(x, top_y, slot_w, slot_h)))
            slot_num += 1
    return rois


def _point_in_rect(pt: Tuple[float, float], rect: Tuple[int, int, int, int]) -> bool:
    x, y, w, h = rect
    return x <= pt[0] <= x + w and y <= pt[1] <= y + h


def _point_in_polygon(pt: Tuple[float, float], poly: np.ndarray) -> bool:
    res = cv2.pointPolygonTest(poly.reshape(-1, 1, 2).astype(np.float32), pt, False)
    return res >= 0


class OccupancyDetector:
    """
    Determines per-slot occupancy from ArUco presence, foreground/edge image analysis,
    camera FOV bounds checks ('unknown' when off-screen), and temporal confirmation.
    """

    def __init__(
        self,
        slot_rois: Optional[Sequence[SlotROI]] = None,
        confirm_frames: int = config.OCCUPANCY_CONFIRM_FRAMES,
        edge_threshold: float = config.OCCUPANCY_EDGE_THRESHOLD,
        fg_threshold: float = config.OCCUPANCY_FG_THRESHOLD,
        mode: str = "aruco",  # "aruco", "foreground", or "hybrid"
    ) -> None:
        self.slot_rois: List[SlotROI] = list(slot_rois) if slot_rois is not None else default_slot_rois()
        self.confirm_frames = max(1, int(confirm_frames))
        self.edge_threshold = float(edge_threshold)
        self.fg_threshold = float(fg_threshold)
        self.mode = mode if mode in ("aruco", "foreground", "hybrid") else "aruco"

        self._pending_state: Dict[str, str] = {r.slot_id: "unknown" for r in self.slot_rois}
        self._pending_count: Dict[str, int] = {r.slot_id: 0 for r in self.slot_rois}
        self._confirmed_state: Dict[str, str] = {r.slot_id: "unknown" for r in self.slot_rois}

    def reset(self) -> None:
        for sid in self._pending_state:
            self._pending_state[sid] = "unknown"
            self._pending_count[sid] = 0
            self._confirmed_state[sid] = "unknown"

    def set_camera_roi(self, slot_id: str, polygon: Sequence[Tuple[float, float]]) -> None:
        poly = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        for roi in self.slot_rois:
            if roi.slot_id == slot_id:
                roi.camera_polygon = poly
                return
        raise KeyError(f"Unknown slot_id: {slot_id}")

    def _resolve_camera_polygon(
        self, roi: SlotROI, spatial_mapper: Optional[SpatialMapper]
    ) -> Optional[np.ndarray]:
        if roi.camera_polygon is not None:
            return roi.camera_polygon
        if spatial_mapper is not None and spatial_mapper.has_valid_homography:
            if roi.facility_polygon and len(roi.facility_polygon) >= 3:
                return spatial_mapper.facility_to_camera(roi.facility_polygon)
            x, y, w, h = roi.facility_rect
            fac_corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
            return spatial_mapper.facility_to_camera(fac_corners)
        return None

    def _analyze_roi_image(
        self,
        gray: np.ndarray,
        cam_poly: Optional[np.ndarray],
        foreground_mask: Optional[np.ndarray],
    ) -> Tuple[float, float, float, bool, bool, bool]:
        if cam_poly is None or gray.size == 0:
            return 0.0, 0.0, 0.0, False, False, False

        h_img, w_img = gray.shape[:2]
        poly_int = np.round(cam_poly).astype(np.int32)
        x, y, w, h = cv2.boundingRect(poly_int)
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w_img, x + w), min(h_img, y + h)
        if x1 - x0 < 6 or y1 - y0 < 6:
            return 0.0, 0.0, 0.0, False, False, False

        patch = gray[y0:y1, x0:x1]
        shifted = poly_int - np.array([[x0, y0]], dtype=np.int32)
        mask = np.zeros(patch.shape, dtype=np.uint8)
        cv2.fillPoly(mask, [shifted], 255)
        area = int(cv2.countNonZero(mask))
        if area < 20:
            return 0.0, 0.0, 0.0, False, False, False

        edges = cv2.Canny(patch, 60, 150)
        edge_density = float(cv2.countNonZero(cv2.bitwise_and(edges, mask))) / float(area)
        _, std_arr = cv2.meanStdDev(patch, mask=mask)
        intensity_std = float(std_arr[0, 0])
        edge_occ = edge_density >= self.edge_threshold

        fg_ratio = 0.0
        fg_occ = False
        if foreground_mask is not None and foreground_mask.shape[:2] == gray.shape[:2]:
            fg_patch = foreground_mask[y0:y1, x0:x1]
            fg_ratio = float(cv2.countNonZero(cv2.bitwise_and(fg_patch, mask))) / float(area)
            fg_occ = fg_ratio >= self.fg_threshold

        return edge_density, intensity_std, fg_ratio, edge_occ, fg_occ, True

    def analyze_frame(
        self,
        frame: np.ndarray,
        detections: List[MarkerDetection],
        spatial_mapper: Optional[SpatialMapper] = None,
        foreground_mask: Optional[np.ndarray] = None,
        frame_seq: int = 0,
    ) -> Dict[str, OccupancyObservation]:
        """Classify each parking slot using spatial ArUco/foreground checks & temporal validation."""
        now_ts = time.monotonic()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        has_homography = spatial_mapper is not None and spatial_mapper.has_valid_homography

        mapped_markers: List[Tuple[int, Tuple[float, float], Tuple[float, float], float]] = []
        for det in detections:
            fac_pt = (
                spatial_mapper.camera_to_facility(det.center, require_inside=False)
                if has_homography and spatial_mapper is not None
                else None
            )
            mapped_markers.append(
                (
                    det.marker_id,
                    det.center,
                    fac_pt if fac_pt is not None else (-1.0, -1.0),
                    float(det.stability),
                )
            )

        observations: Dict[str, OccupancyObservation] = {}

        for roi in self.slot_rois:
            cam_poly = self._resolve_camera_polygon(roi, spatial_mapper)
            can_observe = has_homography or (roi.camera_polygon is not None)
            edge_density, intensity_std, fg_ratio, edge_occ, fg_occ, in_view = self._analyze_roi_image(
                gray, cam_poly, foreground_mask
            )

            matched_marker_id: Optional[int] = None
            matched_cam_pt: Optional[Tuple[float, float]] = None
            matched_fac_pt: Optional[Tuple[float, float]] = None
            marker_stab: float = 0.0
            if can_observe and in_view:
                for mid, cam_pt, fac_pt, stab in mapped_markers:
                    in_slot = False
                    if roi.camera_polygon is not None and _point_in_polygon(cam_pt, roi.camera_polygon):
                        in_slot = True
                    elif has_homography and fac_pt != (-1.0, -1.0):
                        if roi.facility_polygon and len(roi.facility_polygon) >= 3:
                            in_slot = _point_in_polygon(fac_pt, np.asarray(roi.facility_polygon, dtype=np.float32))
                        else:
                            in_slot = _point_in_rect(fac_pt, roi.facility_rect)
                    if in_slot:
                        matched_marker_id = mid
                        matched_cam_pt = cam_pt
                        matched_fac_pt = None if fac_pt == (-1.0, -1.0) else fac_pt
                        marker_stab = stab
                        break

                if self.mode == "foreground":
                    is_occ = fg_occ
                elif self.mode == "hybrid":
                    is_occ = (matched_marker_id is not None) or (fg_occ and edge_occ)
                else:
                    is_occ = matched_marker_id is not None
                raw_status = "occupied" if is_occ else "available"
            else:
                raw_status = "unknown"

            if raw_status == "unknown":
                self._pending_state[roi.slot_id] = "unknown"
                self._pending_count[roi.slot_id] = 0
                confirmed = False
                final_status = "unknown"
            else:
                if self._pending_state[roi.slot_id] == raw_status:
                    self._pending_count[roi.slot_id] += 1
                else:
                    self._pending_state[roi.slot_id] = raw_status
                    self._pending_count[roi.slot_id] = 1

                if self._pending_count[roi.slot_id] >= self.confirm_frames:
                    self._confirmed_state[roi.slot_id] = raw_status
                    confirmed = True
                else:
                    confirmed = self._confirmed_state[roi.slot_id] != "unknown"
                final_status = self._confirmed_state[roi.slot_id]

            obs_conf = (
                min(1.0, self._pending_count[roi.slot_id] / float(self.confirm_frames))
                if raw_status != "unknown"
                else 0.0
            )
            if marker_stab > 0.0 and matched_marker_id is not None:
                obs_conf = min(obs_conf, max(0.2, marker_stab))

            observations[roi.slot_id] = OccupancyObservation(
                slot_id=roi.slot_id,
                status=final_status,
                raw_status=raw_status,
                marker_id=matched_marker_id,
                edge_density=edge_density,
                intensity_std=intensity_std,
                foreground_ratio=fg_ratio,
                edge_based_occupied=edge_occ,
                fg_based_occupied=fg_occ,
                consecutive_count=self._pending_count[roi.slot_id],
                confirmed=confirmed,
                vehicle_id=get_vehicle_id_for_marker(matched_marker_id) if matched_marker_id is not None else None,
                position=matched_cam_pt,
                facility_pos=matched_fac_pt,
                confidence=round(obs_conf, 3),
                frame_seq=frame_seq,
                timestamp=now_ts,
                source="LIVE_CAMERA",
            )

        return observations

    def draw_occupancy_overlay(
        self,
        frame: np.ndarray,
        observations: Dict[str, OccupancyObservation],
        spatial_mapper: Optional[SpatialMapper] = None,
    ) -> np.ndarray:
        """Draw projected slot ROI polygons and occupancy status onto the camera view."""
        out = frame.copy()
        colors = {
            "available": (40, 210, 110),
            "occupied": (60, 75, 240),
            "unknown": (140, 155, 175),
        }

        for roi in self.slot_rois:
            cam_poly = self._resolve_camera_polygon(roi, spatial_mapper)
            if cam_poly is None:
                continue
            obs = observations.get(roi.slot_id)
            st = obs.status if obs else "unknown"
            col = colors.get(st, (160, 160, 160))
            pts = np.round(cam_poly).astype(np.int32)
            cv2.polylines(out, [pts], True, col, 2, cv2.LINE_AA)
            cx, cy = int(np.mean(pts[:, 0])), int(np.mean(pts[:, 1]))
            tag = f"{roi.slot_id}:{st[:3].upper()}"
            cv2.putText(out, tag, (cx - 24, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

        return out


def run_occupancy_demo(camera_index: int = config.CAMERA_INDEX) -> None:
    """Standalone live webcam parking occupancy monitoring viewer."""
    from src.motion_analyzer import MotionAnalyzer
    from src.spatial_mapper import run_interactive_homography_setup

    detector = VehicleMarkerDetector()
    spatial = SpatialMapper(auto_load=True)
    occ_detector = OccupancyDetector()
    motion_analyzer = MotionAnalyzer()

    cap = open_webcam(camera_index=camera_index)
    print("Occupancy Detector started. Configure 4-point homography with [H] if unset, [R] reset, [Q] quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            det_res = detector.detect_detailed(frame)
            if not spatial.has_valid_homography:
                spatial.estimate_from_reference_markers(det_res.detections)

            motion_res = motion_analyzer.analyze(frame, det_res.detections)
            obs = occ_detector.analyze_frame(
                frame,
                det_res.detections,
                spatial_mapper=spatial,
                foreground_mask=motion_res.foreground_mask,
            )

            vis = occ_detector.draw_occupancy_overlay(det_res.annotated_frame, obs, spatial_mapper=spatial)
            occ_n = sum(1 for o in obs.values() if o.status == "occupied")
            avail_n = sum(1 for o in obs.values() if o.status == "available")
            unk_n = sum(1 for o in obs.values() if o.status == "unknown")

            cv2.rectangle(vis, (0, 0), (vis.shape[1], 40), (15, 20, 30), -1)
            cv2.putText(
                vis,
                f"Occupancy -> OCC:{occ_n}  AVAIL:{avail_n}  UNK:{unk_n} | Homog:{'VALID' if spatial.has_valid_homography else 'UNSET'} | [H] Homog [R] Reset [Q] Quit",
                (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 230, 255),
                1,
            )
            cv2.imshow("Vision-Based Occupancy Detector", vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("r"):
                occ_detector.reset()
            elif key == ord("h"):
                cap.release()
                cv2.destroyAllWindows()
                updated = run_interactive_homography_setup(camera_index=camera_index, mapper=spatial)
                if updated is not None:
                    spatial = updated
                cap = open_webcam(camera_index=camera_index)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_occupancy_demo()
