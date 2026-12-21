"""
Multi-Marker Vehicle Tracking & Trajectory Analysis Module.

Maintains persistent vehicle tracks across consecutive frames using a 2D
constant-velocity Kalman Filter per marker ID, handles temporary marker
occlusion/disappearance without duplicating vehicles, estimates movement
direction, stationary state, and facility region, and visualizes trajectories.
"""

from collections import deque
from dataclasses import dataclass, field
import math
import sys
import time
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.marker_detector import (
    MarkerDetection,
    VehicleMarkerDetector,
    angular_diff_deg,
    compute_marker_heading_2d_deg,
    open_webcam,
)
from src.pose_estimator import PoseEstimator, VehiclePoseObservation, evaluate_marker_geometry
from src.spatial_mapper import FACILITY_BOUNDS, SpatialMapper
from src.vehicle_marker_manager import (
    get_vehicle_id_for_marker,
    is_facility_reference_id,
    is_landmark_marker_id,
)


@dataclass
class TrackedVehicle:
    """State and trajectory record for a single tracked ArUco vehicle."""

    marker_id: int
    current_center: Tuple[float, float]
    previous_center: Tuple[float, float]
    facility_pos: Optional[Tuple[float, float]]
    history: Deque[Tuple[float, float]]
    facility_history: Deque[Tuple[float, float]]
    direction_deg: Optional[float]
    speed_px_per_sec: float
    speed_m_per_sec: Optional[float]
    is_stationary: bool
    status: str         # Backward-compat: "ACTIVE", "STATIONARY", "LOST_TEMP", "RECOVERED"
    region: str         # "ENTRANCE", "EXIT", "FACILITY", "OUTSIDE", "UNMAPPED"
    missing_frames: int = 0
    total_frames_seen: int = 1
    lost_events: int = 0
    recovery_events: int = 0
    stationary_frames: int = 0
    kalman: cv2.KalmanFilter = field(repr=False, default=None)

    # Extended continuous tracking metadata (Milestone 1+)
    vehicle_id: Optional[int] = None
    track_state: str = "DETECTED"  # "DETECTED", "TRACKED", "LOST_TEMP", "RECOVERED", "LOST"
    velocity_px_per_sec: Tuple[float, float] = (0.0, 0.0)
    marker_heading_cam_deg: float = 0.0
    marker_heading_aoi_deg: Optional[float] = None
    heading_valid: bool = False
    detection_confidence: float = 0.0
    current_corners: Optional[np.ndarray] = None
    facility_corners: Optional[np.ndarray] = None
    history_is_predicted: Deque[bool] = field(default_factory=lambda: deque(maxlen=config.TRACKER_HISTORY_LEN))
    last_seen_frame: int = 0
    last_seen_timestamp: float = 0.0
    last_measured_center: Optional[Tuple[float, float]] = None
    last_measured_facility_pos: Optional[Tuple[float, float]] = None
    # Extended pose reliability, kinematics & manoeuvre fields
    raw_marker_heading_cam_deg: float = 0.0
    mounting_offset_deg: float = config.MARKER_MOUNTING_OFFSET_DEG
    position_uncertainty_px: float = 0.0
    pose_reliable: bool = True
    uncertainty_reason: str = ""
    stationary_duration_s: float = 0.0
    angular_rate_deg_s: float = 0.0
    acceleration_px_s2: float = 0.0
    turning_state: str = "STRAIGHT"         # "STRAIGHT", "LEFT", "RIGHT"
    motion_mode: str = "STATIONARY"         # "FORWARD", "REVERSE", "STATIONARY"
    facility_direction_deg: Optional[float] = None
    pose_observation: Optional[VehiclePoseObservation] = None


def _create_kalman(init_x: float, init_y: float) -> cv2.KalmanFilter:
    """Create a 4-state [x, y, vx, vy], 2-measurement [x, y] Kalman filter."""
    kf = cv2.KalmanFilter(4, 2)
    kf.transitionMatrix = np.array(
        [
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        dtype=np.float32,
    )
    kf.measurementMatrix = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ],
        dtype=np.float32,
    )
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1
    kf.errorCovPost = np.eye(4, dtype=np.float32)
    kf.statePost = np.array([[init_x], [init_y], [0.0], [0.0]], dtype=np.float32)
    return kf


def _classify_facility_region(
    fac_pos: Optional[Tuple[float, float]],
    spatial_mapper: Optional[SpatialMapper] = None,
    entrance_pos: Optional[Tuple[float, float]] = None,
    exit_pos: Optional[Tuple[float, float]] = None,
) -> str:
    """Classify whether a mapped coordinate lies near Entrance, Exit, or inside Facility/AOI."""
    if fac_pos is None:
        return "UNMAPPED"
    fx, fy = fac_pos
    ex, ey = entrance_pos if entrance_pos is not None else config.ENTRANCE_POS
    ox, oy = exit_pos if exit_pos is not None else config.EXIT_POS
    rad = config.CV_EXIT_REGION_RADIUS_PX
    if math.hypot(fx - ex, fy - ey) <= rad:
        return "ENTRANCE"
    if math.hypot(fx - ox, fy - oy) <= rad:
        return "EXIT"
    x0, y0, x1, y1 = spatial_mapper.target_bounds if spatial_mapper is not None else FACILITY_BOUNDS
    if x0 <= fx <= x1 and y0 <= fy <= y1:
        return "FACILITY"
    return "OUTSIDE"


class VehicleTracker:
    """Multi-marker Kalman tracker with trajectory history, 2D heading, and recovery."""

    def __init__(
        self,
        max_missing_frames: int = config.TRACKER_MAX_MISSING_FRAMES,
        stationary_speed_px: float = config.TRACKER_STATIONARY_SPEED_PX,
        stationary_confirm_frames: int = config.TRACKER_STATIONARY_CONFIRM_FRAMES,
        track_confirm_frames: int = config.TRACKER_CONFIRM_FRAMES,
        history_len: int = config.TRACKER_HISTORY_LEN,
        entrance_pos: Optional[Tuple[float, float]] = None,
        exit_pos: Optional[Tuple[float, float]] = None,
        mounting_offset_deg: float = config.MARKER_MOUNTING_OFFSET_DEG,
        pose_estimator: Optional[PoseEstimator] = None,
    ) -> None:
        self.max_missing_frames = int(max_missing_frames)
        self.stationary_speed_px = float(stationary_speed_px)
        self.stationary_confirm_frames = max(1, int(stationary_confirm_frames))
        self.track_confirm_frames = max(1, int(track_confirm_frames))
        self.history_len = int(history_len)
        self.entrance_pos = entrance_pos
        self.exit_pos = exit_pos
        self.mounting_offset_deg = float(mounting_offset_deg)
        self.pose_estimator = (
            pose_estimator
            if pose_estimator is not None
            else PoseEstimator(auto_load=False, mounting_offset_deg=self.mounting_offset_deg)
        )
        self.tracks: Dict[int, TrackedVehicle] = {}
        self.removed_tracks: Dict[int, TrackedVehicle] = {}
        self.infrastructure_detections: Dict[int, MarkerDetection] = {}
        self.frame_index: int = 0
        self.total_lost_events: int = 0
        self.total_recovery_events: int = 0
        self.total_stale_removed: int = 0

    def reset(self) -> None:
        self.tracks.clear()
        self.removed_tracks.clear()
        self.infrastructure_detections.clear()
        self.pose_estimator.reset_smoothing()
        self.frame_index = 0
        self.total_lost_events = 0
        self.total_recovery_events = 0
        self.total_stale_removed = 0

    def update(
        self,
        detections: List[MarkerDetection],
        dt: float = 1.0 / 30.0,
        spatial_mapper: Optional[SpatialMapper] = None,
        pose_observations: Optional[Dict[int, VehiclePoseObservation]] = None,
    ) -> Dict[int, TrackedVehicle]:
        """Update Kalman tracks with current frame detections, pose reliability, and prune stale tracks."""
        self.frame_index += 1
        now_ts = time.monotonic()
        dt_safe = max(1e-3, float(dt))

        # Separate facility/landmark markers (40-49) strictly from vehicle tracks (0-39)
        self.infrastructure_detections = {}
        vehicle_detections: List[MarkerDetection] = []
        for det in detections:
            if is_facility_reference_id(det.marker_id) or is_landmark_marker_id(det.marker_id):
                self.infrastructure_detections[det.marker_id] = det
            else:
                vehicle_detections.append(det)

        det_by_id: Dict[int, MarkerDetection] = {d.marker_id: d for d in vehicle_detections}
        has_spatial = spatial_mapper is not None and spatial_mapper.has_valid_homography
        ppm = spatial_mapper.pixels_per_meter if has_spatial and spatial_mapper is not None else None

        obs_map = pose_observations
        if obs_map is None and vehicle_detections:
            obs_map = self.pose_estimator.estimate_vehicle_observations(
                vehicle_detections,
                spatial_mapper=spatial_mapper,
                timestamp=now_ts,
            )
        obs_map = obs_map or {}

        # 1. Update existing tracks (matched or temporarily missing)
        to_remove: List[int] = []
        for mid, track in self.tracks.items():
            # Update Kalman dt transition
            track.kalman.transitionMatrix[0, 2] = dt_safe
            track.kalman.transitionMatrix[1, 3] = dt_safe
            pred = track.kalman.predict()
            px, py = float(pred[0, 0]), float(pred[1, 0])

            if mid in det_by_id:
                det = det_by_id[mid]
                obs = obs_map.get(mid)
                meas = np.array([[np.float32(det.center[0])], [np.float32(det.center[1])]])
                corrected = track.kalman.correct(meas)
                cx, cy = float(corrected[0, 0]), float(corrected[1, 0])
                err_cov = track.kalman.errorCovPost
                pos_unc = math.sqrt(max(0.0, float(err_cov[0, 0] + err_cov[1, 1])))

                was_missing = track.missing_frames > 0
                prev_speed = track.speed_px_per_sec
                prev_hdg = track.marker_heading_cam_deg
                prev_fac_pt = track.facility_pos

                track.previous_center = track.current_center
                track.current_center = (cx, cy)
                track.last_measured_center = det.center
                track.current_corners = det.corners.copy()
                track.history.append((cx, cy))
                track.history_is_predicted.append(False)
                track.position_uncertainty_px = round(pos_unc, 2)

                if obs is not None:
                    track.raw_marker_heading_cam_deg = obs.raw_marker_heading_cam_deg
                    track.mounting_offset_deg = obs.mounting_offset_deg
                    track.marker_heading_cam_deg = obs.vehicle_heading_cam_deg
                    track.heading_valid = True
                    track.pose_reliable = obs.is_reliable
                    track.uncertainty_reason = obs.uncertainty_reason
                    track.pose_observation = obs
                    fac_heading = obs.vehicle_heading_aoi_deg
                    det_conf = obs.detection_quality
                else:
                    _, _, geom_ok, u_reason = evaluate_marker_geometry(det.corners)
                    cam_ang, cam_ok = compute_marker_heading_2d_deg(det.corners)
                    track.raw_marker_heading_cam_deg = det.angle_deg if det.heading_valid else cam_ang
                    track.marker_heading_cam_deg = track.raw_marker_heading_cam_deg
                    track.heading_valid = bool(det.heading_valid or cam_ok)
                    track.pose_reliable = bool(geom_ok and track.heading_valid)
                    track.uncertainty_reason = u_reason
                    fac_heading = (
                        spatial_mapper.camera_heading_to_facility_deg(det.corners)
                        if has_spatial and spatial_mapper is not None
                        else None
                    )
                    det_conf = float(det.stability)

                ang_rate = angular_diff_deg(prev_hdg, track.marker_heading_cam_deg) / dt_safe
                track.angular_rate_deg_s = ang_rate
                if abs(ang_rate) >= 18.0:
                    track.turning_state = "LEFT" if ang_rate > 0 else "RIGHT"
                else:
                    track.turning_state = "STRAIGHT"

                fac_pt = (
                    obs.facility_pos
                    if obs is not None and obs.facility_pos is not None
                    else (
                        spatial_mapper.camera_to_facility((cx, cy))
                        if has_spatial and spatial_mapper is not None
                        else None
                    )
                )
                fac_corners = (
                    spatial_mapper.camera_corners_to_facility(det.corners)
                    if has_spatial and spatial_mapper is not None
                    else None
                )

                track.facility_pos = fac_pt
                track.facility_corners = fac_corners
                track.marker_heading_aoi_deg = fac_heading
                if fac_pt is not None:
                    track.last_measured_facility_pos = fac_pt
                    track.facility_history.append(fac_pt)
                    if prev_fac_pt is not None and math.hypot(fac_pt[0] - prev_fac_pt[0], fac_pt[1] - prev_fac_pt[1]) >= 1.5:
                        track.facility_direction_deg = math.degrees(
                            math.atan2(-(fac_pt[1] - prev_fac_pt[1]), fac_pt[0] - prev_fac_pt[0])
                        )
                else:
                    track.facility_direction_deg = None

                track.region = _classify_facility_region(
                    fac_pt,
                    spatial_mapper=spatial_mapper,
                    entrance_pos=self.entrance_pos,
                    exit_pos=self.exit_pos,
                )

                dx = cx - track.previous_center[0]
                dy = cy - track.previous_center[1]
                disp = math.hypot(dx, dy)
                speed_px = disp / dt_safe
                track.velocity_px_per_sec = (dx / dt_safe, dy / dt_safe)
                track.speed_px_per_sec = speed_px
                track.acceleration_px_s2 = (speed_px - prev_speed) / dt_safe

                if ppm is not None and fac_pt is not None and len(track.facility_history) >= 2:
                    f_prev = track.facility_history[-2]
                    f_disp = math.hypot(fac_pt[0] - f_prev[0], fac_pt[1] - f_prev[1])
                    track.speed_m_per_sec = (f_disp / ppm) / dt_safe
                else:
                    track.speed_m_per_sec = None

                if disp >= 1.5:
                    track.direction_deg = math.degrees(math.atan2(dy, dx))
                if speed_px < self.stationary_speed_px:
                    track.stationary_frames += 1
                    track.stationary_duration_s += dt_safe
                else:
                    track.stationary_frames = 0
                    track.stationary_duration_s = 0.0

                track.is_stationary = track.stationary_frames >= self.stationary_confirm_frames

                # Compare vehicle forward heading against actual displacement direction for Forward vs Reverse
                if track.is_stationary or disp < 1.5:
                    track.motion_mode = "STATIONARY"
                else:
                    # Convert screen-Y direction to CCW Cartesian convention matching marker_heading_cam_deg
                    move_ccw_deg = math.degrees(math.atan2(-dy, dx))
                    align_dot = math.cos(math.radians(angular_diff_deg(track.marker_heading_cam_deg, move_ccw_deg)))
                    track.motion_mode = "REVERSE" if align_dot < -0.35 else "FORWARD"

                track.missing_frames = 0
                track.total_frames_seen += 1
                track.detection_confidence = float(det_conf)
                track.last_seen_frame = self.frame_index
                track.last_seen_timestamp = now_ts

                if was_missing:
                    track.status = "RECOVERED"
                    track.track_state = "RECOVERED"
                    track.recovery_events += 1
                    self.total_recovery_events += 1
                elif track.is_stationary:
                    track.status = "STATIONARY"
                    track.track_state = "TRACKED" if track.total_frames_seen >= self.track_confirm_frames else "DETECTED"
                else:
                    track.status = "ACTIVE"
                    track.track_state = "TRACKED" if track.total_frames_seen >= self.track_confirm_frames else "DETECTED"
            else:
                if track.missing_frames == 0:
                    track.lost_events += 1
                    self.total_lost_events += 1
                track.missing_frames += 1
                track.previous_center = track.current_center
                track.current_center = (px, py)
                track.history.append((px, py))
                track.history_is_predicted.append(True)
                track.velocity_px_per_sec = (float(pred[2, 0]), float(pred[3, 0]))
                track.speed_px_per_sec = math.hypot(float(pred[2, 0]), float(pred[3, 0]))
                err_cov = track.kalman.errorCovPost
                track.position_uncertainty_px = round(math.sqrt(max(0.0, float(err_cov[0, 0] + err_cov[1, 1]))), 2)
                track.pose_reliable = False
                track.uncertainty_reason = "Temporary occlusion (Kalman prediction)"

                if has_spatial and spatial_mapper is not None:
                    pred_fac = spatial_mapper.camera_to_facility((px, py))
                    track.facility_pos = pred_fac
                    if pred_fac is not None:
                        track.facility_history.append(pred_fac)
                    track.region = _classify_facility_region(
                        pred_fac,
                        spatial_mapper=spatial_mapper,
                        entrance_pos=self.entrance_pos,
                        exit_pos=self.exit_pos,
                    )

                track.status = "LOST_TEMP"
                track.track_state = "LOST_TEMP"
                track.detection_confidence = max(0.0, track.detection_confidence * 0.85)
                if track.missing_frames > self.max_missing_frames:
                    to_remove.append(mid)

        for mid in to_remove:
            stale = self.tracks.pop(mid)
            stale.track_state = "LOST"
            self.removed_tracks[mid] = stale
            self.total_stale_removed += 1

        # 2. Initialize tracks for newly seen vehicle markers
        for mid, det in det_by_id.items():
            if mid in self.tracks:
                continue
            obs = obs_map.get(mid)
            cx, cy = det.center
            kf = _create_kalman(cx, cy)
            fac_pt = (
                obs.facility_pos
                if obs is not None and obs.facility_pos is not None
                else (
                    spatial_mapper.camera_to_facility((cx, cy))
                    if has_spatial and spatial_mapper is not None
                    else None
                )
            )
            fac_corners = (
                spatial_mapper.camera_corners_to_facility(det.corners)
                if has_spatial and spatial_mapper is not None
                else None
            )
            fac_heading = (
                obs.vehicle_heading_aoi_deg
                if obs is not None and obs.vehicle_heading_aoi_deg is not None
                else (
                    spatial_mapper.camera_heading_to_facility_deg(det.corners)
                    if has_spatial and spatial_mapper is not None
                    else None
                )
            )
            cam_ang, cam_ok = compute_marker_heading_2d_deg(det.corners)
            init_hdg = obs.vehicle_heading_cam_deg if obs is not None else (det.angle_deg if det.heading_valid else cam_ang)
            init_rel = obs.is_reliable if obs is not None else bool(det.heading_valid or cam_ok)
            hist: Deque[Tuple[float, float]] = deque([(cx, cy)], maxlen=self.history_len)
            hist_pred: Deque[bool] = deque([False], maxlen=self.history_len)
            fhist: Deque[Tuple[float, float]] = deque([fac_pt] if fac_pt is not None else [], maxlen=self.history_len)

            self.tracks[mid] = TrackedVehicle(
                marker_id=mid,
                current_center=(cx, cy),
                previous_center=(cx, cy),
                facility_pos=fac_pt,
                history=hist,
                facility_history=fhist,
                direction_deg=None,
                speed_px_per_sec=0.0,
                speed_m_per_sec=None,
                is_stationary=False,
                status="ACTIVE",
                region=_classify_facility_region(
                    fac_pt,
                    spatial_mapper=spatial_mapper,
                    entrance_pos=self.entrance_pos,
                    exit_pos=self.exit_pos,
                ),
                kalman=kf,
                vehicle_id=get_vehicle_id_for_marker(mid),
                track_state="DETECTED",
                marker_heading_cam_deg=init_hdg,
                marker_heading_aoi_deg=fac_heading,
                heading_valid=bool(det.heading_valid or cam_ok),
                detection_confidence=float(obs.detection_quality if obs is not None else det.stability),
                current_corners=det.corners.copy(),
                facility_corners=fac_corners,
                history_is_predicted=hist_pred,
                last_seen_frame=self.frame_index,
                last_seen_timestamp=now_ts,
                last_measured_center=det.center,
                last_measured_facility_pos=fac_pt,
                raw_marker_heading_cam_deg=obs.raw_marker_heading_cam_deg if obs is not None else cam_ang,
                mounting_offset_deg=obs.mounting_offset_deg if obs is not None else self.mounting_offset_deg,
                position_uncertainty_px=1.0,
                pose_reliable=init_rel,
                uncertainty_reason=obs.uncertainty_reason if obs is not None else "",
                pose_observation=obs,
            )

        return self.tracks

    def draw_tracks(self, frame: np.ndarray) -> np.ndarray:
        """Render trajectory history, Kalman positions, status, and direction arrows."""
        out = frame.copy()
        status_colors = {
            "ACTIVE": (0, 230, 120),
            "STATIONARY": (255, 190, 40),
            "RECOVERED": (255, 220, 0),
            "LOST_TEMP": (0, 120, 255),
        }

        for mid, track in sorted(self.tracks.items()):
            col = status_colors.get(track.status, (200, 200, 200))
            pts = list(track.history)
            preds = list(track.history_is_predicted)
            if len(pts) >= 2:
                for i in range(len(pts) - 1):
                    p1 = (int(round(pts[i][0])), int(round(pts[i][1])))
                    p2 = (int(round(pts[i + 1][0])), int(round(pts[i + 1][1])))
                    is_p = (i + 1 < len(preds) and preds[i + 1])
                    seg_col = (0, 140, 255) if is_p else col
                    cv2.line(out, p1, p2, seg_col, 2, cv2.LINE_AA)
                    if is_p:
                        cv2.circle(out, p2, 3, (0, 140, 255), -1)

            cx, cy = int(round(track.current_center[0])), int(round(track.current_center[1]))
            cv2.circle(out, (cx, cy), 6, col, 2, cv2.LINE_AA)

            # Separate independent 2D marker heading arrow (cyan) vs motion vector arrow
            if track.heading_valid:
                hr = math.radians(track.marker_heading_cam_deg)
                hx = int(round(cx + 22.0 * math.cos(hr)))
                hy = int(round(cy - 22.0 * math.sin(hr)))
                cv2.arrowedLine(out, (cx, cy), (hx, hy), (255, 210, 60), 2, tipLength=0.35)

            if track.direction_deg is not None and not track.is_stationary and track.status != "LOST_TEMP":
                rad = math.radians(track.direction_deg)
                ax = int(round(cx + 26 * math.cos(rad)))
                ay = int(round(cy + 26 * math.sin(rad)))
                cv2.arrowedLine(out, (cx, cy), (ax, ay), col, 2, tipLength=0.35)

            speed_txt = (
                f"{track.speed_m_per_sec:.2f}m/s"
                if track.speed_m_per_sec is not None
                else f"{track.speed_px_per_sec:.0f}px/s"
            )
            tag = f"T{mid:02d} [{track.track_state}] {speed_txt} ({track.region})"
            pos = (max(8, cx - 50), min(out.shape[0] - 10, cy + 22))
            cv2.putText(out, tag, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, tag, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)

        return out


def run_tracking_demo(camera_index: int = config.CAMERA_INDEX) -> None:
    """Standalone live webcam multi-marker tracking & motion analysis viewer."""
    from src.motion_analyzer import MotionAnalyzer
    from src.spatial_mapper import run_interactive_homography_setup

    detector = VehicleMarkerDetector()
    spatial = SpatialMapper(auto_load=True)
    tracker = VehicleTracker()
    motion_analyzer = MotionAnalyzer()

    cap = open_webcam(camera_index=camera_index)
    last_t = cv2.getTickCount()
    freq = cv2.getTickFrequency()
    print(
        "Tracking & Motion Analysis started. "
        "Press [H] configure homography, [R] reset, [Q] quit."
    )

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            now = cv2.getTickCount()
            dt = (now - last_t) / freq
            last_t = now

            det_res = detector.detect_detailed(frame)
            if not spatial.has_valid_homography:
                spatial.estimate_from_reference_markers(det_res.detections)

            tracker.update(det_res.detections, dt=dt, spatial_mapper=spatial)
            motion_res = motion_analyzer.analyze(frame, det_res.detections)

            vis_trk = tracker.draw_tracks(det_res.annotated_frame)
            vis_flow = motion_res.flow_vis
            fg_bgr = cv2.cvtColor(motion_res.foreground_mask, cv2.COLOR_GRAY2BGR)
            cv2.putText(fg_bgr, "MOG2 Foreground Mask", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 255), 1)

            pw, ph = 420, 260
            composite = np.hstack([
                cv2.resize(vis_trk, (pw, ph)),
                cv2.resize(vis_flow, (pw, ph)),
                cv2.resize(fg_bgr, (pw, ph)),
            ])
            cv2.rectangle(composite, (0, 0), (composite.shape[1], 36), (15, 20, 30), -1)
            cv2.putText(
                composite,
                f"Tracks:{len(tracker.tracks)} | Flow:{motion_res.mean_magnitude_px:.1f}px | FG Regions:{len(motion_res.moving_regions)} | Homog:{'VALID' if spatial.has_valid_homography else 'UNSET'} | [H] Homog [R] Reset [Q] Quit",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 230, 255),
                1,
            )
            cv2.imshow("Multi-Marker Tracking & Motion Analysis", composite)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("r"):
                tracker.reset()
                motion_analyzer.reset()
            elif key == ord("h"):
                cap.release()
                cv2.destroyAllWindows()
                updated = run_interactive_homography_setup(camera_index=camera_index, mapper=spatial)
                if updated is not None:
                    spatial = updated
                cap = open_webcam(camera_index=camera_index)
                last_t = cv2.getTickCount()
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_tracking_demo()
