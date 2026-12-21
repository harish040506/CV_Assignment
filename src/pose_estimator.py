"""
3D & 2D Vehicle Marker Pose Estimation Module.

Uses calibrated camera intrinsics, distortion coefficients, and configured
physical ArUco marker dimensions to estimate 6-DoF marker pose via cv2.solvePnP()
while also computing reliable, temporally smoothed 2D vehicle heading (accounting
for configurable marker-to-vehicle mounting offset), pixel-geometry reliability
validation, camera/facility coordinates, and uncertainty diagnostics.
"""

from dataclasses import dataclass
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
from src.camera_calibration import CalibrationResult, CameraCalibrator, load_calibration
from src.marker_detector import (
    MarkerDetection,
    VehicleMarkerDetector,
    angular_diff_deg,
    compute_marker_heading_2d_deg,
    normalize_angle_deg,
    open_webcam,
)
from src.vehicle_marker_manager import get_vehicle_id_for_marker


@dataclass
class MarkerPose:
    """Estimated 3D pose of a detected ArUco marker in the camera coordinate frame."""

    marker_id: int
    rvec: np.ndarray                         # Shape (3, 1) Rodrigues rotation vector
    tvec: np.ndarray                         # Shape (3, 1) translation vector (meters)
    position_m: Tuple[float, float, float]   # (X, Y, Z) in camera frame (meters)
    distance_m: float                        # Euclidean distance ||tvec|| (meters)
    euler_deg: Tuple[float, float, float]    # (roll, pitch, yaw) in degrees


@dataclass
class VehiclePoseObservation:
    """Unified 2D + optional 3D vehicle pose observation with explicit reliability."""

    vehicle_id: Optional[int]
    marker_id: int
    center_cam: Tuple[float, float]
    corners_cam: np.ndarray
    raw_marker_heading_cam_deg: float
    mounting_offset_deg: float
    vehicle_heading_cam_deg: float
    facility_pos: Optional[Tuple[float, float]] = None
    vehicle_heading_aoi_deg: Optional[float] = None
    pose_3d: Optional[MarkerPose] = None
    timestamp: float = 0.0
    pixel_size: float = 0.0
    aspect_ratio: float = 1.0
    detection_quality: float = 0.0
    track_state: str = "DETECTED"
    position_uncertainty_px: float = 0.0
    is_reliable: bool = True
    uncertainty_reason: str = ""


def evaluate_marker_geometry(corners: np.ndarray) -> Tuple[float, float, bool, str]:
    """
    Inspect the 4 detected corner coordinates for pixel scale, convexity, and
    perspective/blur distortion so unreliable observations are never trusted.
    """
    pts = np.asarray(corners, dtype=np.float32).reshape((4, 2))
    edges = [
        float(math.hypot(pts[(i + 1) % 4][0] - pts[i][0], pts[(i + 1) % 4][1] - pts[i][1]))
        for i in range(4)
    ]
    min_side = min(edges)
    max_side = max(edges)
    if max_side <= 1e-3 or min_side <= 1e-3:
        return 0.0, 0.0, False, "Degenerate zero-size quad"

    aspect = min_side / max_side
    area = float(cv2.contourArea(pts))
    if not cv2.isContourConvex(np.round(pts).astype(np.int32)) or area < (config.POSE_MIN_PIXEL_SIZE ** 2) * 0.4:
        return min_side, aspect, False, "Non-convex or tiny quad area"
    if min_side < config.POSE_MIN_PIXEL_SIZE:
        return min_side, aspect, False, f"Small marker side ({min_side:.1f}px < {config.POSE_MIN_PIXEL_SIZE:.0f}px)"
    if aspect < config.POSE_MIN_ASPECT_RATIO:
        return min_side, aspect, False, f"Severe perspective skew (ratio={aspect:.2f})"
    return min_side, aspect, True, ""


def _rotation_matrix_to_euler_deg(rot_mat: np.ndarray) -> Tuple[float, float, float]:
    """Convert a 3x3 rotation matrix to (roll, pitch, yaw) in degrees."""
    sy = math.sqrt(rot_mat[0, 0] ** 2 + rot_mat[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        roll = math.atan2(rot_mat[2, 1], rot_mat[2, 2])
        pitch = math.atan2(-rot_mat[2, 0], sy)
        yaw = math.atan2(rot_mat[1, 0], rot_mat[0, 0])
    else:
        roll = math.atan2(-rot_mat[1, 2], rot_mat[1, 1])
        pitch = math.atan2(-rot_mat[2, 0], sy)
        yaw = 0.0
    return (
        math.degrees(roll),
        math.degrees(pitch),
        math.degrees(yaw),
    )


class PoseEstimator:
    """Estimates 6-DoF calibrated pose and smoothed 2D vehicle heading with reliability."""

    def __init__(
        self,
        calibration: Optional[CalibrationResult] = None,
        marker_size_m: float = config.PHYSICAL_MARKER_SIZE_M,
        auto_load: bool = True,
        mounting_offset_deg: float = config.MARKER_MOUNTING_OFFSET_DEG,
        smoothing_alpha: float = config.POSE_HEADING_EMA_ALPHA,
    ) -> None:
        self.calibration = calibration if calibration is not None else (
            load_calibration() if auto_load else None
        )
        self.marker_size_m = float(marker_size_m)
        self.mounting_offset_deg = float(mounting_offset_deg)
        self.smoothing_alpha = max(0.05, min(1.0, float(smoothing_alpha)))
        self._smoothed_cam_headings: Dict[int, float] = {}
        self._smoothed_aoi_headings: Dict[int, float] = {}

    def reset_smoothing(self) -> None:
        self._smoothed_cam_headings.clear()
        self._smoothed_aoi_headings.clear()

    @property
    def has_calibration(self) -> bool:
        if self.calibration is None or self.marker_size_m <= 0.0:
            return False
        ok, _ = CameraCalibrator.validate_calibration(self.calibration)
        return ok

    def reload_calibration(self, path: Path = config.CALIBRATION_FILE) -> bool:
        self.calibration = load_calibration(path)
        return self.has_calibration

    @staticmethod
    def build_marker_object_points(marker_size_m: float) -> np.ndarray:
        """
        Return the 4 planar 3D corners (TL, TR, BR, BL) centered at the marker
        origin in meters, matching OpenCV ArUco corner ordering.
        """
        half = marker_size_m / 2.0
        return np.array(
            [
                [-half, half, 0.0],
                [half, half, 0.0],
                [half, -half, 0.0],
                [-half, -half, 0.0],
            ],
            dtype=np.float32,
        )

    def _smooth_angle(self, cache: Dict[int, float], key: int, new_deg: float) -> Tuple[float, bool]:
        """Circular exponential smoothing with wraparound and sudden-jump flagging."""
        wrapped = normalize_angle_deg(new_deg)
        if key not in cache:
            cache[key] = wrapped
            return wrapped, True
        prev = cache[key]
        delta = angular_diff_deg(prev, wrapped)
        if abs(delta) > config.POSE_MAX_ANGLE_JUMP_DEG:
            # Flag transient outlier jump while dampening its immediate impact
            damped = normalize_angle_deg(prev + 0.15 * delta)
            cache[key] = damped
            return damped, False
        smoothed = normalize_angle_deg(prev + self.smoothing_alpha * delta)
        cache[key] = smoothed
        return smoothed, True

    def estimate_vehicle_observations(
        self,
        detections: List[MarkerDetection],
        spatial_mapper: Optional[object] = None,
        mounting_offsets: Optional[Dict[int, float]] = None,
        track_states: Optional[Dict[int, Tuple[str, float]]] = None,
        timestamp: Optional[float] = None,
    ) -> Dict[int, VehiclePoseObservation]:
        """
        Compute complete 2D + 3D + AOI vehicle pose observations with explicit
        mounting-offset adjustment, circular smoothing, and reliability validation.
        """
        now_ts = time.monotonic() if timestamp is None else float(timestamp)
        poses_3d = {p.marker_id: p for p in self.estimate_poses(detections)}
        has_spatial = bool(
            spatial_mapper is not None and getattr(spatial_mapper, "has_valid_homography", False)
        )
        cal_ok = self.has_calibration

        results: Dict[int, VehiclePoseObservation] = {}
        for det in detections:
            mid = det.marker_id
            vid = get_vehicle_id_for_marker(mid)
            mount_off = (
                float(mounting_offsets[mid])
                if mounting_offsets and mid in mounting_offsets
                else self.mounting_offset_deg
            )

            px_size, aspect, geom_ok, reason = evaluate_marker_geometry(det.corners)
            raw_cam_ang, head_ok = compute_marker_heading_2d_deg(det.corners)
            if not head_ok:
                geom_ok = False
                reason = reason or "Invalid corner orientation vector"

            adj_cam_ang = normalize_angle_deg(raw_cam_ang + mount_off)
            if geom_ok:
                smooth_cam, no_jump_cam = self._smooth_angle(self._smoothed_cam_headings, mid, adj_cam_ang)
            else:
                smooth_cam = adj_cam_ang
                no_jump_cam = True

            fac_pos: Optional[Tuple[float, float]] = None
            fac_hdg: Optional[float] = None
            no_jump_aoi = True
            if has_spatial and spatial_mapper is not None:
                fac_pos = spatial_mapper.camera_to_facility(det.center, require_inside=False)  # type: ignore[attr-defined]
                raw_aoi_hdg = spatial_mapper.camera_heading_to_facility_deg(det.corners)  # type: ignore[attr-defined]
                if raw_aoi_hdg is not None:
                    adj_aoi = normalize_angle_deg(float(raw_aoi_hdg) + mount_off)
                    if geom_ok:
                        fac_hdg, no_jump_aoi = self._smooth_angle(self._smoothed_aoi_headings, mid, adj_aoi)
                    else:
                        fac_hdg = adj_aoi

            if not (no_jump_cam and no_jump_aoi):
                geom_ok = False
                reason = reason or f"Sudden heading jump > {config.POSE_MAX_ANGLE_JUMP_DEG:.0f} deg"

            t_state, pos_unc = ("DETECTED", 0.0)
            if track_states and mid in track_states:
                t_state, pos_unc = track_states[mid]

            p3d = poses_3d.get(mid) if geom_ok else None
            # Penalize detection quality when geometry/calibration/aspect is degraded
            geom_factor = min(1.0, px_size / max(1.0, config.POSE_MIN_PIXEL_SIZE * 1.5)) * min(1.0, aspect / 0.75)
            det_quality = max(0.0, min(1.0, float(det.stability) * (geom_factor if geom_ok else 0.35)))
            if cal_ok and p3d is None and geom_ok:
                det_quality *= 0.85

            results[mid] = VehiclePoseObservation(
                vehicle_id=vid,
                marker_id=mid,
                center_cam=det.center,
                corners_cam=det.corners.copy(),
                raw_marker_heading_cam_deg=raw_cam_ang,
                mounting_offset_deg=mount_off,
                vehicle_heading_cam_deg=smooth_cam,
                facility_pos=fac_pos,
                vehicle_heading_aoi_deg=fac_hdg,
                pose_3d=p3d,
                timestamp=now_ts,
                pixel_size=round(px_size, 2),
                aspect_ratio=round(aspect, 3),
                detection_quality=round(det_quality, 3),
                track_state=t_state,
                position_uncertainty_px=round(float(pos_unc), 2),
                is_reliable=bool(geom_ok and head_ok),
                uncertainty_reason=reason,
            )

        return results

    def estimate_poses(self, detections: List[MarkerDetection]) -> List[MarkerPose]:
        """
        Estimate 6-DoF pose for each detected marker using cv2.solvePnP().

        Returns an empty list if camera calibration or physical marker size is
        unavailable, rather than fabricating uncalibrated metric distances.
        """
        if not self.has_calibration or not detections:
            return []

        assert self.calibration is not None
        obj_pts = self.build_marker_object_points(self.marker_size_m)
        poses: List[MarkerPose] = []

        for det in detections:
            img_pts = det.corners.reshape((4, 2)).astype(np.float32)
            ok, rvec, tvec = cv2.solvePnP(
                obj_pts,
                img_pts,
                self.calibration.camera_matrix,
                self.calibration.dist_coeffs,
                flags=cv2.SOLVEPNP_IPPE_SQUARE,
            )
            if not ok:
                ok, rvec, tvec = cv2.solvePnP(
                    obj_pts,
                    img_pts,
                    self.calibration.camera_matrix,
                    self.calibration.dist_coeffs,
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )
            if not ok:
                continue

            rot_mat, _ = cv2.Rodrigues(rvec)
            euler = _rotation_matrix_to_euler_deg(rot_mat)
            tx, ty, tz = (float(tvec[0, 0]), float(tvec[1, 0]), float(tvec[2, 0]))
            dist_m = float(np.linalg.norm(tvec))

            poses.append(
                MarkerPose(
                    marker_id=det.marker_id,
                    rvec=rvec,
                    tvec=tvec,
                    position_m=(tx, ty, tz),
                    distance_m=dist_m,
                    euler_deg=euler,
                )
            )

        return poses

    def draw_poses(
        self,
        frame: np.ndarray,
        poses: List[MarkerPose],
        detections: Optional[List[MarkerDetection]] = None,
    ) -> np.ndarray:
        """Draw 3D X/Y/Z coordinate axes and metric pose info on the image."""
        out = frame.copy()
        if not self.has_calibration:
            cv2.putText(
                out,
                "3D Pose: Uncalibrated (Run Camera Calibration first)",
                (14, out.shape[0] - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 180, 255),
                2,
                cv2.LINE_AA,
            )
            return out

        assert self.calibration is not None
        axis_len = self.marker_size_m * 0.65
        center_map = {d.marker_id: d.center for d in detections} if detections else {}

        for pose in poses:
            cv2.drawFrameAxes(
                out,
                self.calibration.camera_matrix,
                self.calibration.dist_coeffs,
                pose.rvec,
                pose.tvec,
                axis_len,
                2,
            )
            if pose.marker_id in center_map:
                cx, cy = center_map[pose.marker_id]
                px_m, py_m, pz_m = pose.position_m
                info = (
                    f"Cam:({px_m:+.2f},{py_m:+.2f},{pz_m:.2f})m  "
                    f"D={pose.distance_m:.2f}m  Yaw={pose.euler_deg[2]:.0f}deg"
                )
                pos = (max(10, int(cx) - 85), min(out.shape[0] - 12, int(cy) + 28))
                cv2.putText(out, info, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(out, info, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 220, 80), 1, cv2.LINE_AA)

        return out


def run_pose_demo(camera_index: int = config.CAMERA_INDEX) -> None:
    """Standalone live webcam 3D pose estimation viewer."""
    detector = VehicleMarkerDetector()
    estimator = PoseEstimator()

    if not estimator.has_calibration:
        print(
            "\n[WARNING] No valid camera calibration found at "
            f"{config.CALIBRATION_FILE}.\n"
            "Run Camera Calibration (Menu Option 3) to enable metric 3D pose estimation.\n"
            "Showing uncalibrated marker detection preview (no fake 3D distances will be reported)."
        )

    cap = open_webcam(camera_index=camera_index)
    print("3D Pose Estimator started. Press [Q] or [ESC] to quit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            det_res = detector.detect_detailed(frame)
            poses = estimator.estimate_poses(det_res.detections)
            vis = estimator.draw_poses(det_res.annotated_frame, poses, det_res.detections)

            hdr = (
                f"Calibrated: YES (marker={estimator.marker_size_m*100:.1f}cm) | Poses: {len(poses)}"
                if estimator.has_calibration
                else "Calibrated: NO | Metric 3D pose disabled"
            )
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 38), (15, 20, 30), -1)
            cv2.putText(vis, hdr, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 230, 255), 2, cv2.LINE_AA)
            cv2.imshow("ArUco 3D Pose Estimation (Press 'q' to quit)", vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_pose_demo()
