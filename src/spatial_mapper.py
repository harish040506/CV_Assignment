"""
Perspective Transformation & Spatial Mapping Module.

Estimates and validates a planar homography between camera image coordinates
and the 2D parking facility coordinate system using configured reference points
or 4 designated corner reference ArUco markers, generates bird's-eye views,
and transforms coordinates cleanly between camera, BEV, and facility spaces.
"""

from dataclasses import dataclass
from datetime import datetime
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
from src.marker_detector import MarkerDetection, VehicleMarkerDetector, compute_marker_heading_2d_deg, open_webcam

# Asphalt surface corners in the 2D simulator (TL, TR, BR, BL)
FACILITY_BOUNDS = (32.0, 108.0, 820.0, 688.0)  # (x_min, y_min, x_max, y_max)
FACILITY_CORNERS: List[Tuple[float, float]] = [
    (32.0, 108.0),
    (820.0, 108.0),
    (820.0, 688.0),
    (32.0, 688.0),
]

BEV_WIDTH = 440
BEV_HEIGHT = 320
BEV_CORNERS: List[Tuple[float, float]] = [
    (0.0, 0.0),
    (float(BEV_WIDTH), 0.0),
    (float(BEV_WIDTH), float(BEV_HEIGHT)),
    (0.0, float(BEV_HEIGHT)),
]


@dataclass
class HomographyValidation:
    """Validation result for an estimated homography matrix."""

    is_valid: bool
    reprojection_error_px: float
    condition_number: float
    message: str


class SpatialMapper:
    """Handles camera-to-facility/AOI and camera-to-bird's-eye-view perspective mapping."""

    def __init__(
        self,
        auto_load: bool = True,
        config_path: Path = config.SPATIAL_CONFIG_FILE,
        target_corners: Optional[Sequence[Tuple[float, float]]] = None,
        target_bounds: Optional[Tuple[float, float, float, float]] = None,
        target_space: Optional[str] = None,
        expected_aoi_dims: Optional[Tuple[int, int]] = None,
        expected_source_dims: Optional[Tuple[int, int]] = None,
        expected_camera_res: Optional[Tuple[int, int]] = None,
    ) -> None:
        self.config_path = config_path
        self.target_corners: List[Tuple[float, float]] = (
            [(float(p[0]), float(p[1])) for p in target_corners]
            if target_corners is not None
            else list(FACILITY_CORNERS)
        )
        self.target_bounds: Tuple[float, float, float, float] = (
            tuple(float(v) for v in target_bounds)  # type: ignore[assignment]
            if target_bounds is not None
            else (
                FACILITY_BOUNDS
                if target_corners is None
                else (
                    min(p[0] for p in self.target_corners),
                    min(p[1] for p in self.target_corners),
                    max(p[0] for p in self.target_corners),
                    max(p[1] for p in self.target_corners),
                )
            )
        )
        self.target_space: str = target_space or ("aerial_aoi" if target_corners is not None else "classic")
        self.expected_aoi_dims: Optional[Tuple[int, int]] = expected_aoi_dims
        self.expected_source_dims: Optional[Tuple[int, int]] = expected_source_dims
        self.expected_camera_res: Optional[Tuple[int, int]] = expected_camera_res

        self.calibration_version: int = config.CALIBRATION_VERSION
        self.camera_resolution: Optional[Tuple[int, int]] = expected_camera_res
        self.source_image_dimensions: Optional[Tuple[int, int]] = expected_source_dims
        self.aoi_dimensions: Optional[Tuple[int, int]] = expected_aoi_dims
        self.updated_at: Optional[str] = None

        self.camera_points: Optional[np.ndarray] = None
        self.facility_points: Optional[np.ndarray] = None
        self.homography_cam_to_fac: Optional[np.ndarray] = None
        self.homography_fac_to_cam: Optional[np.ndarray] = None
        self.homography_cam_to_bev: Optional[np.ndarray] = None
        self.validation: HomographyValidation = HomographyValidation(
            is_valid=False,
            reprojection_error_px=float("inf"),
            condition_number=float("inf"),
            message="Homography not configured",
        )
        self.pixels_per_meter: Optional[float] = None

        if auto_load:
            self.load()

    def invalidate(self, reason: str = "Calibration invalidated") -> None:
        self.camera_points = None
        self.facility_points = None
        self.homography_cam_to_fac = None
        self.homography_fac_to_cam = None
        self.homography_cam_to_bev = None
        self.validation = HomographyValidation(False, float("inf"), float("inf"), reason)

    def validate_context(
        self,
        camera_resolution: Optional[Tuple[int, int]] = None,
        aoi_dimensions: Optional[Tuple[int, int]] = None,
        source_image_dimensions: Optional[Tuple[int, int]] = None,
    ) -> bool:
        """Invalidate calibration cleanly if live camera resolution or AOI dimensions drift."""
        if not self.has_valid_homography:
            return False
        if (
            camera_resolution is not None
            and self.camera_resolution is not None
            and tuple(camera_resolution) != tuple(self.camera_resolution)
        ):
            self.invalidate(
                f"Invalidated: camera resolution changed {self.camera_resolution}->{tuple(camera_resolution)}"
            )
            return False
        if (
            aoi_dimensions is not None
            and self.aoi_dimensions is not None
            and tuple(aoi_dimensions) != tuple(self.aoi_dimensions)
        ):
            self.invalidate(
                f"Invalidated: AOI dimensions changed {self.aoi_dimensions}->{tuple(aoi_dimensions)}"
            )
            return False
        if (
            source_image_dimensions is not None
            and self.source_image_dimensions is not None
            and tuple(source_image_dimensions) != tuple(self.source_image_dimensions)
        ):
            self.invalidate(
                f"Invalidated: source dims changed {self.source_image_dimensions}->{tuple(source_image_dimensions)}"
            )
            return False
        return True

    @property
    def has_valid_homography(self) -> bool:
        return (
            self.validation.is_valid
            and self.homography_cam_to_fac is not None
            and self.homography_cam_to_bev is not None
        )

    @staticmethod
    def _has_collinear_triplet(pts: np.ndarray) -> bool:
        """Check whether any 3 of 4 points are nearly collinear."""
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                for k in range(j + 1, len(pts)):
                    x1, y1 = pts[i]
                    x2, y2 = pts[j]
                    x3, y3 = pts[k]
                    area2 = abs(x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
                    if area2 < 200.0:
                        return True
        return False

    def estimate_from_points(
        self,
        camera_points: Sequence[Tuple[float, float]],
        facility_points: Optional[Sequence[Tuple[float, float]]] = None,
        facility_physical_width_m: Optional[float] = None,
        camera_resolution: Optional[Tuple[int, int]] = None,
        aoi_dimensions: Optional[Tuple[int, int]] = None,
        source_image_dimensions: Optional[Tuple[int, int]] = None,
    ) -> HomographyValidation:
        """Estimate and validate camera-to-facility/AOI and camera-to-BEV homographies."""
        dst_ref = facility_points if facility_points is not None else self.target_corners
        if len(camera_points) < 4 or len(dst_ref) < 4:
            self.invalidate("At least 4 reference points required")
            return self.validation

        src = np.asarray(camera_points, dtype=np.float32).reshape(-1, 2)
        dst_fac = np.asarray(dst_ref, dtype=np.float32).reshape(-1, 2)
        if src.shape[0] != dst_fac.shape[0]:
            self.invalidate("Point count mismatch between camera and target")
            return self.validation

        if self._has_collinear_triplet(src[:4]) or self._has_collinear_triplet(dst_fac[:4]):
            self.invalidate("Reference points are collinear or degenerate")
            return self.validation

        h_fac, _mask = cv2.findHomography(src, dst_fac, cv2.RANSAC, 5.0)
        if h_fac is None or not np.all(np.isfinite(h_fac)):
            self.invalidate("cv2.findHomography failed to converge")
            return self.validation

        det = float(np.linalg.det(h_fac))
        cond = float(np.linalg.cond(h_fac))
        if abs(det) < 1e-8 or cond > 1e6:
            self.validation = HomographyValidation(
                False, float("inf"), cond, f"Unreliable homography (det={det:.2e}, cond={cond:.1e})"
            )
            self.homography_cam_to_fac = None
            self.homography_fac_to_cam = None
            self.homography_cam_to_bev = None
            return self.validation

        # Compute forward reprojection error in target space
        projected = cv2.perspectiveTransform(src.reshape(-1, 1, 2), h_fac).reshape(-1, 2)
        reproj_err = float(np.mean(np.linalg.norm(projected - dst_fac, axis=1)))
        if not np.isfinite(reproj_err) or reproj_err > config.SPATIAL_MAX_REPROJ_ERR_PX:
            self.validation = HomographyValidation(
                False, reproj_err, cond, f"High homography error ({reproj_err:.2f} px)"
            )
            self.homography_cam_to_fac = None
            self.homography_fac_to_cam = None
            self.homography_cam_to_bev = None
            return self.validation

        h_bev, _ = cv2.findHomography(src[:4], np.asarray(BEV_CORNERS, dtype=np.float32), 0)
        if h_bev is None:
            self.invalidate("Failed to compute bird's-eye view homography")
            return self.validation

        try:
            h_inv = np.linalg.inv(h_fac)
        except np.linalg.LinAlgError:
            self.invalidate("Homography matrix is singular")
            return self.validation

        self.camera_points = src
        self.facility_points = dst_fac
        self.homography_cam_to_fac = h_fac
        self.homography_fac_to_cam = h_inv
        self.homography_cam_to_bev = h_bev
        self.calibration_version = config.CALIBRATION_VERSION
        if camera_resolution is not None:
            self.camera_resolution = (int(camera_resolution[0]), int(camera_resolution[1]))
        if aoi_dimensions is not None:
            self.aoi_dimensions = (int(aoi_dimensions[0]), int(aoi_dimensions[1]))
        elif self.expected_aoi_dims is not None:
            self.aoi_dimensions = self.expected_aoi_dims
        if source_image_dimensions is not None:
            self.source_image_dimensions = (int(source_image_dimensions[0]), int(source_image_dimensions[1]))
        elif self.expected_source_dims is not None:
            self.source_image_dimensions = self.expected_source_dims
        self.updated_at = datetime.now().isoformat(timespec="seconds")

        if facility_physical_width_m and facility_physical_width_m > 0:
            fac_width_px = max(1.0, self.target_bounds[2] - self.target_bounds[0])
            self.pixels_per_meter = fac_width_px / float(facility_physical_width_m)

        self.validation = HomographyValidation(
            True,
            reproj_err,
            cond,
            f"Valid homography (err={reproj_err:.2f}px)",
        )
        return self.validation

    def estimate_from_reference_markers(
        self,
        detections: List[MarkerDetection],
        ref_ids: Sequence[int] = config.REFERENCE_MARKER_IDS,
        camera_resolution: Optional[Tuple[int, int]] = None,
    ) -> Optional[HomographyValidation]:
        """
        Estimate homography automatically when all 4 designated reference anchor
        markers (default IDs 40, 41, 42, 43 for TL, TR, BR, BL) are visible.
        """
        det_map: Dict[int, MarkerDetection] = {d.marker_id: d for d in detections}
        if not all(rid in det_map for rid in ref_ids):
            return None
        cam_pts = [det_map[rid].center for rid in ref_ids[:4]]
        return self.estimate_from_points(
            cam_pts,
            self.target_corners,
            camera_resolution=camera_resolution,
            aoi_dimensions=self.expected_aoi_dims,
            source_image_dimensions=self.expected_source_dims,
        )

    def camera_to_facility(
        self, point_xy: Tuple[float, float], require_inside: bool = False
    ) -> Optional[Tuple[float, float]]:
        """Map a camera pixel coordinate (x, y) into facility/AOI coordinates."""
        if not self.has_valid_homography or self.homography_cam_to_fac is None:
            return None
        src = np.array([[[float(point_xy[0]), float(point_xy[1])]]], dtype=np.float32)
        dst = cv2.perspectiveTransform(src, self.homography_cam_to_fac)[0, 0]
        fx, fy = float(dst[0]), float(dst[1])
        if not (np.isfinite(fx) and np.isfinite(fy)):
            return None
        if require_inside:
            x0, y0, x1, y1 = self.target_bounds
            if not (x0 <= fx <= x1 and y0 <= fy <= y1):
                return None
        return (fx, fy)

    def camera_corners_to_facility(self, corners_4x2: np.ndarray) -> Optional[np.ndarray]:
        """Transform 4 marker corners (4, 2) from camera pixels into facility/AOI space."""
        if not self.has_valid_homography or self.homography_cam_to_fac is None:
            return None
        src = np.asarray(corners_4x2, dtype=np.float32).reshape(-1, 1, 2)
        dst = cv2.perspectiveTransform(src, self.homography_cam_to_fac).reshape(-1, 2)
        if not np.all(np.isfinite(dst)):
            return None
        return dst

    def camera_heading_to_facility_deg(self, corners_4x2: np.ndarray) -> Optional[float]:
        """Compute perspective-corrected vehicle heading in facility/AOI space from marker corners."""
        aoi_corners = self.camera_corners_to_facility(corners_4x2)
        if aoi_corners is None or aoi_corners.shape[0] < 4:
            return None
        ang, ok = compute_marker_heading_2d_deg(aoi_corners)
        return ang if ok else None

    def facility_to_camera(
        self, points_xy: Sequence[Tuple[float, float]]
    ) -> Optional[np.ndarray]:
        """Project facility coordinates back into camera image pixel coordinates."""
        if not self.has_valid_homography or self.homography_fac_to_cam is None:
            return None
        src = np.asarray(points_xy, dtype=np.float32).reshape(-1, 1, 2)
        dst = cv2.perspectiveTransform(src, self.homography_fac_to_cam).reshape(-1, 2)
        return dst

    def generate_birds_eye_view(
        self,
        frame: np.ndarray,
        output_size: Tuple[int, int] = (BEV_WIDTH, BEV_HEIGHT),
    ) -> Tuple[np.ndarray, bool]:
        """
        Warp the camera frame into a perspective-corrected bird's-eye view.

        Returns (bev_image, is_valid). If homography is unavailable, returns an
        informative status canvas with is_valid=False.
        """
        w, h = output_size
        if not self.has_valid_homography or self.homography_cam_to_bev is None:
            canvas = np.full((h, w, 3), fill_value=(19, 28, 46), dtype=np.uint8)
            cv2.rectangle(canvas, (4, 4), (w - 5, h - 5), (56, 75, 108), 1)
            cv2.putText(
                canvas,
                "Bird's-Eye View Unavailable",
                (22, h // 2 - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (0, 180, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                self.validation.message[:46],
                (22, h // 2 + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (170, 185, 205),
                1,
                cv2.LINE_AA,
            )
            return canvas, False

        scale_x = w / float(BEV_WIDTH)
        scale_y = h / float(BEV_HEIGHT)
        scale_mat = np.diag([scale_x, scale_y, 1.0]).astype(np.float64)
        warp_mat = scale_mat @ self.homography_cam_to_bev
        bev = cv2.warpPerspective(frame, warp_mat, (w, h))
        return bev, True

    def save(self, path: Optional[Path] = None) -> Path:
        """Persist reference points, resolution/AOI metadata, and homography validation."""
        target = path or self.config_path
        if not self.has_valid_homography or self.camera_points is None or self.facility_points is None:
            raise RuntimeError("Cannot save: homography is not valid.")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "calibration_version": int(self.calibration_version),
            "target_space": self.target_space,
            "updated_at": self.updated_at or datetime.now().isoformat(timespec="seconds"),
            "camera_resolution": list(self.camera_resolution) if self.camera_resolution else None,
            "source_image_dimensions": (
                list(self.source_image_dimensions) if self.source_image_dimensions else None
            ),
            "aoi_dimensions": list(self.aoi_dimensions) if self.aoi_dimensions else None,
            "reprojection_error_px": float(self.validation.reprojection_error_px),
            "condition_number": float(self.validation.condition_number),
            "camera_points": self.camera_points.tolist(),
            "facility_points": self.facility_points.tolist(),
            "pixels_per_meter": self.pixels_per_meter,
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    def load(self, path: Optional[Path] = None) -> bool:
        """Load saved reference points, validate version/context, and recompute homography."""
        target = path or self.config_path
        if not target.exists():
            return False
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            ver = int(data.get("calibration_version", 1))
            if ver != config.CALIBRATION_VERSION:
                self.invalidate(f"Incompatible calibration version {ver}")
                return False

            saved_aoi = tuple(int(v) for v in data["aoi_dimensions"]) if data.get("aoi_dimensions") else None
            saved_src = (
                tuple(int(v) for v in data["source_image_dimensions"])
                if data.get("source_image_dimensions")
                else None
            )
            saved_cam = tuple(int(v) for v in data["camera_resolution"]) if data.get("camera_resolution") else None

            if self.expected_aoi_dims is not None and saved_aoi != tuple(self.expected_aoi_dims):
                self.invalidate(f"Stale calibration: AOI changed {saved_aoi} -> {self.expected_aoi_dims}")
                return False
            if self.expected_source_dims is not None and saved_src is not None and saved_src != tuple(self.expected_source_dims):
                self.invalidate(f"Stale calibration: source image changed {saved_src} -> {self.expected_source_dims}")
                return False
            if self.expected_camera_res is not None and saved_cam is not None and saved_cam != tuple(self.expected_camera_res):
                self.invalidate(f"Stale calibration: camera res changed {saved_cam} -> {self.expected_camera_res}")
                return False

            cam_pts = [tuple(p) for p in data["camera_points"]]
            fac_pts = [tuple(p) for p in data["facility_points"]]
            ppm = data.get("pixels_per_meter")
            val = self.estimate_from_points(
                cam_pts,
                fac_pts,
                camera_resolution=saved_cam,
                aoi_dimensions=saved_aoi,
                source_image_dimensions=saved_src,
            )
            self.pixels_per_meter = float(ppm) if ppm is not None else None
            self.updated_at = data.get("updated_at")
            return val.is_valid
        except Exception as exc:
            self.invalidate(f"Corrupt or malformed calibration file: {exc}")
            return False


def run_interactive_homography_setup(
    camera_index: int = config.CAMERA_INDEX,
    mapper: Optional[SpatialMapper] = None,
) -> Optional[SpatialMapper]:
    """
    Allow the user to configure the 4-point perspective mapping either by:
    - Clicking 4 corners (TL, TR, BR, BL) on the webcam frame, or
    - Pressing [A] to auto-lock onto visible reference markers (IDs 40,41,42,43).
    """
    spatial = mapper or SpatialMapper(auto_load=False)
    detector = VehicleMarkerDetector()
    clicked_pts: List[Tuple[float, float]] = []

    win_name = "Spatial Mapping Setup (Click TL, TR, BR, BL)"

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(clicked_pts) < 4:
            clicked_pts.append((float(x), float(y)))

    cap = open_webcam(camera_index=camera_index)
    cv2.namedWindow(win_name)
    cv2.setMouseCallback(win_name, on_mouse)

    print("\n--- Spatial Homography Calibration ---")
    print("Click 4 corners in order: Top-Left, Top-Right, Bottom-Right, Bottom-Left.")
    print("Or hold anchor markers 40, 41, 42, 43 and press [A]. Press [R] reset, [S] save, [Q] quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            det_res = detector.detect_detailed(frame)
            vis = det_res.annotated_frame.copy()

            for idx, pt in enumerate(clicked_pts):
                cv2.circle(vis, (int(pt[0]), int(pt[1])), 6, (0, 255, 255), -1)
                cv2.putText(
                    vis,
                    f"P{idx+1}",
                    (int(pt[0]) + 8, int(pt[1]) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                )

            if len(clicked_pts) == 4 and not spatial.has_valid_homography:
                spatial.estimate_from_points(clicked_pts, FACILITY_CORNERS)

            cv2.rectangle(vis, (0, 0), (vis.shape[1], 62), (15, 20, 30), -1)
            cv2.putText(
                vis,
                f"Points: {len(clicked_pts)}/4  |  {spatial.validation.message}",
                (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (0, 230, 140) if spatial.has_valid_homography else (0, 180, 255),
                2,
            )
            cv2.putText(
                vis,
                "[Click 4 corners]  [A] Auto Markers 40-43  [R] Reset  [S] Save & Exit  [Q] Cancel",
                (12, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (200, 220, 240),
                1,
            )
            cv2.imshow(win_name, vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return None
            elif key == ord("r"):
                clicked_pts.clear()
                spatial = SpatialMapper(auto_load=False)
            elif key == ord("a"):
                val = spatial.estimate_from_reference_markers(det_res.detections)
                if val is not None and val.is_valid:
                    print(f"[SPATIAL] Auto-homography succeeded: {val.message}")
                else:
                    print("[SPATIAL] Need all 4 anchor markers (40, 41, 42, 43) visible.")
            elif key == ord("s"):
                if spatial.has_valid_homography:
                    saved = spatial.save()
                    print(f"[SPATIAL] Saved homography configuration to {saved}")
                    return spatial
                print("[SPATIAL] Valid homography not ready yet.")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return None


def build_aerial_aoi_corners(aoi_w: int, aoi_h: int) -> List[Tuple[float, float]]:
    """Canonical TL, TR, BR, BL corners in extracted aerial AOI image coordinates."""
    return [
        (0.0, 0.0),
        (float(aoi_w), 0.0),
        (float(aoi_w), float(aoi_h)),
        (0.0, float(aoi_h)),
    ]
