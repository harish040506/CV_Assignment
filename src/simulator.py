"""
2D Virtual Parking Digital Twin & Integrated Computer Vision Simulator.

Connects the full classical Computer Vision pipeline:
  Webcam -> Preprocessing -> ArUco Detection -> Calibration & 3D Pose ->
  Homography Spatial Mapping -> Optical Flow & MOG2 Background Subtraction ->
  Kalman Multi-Marker Tracking -> ROI Occupancy Detection ->
  NetworkX Congestion-Aware Allocation, Traffic Signals & Collision Avoidance.
"""

from dataclasses import dataclass, field
import math
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pygame

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.marker_detector import (
    PREPROCESS_MODES,
    MarkerDetection,
    PreprocessConfig,
    VehicleMarkerDetector,
    open_webcam,
)
from src.motion_analyzer import MotionAnalysisResult, MotionAnalyzer
from src.occupancy_detector import OccupancyDetector, OccupancyObservation, SlotROI
from src.parking_manager import (
    ALL_SCENARIOS,
    ParkingManager,
    ParkingSlot,
    Vehicle,
)
from src.path_planner import ROAD_SEGMENT_GEOMETRY
from src.pose_estimator import MarkerPose, PoseEstimator
from src.spatial_mapper import SpatialMapper
from src.traffic_signal import SIGNAL_GREEN, SIGNAL_YELLOW
from src.vehicle_marker_manager import is_valid_vehicle_id
from src.vehicle_tracker import TrackedVehicle, VehicleTracker

# Dark Navy / Charcoal Theme Palette
COLOR_APP_BG = (11, 17, 32)
COLOR_HEADER_BG = (13, 21, 38)
COLOR_CARD_BG = (19, 28, 46)
COLOR_CARD_ELEVATED = (26, 37, 59)
COLOR_BORDER = (38, 52, 77)
COLOR_BORDER_LIGHT = (56, 75, 108)

COLOR_ASPHALT = (24, 33, 49)
COLOR_ROAD = (35, 46, 66)
COLOR_ROAD_EDGE = (58, 74, 102)
COLOR_LANE_MARK = (148, 163, 184)

COLOR_TEXT = (241, 245, 249)
COLOR_TEXT_SEC = (148, 163, 184)
COLOR_TEXT_MUTED = (100, 116, 139)

COLOR_ACCENT = (56, 189, 248)
COLOR_ACCENT_DIM = (22, 62, 92)
COLOR_GREEN = (34, 197, 94)
COLOR_GREEN_BG = (15, 45, 37)
COLOR_AMBER = (245, 158, 11)
COLOR_AMBER_BG = (47, 36, 17)
COLOR_RED = (239, 68, 68)
COLOR_RED_BG = (49, 23, 32)


@dataclass
class CVFrameOutput:
    """Snapshot produced by one iteration of the full Computer Vision pipeline."""

    original_frame: Optional[np.ndarray] = None
    processed_gray: Optional[np.ndarray] = None
    cv_composite_frame: Optional[np.ndarray] = None
    flow_vis_frame: Optional[np.ndarray] = None
    fg_mask_frame: Optional[np.ndarray] = None
    bev_frame: Optional[np.ndarray] = None
    bev_valid: bool = False
    detections: List[MarkerDetection] = field(default_factory=list)
    detected_ids: List[int] = field(default_factory=list)
    poses: List[MarkerPose] = field(default_factory=list)
    tracks: Dict[int, TrackedVehicle] = field(default_factory=dict)
    occupancy: Dict[str, OccupancyObservation] = field(default_factory=dict)
    flow_magnitude_px: float = 0.0
    fg_regions_count: int = 0
    frame_seq: int = 0
    is_active: bool = False
    is_warming_up: bool = True
    status_text: str = "Starting webcam..."
    preprocess_mode: str = config.PREPROCESS_DEFAULT_MODE
    has_calibration: bool = False
    has_homography: bool = False
    cv_fps: float = 0.0
    timings_ms: Dict[str, float] = field(default_factory=dict)
    camera_resolution: Optional[Tuple[int, int]] = None
    aoi_dimensions: Optional[Tuple[int, int]] = None
    spatial_error_px: float = float("inf")
    calibration_message: str = "Calibration required"
    removed_tracks: Dict[int, TrackedVehicle] = field(default_factory=dict)
    infra_detections: Dict[int, MarkerDetection] = field(default_factory=dict)


class WebcamFeed:
    """Background webcam reader executing the full classical CV pipeline."""

    def __init__(
        self,
        camera_index: int = config.CAMERA_INDEX,
        capture_factory=None,
        spatial_mapper: Optional[SpatialMapper] = None,
        slot_rois: Optional[Sequence[SlotROI]] = None,
        aoi_dimensions: Optional[Tuple[int, int]] = None,
        source_dimensions: Optional[Tuple[int, int]] = None,
        entrance_pos: Optional[Tuple[float, float]] = None,
        exit_pos: Optional[Tuple[float, float]] = None,
        auto_save_calibration: bool = True,
    ) -> None:
        self.camera_index = camera_index
        self._capture_factory = capture_factory
        self._spatial_override = spatial_mapper
        self._slot_rois_override = list(slot_rois) if slot_rois is not None else None
        self._aoi_dimensions = aoi_dimensions
        self._source_dimensions = source_dimensions
        self._entrance_pos = entrance_pos
        self._exit_pos = exit_pos
        self._auto_save_calibration = bool(auto_save_calibration)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._reset_cv_event = threading.Event()
        self._reload_spatial_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._mode_idx = PREPROCESS_MODES.index(config.PREPROCESS_DEFAULT_MODE)
        self._prep_config = PreprocessConfig(mode=PREPROCESS_MODES[self._mode_idx])
        self._latest = CVFrameOutput()

    def reload_spatial_mapper(self, spatial_mapper: Optional[SpatialMapper] = None) -> None:
        with self._lock:
            if spatial_mapper is not None:
                self._spatial_override = spatial_mapper
            self._reload_spatial_event.set()

    def cycle_preprocess_mode(self) -> str:
        with self._lock:
            self._mode_idx = (self._mode_idx + 1) % len(PREPROCESS_MODES)
            self._prep_config.mode = PREPROCESS_MODES[self._mode_idx]
            return self._prep_config.mode

    def request_reset(self) -> None:
        self._reset_cv_event.set()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        cap = None
        try:
            detector = VehicleMarkerDetector(preprocess_config=self._prep_config)
            pose_estimator = PoseEstimator(auto_load=True)
            spatial_mapper = (
                self._spatial_override
                if self._spatial_override is not None
                else SpatialMapper(auto_load=True)
            )
            motion_analyzer = MotionAnalyzer()
            tracker = VehicleTracker(
                entrance_pos=self._entrance_pos,
                exit_pos=self._exit_pos,
                pose_estimator=pose_estimator,
            )
            occupancy_detector = OccupancyDetector(slot_rois=self._slot_rois_override)

            cap = (
                self._capture_factory()
                if self._capture_factory is not None
                else open_webcam(camera_index=self.camera_index)
            )
            warmup_end = (
                time.monotonic()
                if self._capture_factory is not None
                else time.monotonic() + config.CAMERA_WARMUP_SECONDS
            )
            prev_t = time.perf_counter()

            with self._lock:
                self._latest.is_active = True
                self._latest.is_warming_up = True
                self._latest.status_text = "WARMING UP"
                self._latest.has_calibration = pose_estimator.has_calibration
                self._latest.has_homography = spatial_mapper.has_valid_homography

            while not self._stop_event.is_set():
                if self._reset_cv_event.is_set():
                    detector.reset_stability()
                    motion_analyzer.reset()
                    tracker.reset()
                    occupancy_detector.reset()
                    self._reset_cv_event.clear()

                if self._reload_spatial_event.is_set():
                    with self._lock:
                        if self._spatial_override is not None:
                            spatial_mapper = self._spatial_override
                        else:
                            spatial_mapper.load()
                    occupancy_detector.reset()
                    self._reload_spatial_event.clear()

                ret, frame = cap.read()
                if not ret or frame is None:
                    with self._lock:
                        self._latest.status_text = "Waiting for frame..."
                    continue

                cam_res = (int(frame.shape[1]), int(frame.shape[0]))
                if spatial_mapper.has_valid_homography:
                    spatial_mapper.validate_context(
                        camera_resolution=cam_res,
                        aoi_dimensions=self._aoi_dimensions,
                        source_image_dimensions=self._source_dimensions,
                    )

                now_t = time.perf_counter()
                dt = max(1e-3, now_t - prev_t)
                prev_t = now_t
                warming = time.monotonic() < warmup_end

                with self._lock:
                    curr_cfg = PreprocessConfig(mode=self._prep_config.mode)

                if warming:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    snapshot = CVFrameOutput(
                        original_frame=frame.copy(),
                        processed_gray=gray,
                        cv_composite_frame=frame.copy(),
                        frame_seq=self._latest.frame_seq + 1,
                        is_active=True,
                        is_warming_up=True,
                        status_text="WARMING UP",
                        preprocess_mode=curr_cfg.mode,
                        has_calibration=pose_estimator.has_calibration,
                        has_homography=spatial_mapper.has_valid_homography,
                        cv_fps=1.0 / dt,
                    )
                else:
                    det_res = detector.detect_detailed(frame, curr_cfg)

                    t_p0 = time.perf_counter()
                    poses = pose_estimator.estimate_poses(det_res.detections)
                    t_p1 = time.perf_counter()

                    if not spatial_mapper.has_valid_homography:
                        val = spatial_mapper.estimate_from_reference_markers(
                            det_res.detections,
                            camera_resolution=cam_res,
                        )
                        if val is not None and val.is_valid and self._auto_save_calibration:
                            try:
                                spatial_mapper.save()
                            except OSError:
                                pass

                    motion_res: MotionAnalysisResult = motion_analyzer.analyze(
                        frame, det_res.detections
                    )

                    t_t0 = time.perf_counter()
                    tracks = tracker.update(
                        det_res.detections, dt=dt, spatial_mapper=spatial_mapper
                    )
                    t_t1 = time.perf_counter()

                    t_o0 = time.perf_counter()
                    next_seq = self._latest.frame_seq + 1
                    occupancy = occupancy_detector.analyze_frame(
                        frame,
                        det_res.detections,
                        spatial_mapper=spatial_mapper,
                        foreground_mask=motion_res.foreground_mask,
                        frame_seq=next_seq,
                    )
                    t_o1 = time.perf_counter()

                    vis = pose_estimator.draw_poses(
                        det_res.annotated_frame, poses, det_res.detections
                    )
                    vis = tracker.draw_tracks(vis)
                    vis = occupancy_detector.draw_occupancy_overlay(
                        vis, occupancy, spatial_mapper=spatial_mapper
                    )
                    bev_img, bev_valid = spatial_mapper.generate_birds_eye_view(frame)

                    timings = {
                        "preprocess_ms": det_res.preprocess_ms,
                        "detect_ms": det_res.detect_ms,
                        "pose_ms": (t_p1 - t_p0) * 1000.0,
                        "motion_ms": motion_res.elapsed_ms,
                        "track_ms": (t_t1 - t_t0) * 1000.0,
                        "occ_ms": (t_o1 - t_o0) * 1000.0,
                        "total_ms": (time.perf_counter() - now_t) * 1000.0,
                    }

                    snapshot = CVFrameOutput(
                        original_frame=frame.copy(),
                        processed_gray=det_res.processed_gray,
                        cv_composite_frame=vis,
                        flow_vis_frame=motion_res.flow_vis,
                        fg_mask_frame=motion_res.foreground_mask,
                        bev_frame=bev_img,
                        bev_valid=bev_valid,
                        detections=det_res.detections,
                        detected_ids=det_res.detected_ids,
                        poses=poses,
                        tracks=dict(tracks),
                        occupancy=occupancy,
                        flow_magnitude_px=motion_res.mean_magnitude_px,
                        fg_regions_count=len(motion_res.moving_regions),
                        frame_seq=next_seq,
                        is_active=True,
                        is_warming_up=False,
                        status_text="LIVE",
                        preprocess_mode=curr_cfg.mode,
                        has_calibration=pose_estimator.has_calibration,
                        has_homography=spatial_mapper.has_valid_homography,
                        cv_fps=1.0 / dt,
                        timings_ms=timings,
                        camera_resolution=cam_res,
                        aoi_dimensions=self._aoi_dimensions or spatial_mapper.aoi_dimensions,
                        spatial_error_px=spatial_mapper.validation.reprojection_error_px,
                        calibration_message=spatial_mapper.validation.message,
                        removed_tracks=dict(tracker.removed_tracks),
                        infra_detections=dict(tracker.infrastructure_detections),
                    )

                with self._lock:
                    self._latest = snapshot
        except Exception as exc:
            with self._lock:
                self._latest.is_active = False
                self._latest.is_warming_up = False
                self._latest.status_text = f"Camera error: {exc}"
        finally:
            if cap is not None:
                cap.release()

    def get_latest_snapshot(self) -> CVFrameOutput:
        with self._lock:
            snap = self._latest
            return CVFrameOutput(
                original_frame=None if snap.original_frame is None else snap.original_frame.copy(),
                processed_gray=None if snap.processed_gray is None else snap.processed_gray.copy(),
                cv_composite_frame=None if snap.cv_composite_frame is None else snap.cv_composite_frame.copy(),
                flow_vis_frame=None if snap.flow_vis_frame is None else snap.flow_vis_frame.copy(),
                fg_mask_frame=None if snap.fg_mask_frame is None else snap.fg_mask_frame.copy(),
                bev_frame=None if snap.bev_frame is None else snap.bev_frame.copy(),
                bev_valid=snap.bev_valid,
                detections=list(snap.detections),
                detected_ids=list(snap.detected_ids),
                poses=list(snap.poses),
                tracks=dict(snap.tracks),
                occupancy=dict(snap.occupancy),
                flow_magnitude_px=snap.flow_magnitude_px,
                fg_regions_count=snap.fg_regions_count,
                frame_seq=snap.frame_seq,
                is_active=snap.is_active,
                is_warming_up=snap.is_warming_up,
                status_text=snap.status_text,
                preprocess_mode=snap.preprocess_mode,
                has_calibration=snap.has_calibration,
                has_homography=snap.has_homography,
                cv_fps=snap.cv_fps,
                timings_ms=dict(snap.timings_ms),
                camera_resolution=snap.camera_resolution,
                aoi_dimensions=snap.aoi_dimensions,
                spatial_error_px=snap.spatial_error_px,
                calibration_message=snap.calibration_message,
                removed_tracks=dict(snap.removed_tracks),
                infra_detections=dict(snap.infra_detections),
            )

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)


def build_cv_monitor_window(snapshot: CVFrameOutput) -> Optional[np.ndarray]:
    """
    Build a 2x3 (1200x500) technical CV Monitor window showing:
      [1] Original Frame         | [2] Preprocessed Frame | [3] ArUco + 3D Axes + Tracks
      [4] Lucas-Kanade Flow      | [5] MOG2 Foreground    | [6] Bird's-Eye View + Timings
    """
    if snapshot.original_frame is None:
        return None

    pw, ph = 400, 250
    orig = cv2.resize(snapshot.original_frame, (pw, ph))

    if snapshot.processed_gray is not None:
        proc = cv2.resize(cv2.cvtColor(snapshot.processed_gray, cv2.COLOR_GRAY2BGR), (pw, ph))
    else:
        proc = np.zeros((ph, pw, 3), dtype=np.uint8)

    comp = (
        cv2.resize(snapshot.cv_composite_frame, (pw, ph))
        if snapshot.cv_composite_frame is not None
        else orig.copy()
    )

    flow = (
        cv2.resize(snapshot.flow_vis_frame, (pw, ph))
        if snapshot.flow_vis_frame is not None
        else np.full((ph, pw, 3), (19, 28, 46), dtype=np.uint8)
    )

    if snapshot.fg_mask_frame is not None:
        fg = cv2.resize(cv2.cvtColor(snapshot.fg_mask_frame, cv2.COLOR_GRAY2BGR), (pw, ph))
    else:
        fg = np.full((ph, pw, 3), (19, 28, 46), dtype=np.uint8)

    bev = (
        cv2.resize(snapshot.bev_frame, (pw, ph))
        if snapshot.bev_frame is not None
        else np.full((ph, pw, 3), (19, 28, 46), dtype=np.uint8)
    )

    def stamp(img: np.ndarray, title: str, sub: str = "") -> np.ndarray:
        cv2.rectangle(img, (0, 0), (pw, 24), (12, 18, 30), -1)
        cv2.putText(img, title, (7, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (56, 189, 248), 1, cv2.LINE_AA)
        if sub:
            cv2.putText(img, sub, (pw - 130, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (200, 215, 230), 1, cv2.LINE_AA)
        return img

    t = snapshot.timings_ms
    orig = stamp(orig, "1. Original Webcam", f"FPS:{snapshot.cv_fps:.1f}")
    proc = stamp(proc, f"2. Preprocessed ({snapshot.preprocess_mode.upper()})", f"{t.get('preprocess_ms',0):.1f}ms")
    comp = stamp(comp, "3. ArUco + Axes + Tracks + ROI", f"IDs:{len(snapshot.detected_ids)}")
    flow = stamp(flow, "4. Optical Flow (LK)", f"Mag:{snapshot.flow_magnitude_px:.1f}px")
    fg = stamp(fg, "5. MOG2 Foreground Mask", f"Regions:{snapshot.fg_regions_count}")
    bev = stamp(bev, "6. Bird's-Eye View", "VALID" if snapshot.bev_valid else "UNSET")

    if t:
        cv2.rectangle(bev, (0, ph - 22), (pw, ph), (12, 18, 30), -1)
        txt = f"Det:{t.get('detect_ms',0):.1f} Pose:{t.get('pose_ms',0):.1f} Mot:{t.get('motion_ms',0):.1f} Trk:{t.get('track_ms',0):.1f}"
        cv2.putText(bev, txt, (6, ph - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 230, 180), 1, cv2.LINE_AA)

    return np.vstack([np.hstack([orig, proc, comp]), np.hstack([flow, fg, bev])])


class ParkingSimulator:
    """Interactive 2D Digital Twin Pygame simulator integrated with the full CV pipeline."""

    def __init__(
        self,
        camera_index: int = config.CAMERA_INDEX,
        use_webcam: bool = True,
        headless: bool = False,
        capture_factory=None,
    ) -> None:
        self.camera_index = camera_index
        self.use_webcam = use_webcam
        self.headless = headless
        self.capture_factory = capture_factory
        self.manager = ParkingManager()
        self.webcam: Optional[WebcamFeed] = None
        self.show_cv_monitor: bool = False
        self._cv_window_open: bool = False

        # Simulation controls
        self.paused: bool = False
        self.sim_speed: float = 1.0
        self._speed_options: Tuple[float, ...] = (1.0, 2.0, 4.0)
        self._speed_idx: int = 0

        # Multi-frame confirmation state
        self._last_frame_seq: int = -1
        self._marker_confidence: Dict[int, int] = {}
        self._visible_marker_ids: List[int] = []
        self._scanner_detail: str = "Scanning for markers..."
        self._latest_cv: CVFrameOutput = CVFrameOutput(
            status_text="Webcam disabled" if not use_webcam else "Starting webcam..."
        )

        # Interactive UI hitboxes
        self._slot_hitboxes: Dict[int, pygame.Rect] = {}
        self._alloc_hitboxes: Dict[int, pygame.Rect] = {}
        self._road_hitboxes: Dict[str, pygame.Rect] = {}
        self._pause_btn_rect: Optional[pygame.Rect] = None
        self._speed_btn_rect: Optional[pygame.Rect] = None
        self._scenario_btn_rect: Optional[pygame.Rect] = None
        self._auto_btn_rect: Optional[pygame.Rect] = None
        self._cv_btn_rect: Optional[pygame.Rect] = None
        self._spawn_btn_rect: Optional[pygame.Rect] = None
        self._exit_btn_rect: Optional[pygame.Rect] = None
        self._reset_btn_rect: Optional[pygame.Rect] = None
        self._confirm_sel_exit_rect: Optional[pygame.Rect] = None
        self._clear_sel_rect: Optional[pygame.Rect] = None
        self.selected_vehicle_id: Optional[int] = None
        self._alloc_exit_hitboxes: Dict[int, pygame.Rect] = {}
        self._hovered_vehicle_id: Optional[int] = None
        self._hovered_segment_id: Optional[str] = None

        if not self.headless:
            pygame.init()
            pygame.display.set_caption(config.SIM_WINDOW_TITLE)
            self.screen = pygame.display.set_mode(
                (config.SIM_WINDOW_WIDTH, config.SIM_WINDOW_HEIGHT)
            )
            self.clock = pygame.time.Clock()
            self._init_fonts()
        else:
            self.screen = None
            self.clock = None

    def _init_fonts(self) -> None:
        self.font_title = pygame.font.SysFont("segoeui", 17, bold=True)
        self.font_section = pygame.font.SysFont("segoeui", 12, bold=True)
        self.font_body = pygame.font.SysFont("segoeui", 12)
        self.font_small = pygame.font.SysFont("segoeui", 11)
        self.font_tiny = pygame.font.SysFont("segoeui", 10, bold=True)
        self.font_kpi = pygame.font.SysFont("segoeui", 17, bold=True)
        self.font_slot = pygame.font.SysFont("segoeui", 13, bold=True)
        self.font_marker_id = pygame.font.SysFont("segoeui", 17, bold=True)
        self.font_car = pygame.font.SysFont("segoeui", 9, bold=True)

    @staticmethod
    def _truncate_text(font: pygame.font.Font, text: str, max_width: int) -> str:
        if font.size(text)[0] <= max_width:
            return text
        trimmed = text
        while len(trimmed) > 3 and font.size(trimmed + "...")[0] > max_width:
            trimmed = trimmed[:-1]
        return trimmed + "..."

    def process_detected_markers(self, detected_ids: List[int]) -> None:
        vehicle_ids = [vid for vid in detected_ids if is_valid_vehicle_id(vid)]
        self._visible_marker_ids = list(vehicle_ids)
        detected_set = set(vehicle_ids)

        for vid in detected_set:
            current = self._marker_confidence.get(vid, 0)
            self._marker_confidence[vid] = min(config.MARKER_CONFIRM_FRAMES, current + 1)

        for vid in list(self._marker_confidence.keys()):
            if vid not in detected_set:
                new_val = self._marker_confidence[vid] - 1
                if new_val <= 0:
                    del self._marker_confidence[vid]
                else:
                    self._marker_confidence[vid] = new_val

        if not vehicle_ids:
            self._scanner_detail = "Scanning for markers..."
            return

        primary_id = vehicle_ids[0]
        for vid in vehicle_ids:
            conf = self._marker_confidence.get(vid, 0)
            if conf >= config.MARKER_CONFIRM_FRAMES:
                if vid in self.manager.vehicles:
                    if vid == primary_id:
                        v = self.manager.vehicles[vid]
                        self._scanner_detail = (
                            f"Exiting ({v.assigned_slot_id})"
                            if v.state == "exiting"
                            else f"Registered ({v.assigned_slot_id})"
                        )
                elif self.manager.is_vehicle_queued(vid):
                    if vid == primary_id:
                        self._scanner_detail = "Queued at ENTRANCE"
                else:
                    registered, msg = self.manager.register_vehicle(vid, source="CAM")
                    if registered:
                        print(f"[SIMULATOR] {msg}")
                        if vid == primary_id:
                            self._scanner_detail = "Registered & dispatched"
                    elif vid == primary_id:
                        self._scanner_detail = "Facility full / blocked"
            elif vid == primary_id:
                self._scanner_detail = f"Confirming ({conf}/{config.MARKER_CONFIRM_FRAMES})..."

    def handle_click(self, pos: Tuple[int, int]) -> bool:
        if self._pause_btn_rect is not None and self._pause_btn_rect.collidepoint(pos):
            self.paused = not self.paused
            return True
        if self._speed_btn_rect is not None and self._speed_btn_rect.collidepoint(pos):
            self._speed_idx = (self._speed_idx + 1) % len(self._speed_options)
            self.sim_speed = self._speed_options[self._speed_idx]
            return True
        if self._scenario_btn_rect is not None and self._scenario_btn_rect.collidepoint(pos):
            idx = ALL_SCENARIOS.index(self.manager.scenario) if self.manager.scenario in ALL_SCENARIOS else 0
            self.manager.set_scenario(ALL_SCENARIOS[(idx + 1) % len(ALL_SCENARIOS)])
            return True
        if self._auto_btn_rect is not None and self._auto_btn_rect.collidepoint(pos):
            self.manager.auto_traffic_enabled = not self.manager.auto_traffic_enabled
            return True
        if self._cv_btn_rect is not None and self._cv_btn_rect.collidepoint(pos):
            self.toggle_cv_monitor()
            return True
        if self._reset_btn_rect is not None and self._reset_btn_rect.collidepoint(pos):
            self._perform_reset()
            return True
        if self._spawn_btn_rect is not None and self._spawn_btn_rect.collidepoint(pos):
            self.manager.spawn_synthetic_vehicle()
            return True
        if self._exit_btn_rect is not None and self._exit_btn_rect.collidepoint(pos):
            ok, msg = self.manager.exit_oldest_parked()
            if ok:
                print(f"[SIMULATOR] {msg}")
            return ok

        if self._confirm_sel_exit_rect is not None and self._confirm_sel_exit_rect.collidepoint(pos):
            if self.selected_vehicle_id is not None:
                ok, msg = self.manager.request_vehicle_exit(self.selected_vehicle_id)
                if ok:
                    print(f"[SIMULATOR] {msg}")
                return ok
            return False
        if self._clear_sel_rect is not None and self._clear_sel_exit_clear(pos):
            return True
        for vid, rect in self._alloc_exit_hitboxes.items():
            if rect.collidepoint(pos):
                self.selected_vehicle_id = vid
                ok, msg = self.manager.request_vehicle_exit(vid)
                if ok:
                    print(f"[SIMULATOR] {msg}")
                return ok
        for vid, rect in self._slot_hitboxes.items():
            if rect.collidepoint(pos):
                self.selected_vehicle_id = vid
                return True

        for vid, rect in self._alloc_hitboxes.items():
            if rect.collidepoint(pos):
                self.selected_vehicle_id = vid
                return True

        for seg_id, rect in self._road_hitboxes.items():
            if rect.collidepoint(pos):
                self.manager.toggle_road_blockage(seg_id)
                return True

        return False

    def toggle_cv_monitor(self) -> bool:
        self.show_cv_monitor = not self.show_cv_monitor
        if not self.show_cv_monitor and self._cv_window_open:
            cv2.destroyWindow("CV Pipeline Monitor")
            self._cv_window_open = False
        return self.show_cv_monitor

    def _clear_sel_exit_clear(self, pos: Tuple[int, int]) -> bool:
        if self._clear_sel_rect is not None and self._clear_sel_rect.collidepoint(pos):
            self.selected_vehicle_id = None
            return True
        return False

    def _perform_reset(self) -> None:
        self.manager.reset()
        self.selected_vehicle_id = None
        self._marker_confidence.clear()
        self._visible_marker_ids.clear()
        self._scanner_detail = "Facility reset — scanning..."
        if self.webcam is not None:
            self.webcam.request_reset()
        print("[SIMULATOR] Reset all parking slots, signals, vehicles, and metrics.")

    def _update_hover(self, pos: Tuple[int, int]) -> None:
        self._hovered_vehicle_id = None
        self._hovered_segment_id = None
        for vid, rect in self._slot_hitboxes.items():
            if rect.collidepoint(pos):
                self._hovered_vehicle_id = vid
                return
        for vid, rect in self._alloc_hitboxes.items():
            if rect.collidepoint(pos):
                self._hovered_vehicle_id = vid
                return
        for seg_id, rect in self._road_hitboxes.items():
            if rect.collidepoint(pos):
                self._hovered_segment_id = seg_id
                return

    def step(self, dt: float) -> None:
        if self.webcam is not None:
            snap = self.webcam.get_latest_snapshot()
            self._latest_cv = snap
            if snap.is_warming_up and snap.is_active:
                self._scanner_detail = "Stabilizing camera..."
            elif snap.frame_seq != self._last_frame_seq:
                self._last_frame_seq = snap.frame_seq
                self.process_detected_markers(snap.detected_ids)
                if snap.occupancy:
                    self.manager.sync_cv_occupancy(snap.occupancy)

        if not self.paused:
            self.manager.update_vehicles(dt * self.sim_speed)

    def _update_cv_monitor_window(self) -> None:
        if self.headless or not self.show_cv_monitor:
            return
        composite = build_cv_monitor_window(self._latest_cv)
        if composite is not None:
            cv2.imshow("CV Pipeline Monitor", composite)
            cv2.waitKey(1)
            self._cv_window_open = True

    def run(self) -> None:
        if self.use_webcam:
            self.webcam = WebcamFeed(
                camera_index=self.camera_index,
                capture_factory=self.capture_factory,
            )
            self.webcam.start()

        running = True
        try:
            while running:
                dt = self.clock.tick(config.SIM_FPS) / 1000.0 if self.clock else 1.0 / 60.0

                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.MOUSEMOTION:
                        self._update_hover(event.pos)
                    elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        self.handle_click(event.pos)
                    elif event.type == pygame.KEYDOWN:
                        if event.key in (pygame.K_q, pygame.K_ESCAPE):
                            running = False
                        elif event.key == pygame.K_SPACE:
                            self.paused = not self.paused
                        elif event.key in (pygame.K_EQUALS, pygame.K_PLUS):
                            self._speed_idx = (self._speed_idx + 1) % len(self._speed_options)
                            self.sim_speed = self._speed_options[self._speed_idx]
                        elif event.key == pygame.K_MINUS:
                            self._speed_idx = (self._speed_idx - 1) % len(self._speed_options)
                            self.sim_speed = self._speed_options[self._speed_idx]
                        elif event.key == pygame.K_m:
                            self.toggle_cv_monitor()
                        elif event.key == pygame.K_p and self.webcam is not None:
                            self.webcam.cycle_preprocess_mode()
                        elif event.key == pygame.K_a:
                            self.manager.auto_traffic_enabled = not self.manager.auto_traffic_enabled
                        elif event.key == pygame.K_n:
                            self.manager.spawn_synthetic_vehicle()
                        elif event.key == pygame.K_s:
                            idx = ALL_SCENARIOS.index(self.manager.scenario) if self.manager.scenario in ALL_SCENARIOS else 0
                            self.manager.set_scenario(ALL_SCENARIOS[(idx + 1) % len(ALL_SCENARIOS)])
                        elif pygame.K_1 <= event.key <= pygame.K_6:
                            self.manager.set_scenario(ALL_SCENARIOS[event.key - pygame.K_1])
                        elif event.key == pygame.K_e:
                            ok, msg = self.manager.exit_oldest_parked()
                            if ok:
                                print(f"[SIMULATOR] {msg}")
                        elif event.key == pygame.K_r:
                            self._perform_reset()

                self.step(dt)
                self.render()
                pygame.display.flip()
                self._update_cv_monitor_window()
        finally:
            if self.webcam is not None:
                self.webcam.stop()
            if self._cv_window_open:
                cv2.destroyAllWindows()
            if not self.headless:
                pygame.quit()

    def render(self) -> None:
        if self.screen is None:
            return
        self._slot_hitboxes.clear()
        self._alloc_hitboxes.clear()
        self._road_hitboxes.clear()
        self._pause_btn_rect = None
        self._speed_btn_rect = None
        self._scenario_btn_rect = None
        self._auto_btn_rect = None
        self._cv_btn_rect = None
        self._spawn_btn_rect = None
        self._exit_btn_rect = None
        self._reset_btn_rect = None
        self._confirm_sel_exit_rect = None
        self._clear_sel_rect = None
        self._alloc_exit_hitboxes.clear()
        if self.selected_vehicle_id is not None and self.selected_vehicle_id not in self.manager.vehicles:
            self.selected_vehicle_id = None

        self.screen.fill(COLOR_APP_BG)
        self._draw_header()
        self._draw_facility_panel()
        self._draw_dashboard_panels()

    def _draw_header(self) -> None:
        assert self.screen is not None
        pygame.draw.rect(
            self.screen, COLOR_HEADER_BG, (0, 0, config.SIM_WINDOW_WIDTH, config.SIM_HEADER_HEIGHT)
        )
        pygame.draw.line(
            self.screen, COLOR_BORDER, (0, config.SIM_HEADER_HEIGHT - 1), (config.SIM_WINDOW_WIDTH, config.SIM_HEADER_HEIGHT - 1), 1
        )

        pygame.draw.rect(self.screen, COLOR_ACCENT, (14, 11, 4, 30), border_radius=2)
        self.screen.blit(self.font_title.render("SMART PARKING DIGITAL TWIN", True, COLOR_TEXT), (26, 7))
        self.screen.blit(
            self.font_small.render("CV Pipeline + Multi-Factor Allocation + Traffic Signals", True, COLOR_TEXT_SEC),
            (26, 29),
        )

        def draw_pill(x: int, w: int, text: str, fg: Tuple[int, int, int], bg: Tuple[int, int, int], bd: Tuple[int, int, int]) -> pygame.Rect:
            r = pygame.Rect(x, 12, w, 28)
            pygame.draw.rect(self.screen, bg, r, border_radius=6)
            pygame.draw.rect(self.screen, bd, r, width=1, border_radius=6)
            ts = self.font_tiny.render(text, True, fg)
            self.screen.blit(ts, ts.get_rect(center=r.center))
            return r

        bx = 380
        self._pause_btn_rect = draw_pill(
            bx, 74, "RESUME" if self.paused else "PAUSE",
            COLOR_AMBER if self.paused else COLOR_TEXT_SEC,
            COLOR_AMBER_BG if self.paused else COLOR_CARD_ELEVATED,
            COLOR_AMBER if self.paused else COLOR_BORDER,
        )
        bx += 80
        self._speed_btn_rect = draw_pill(
            bx, 50, f"{int(self.sim_speed)}x", COLOR_ACCENT, COLOR_CARD_ELEVATED, COLOR_BORDER_LIGHT
        )
        bx += 56
        sc_lbl = f"SCEN: {self.manager.scenario[:11]}"
        self._scenario_btn_rect = draw_pill(
            bx, 128, sc_lbl, COLOR_ACCENT, COLOR_ACCENT_DIM, COLOR_ACCENT
        )
        bx += 134
        self._auto_btn_rect = draw_pill(
            bx, 76, "AUTO:ON" if self.manager.auto_traffic_enabled else "AUTO:OFF",
            COLOR_GREEN if self.manager.auto_traffic_enabled else COLOR_TEXT_MUTED,
            COLOR_GREEN_BG if self.manager.auto_traffic_enabled else COLOR_CARD_ELEVATED,
            COLOR_GREEN if self.manager.auto_traffic_enabled else COLOR_BORDER,
        )
        bx += 82
        self._cv_btn_rect = draw_pill(
            bx, 86, "[M] CV VIEW",
            COLOR_ACCENT if self.show_cv_monitor else COLOR_TEXT_SEC,
            COLOR_ACCENT_DIM if self.show_cv_monitor else COLOR_CARD_ELEVATED,
            COLOR_ACCENT if self.show_cv_monitor else COLOR_BORDER_LIGHT,
        )
        bx += 92
        self._reset_btn_rect = draw_pill(
            bx, 64, "RESET [R]", COLOR_TEXT_SEC, COLOR_CARD_ELEVATED, COLOR_BORDER
        )
        bx += 72

        status_msg = self.manager.last_event_message
        if self._hovered_vehicle_id is not None:
            v = self.manager.vehicles.get(self._hovered_vehicle_id)
            lbl = v.display_label if v else f"V{self._hovered_vehicle_id:02d}"
            status_msg = f"Click to exit {lbl}"
        elif self._hovered_segment_id is not None:
            blk = self.manager.planner.is_segment_blocked(self._hovered_segment_id)
            status_msg = f"Click road to {'unblock' if blk else 'block'} {self._hovered_segment_id}"

        pill_w = config.SIM_WINDOW_WIDTH - bx - 14
        pill_rect = pygame.Rect(bx, 12, pill_w, 28)
        pygame.draw.rect(self.screen, COLOR_CARD_ELEVATED, pill_rect, border_radius=14)
        pygame.draw.rect(self.screen, COLOR_BORDER_LIGHT, pill_rect, width=1, border_radius=14)
        dot_col = COLOR_AMBER if self.manager.waiting_count > 0 else COLOR_ACCENT
        pygame.draw.circle(self.screen, dot_col, (pill_rect.x + 12, pill_rect.centery), 4)
        st_txt = self._truncate_text(self.font_small, status_msg, pill_w - 28)
        ss = self.font_small.render(st_txt, True, COLOR_TEXT)
        self.screen.blit(ss, ss.get_rect(midleft=(pill_rect.x + 22, pill_rect.centery)))

    def _draw_facility_panel(self) -> None:
        assert self.screen is not None
        panel_rect = pygame.Rect(16, 66, 820, 638)
        pygame.draw.rect(self.screen, COLOR_CARD_BG, panel_rect, border_radius=12)
        pygame.draw.rect(self.screen, COLOR_BORDER, panel_rect, width=1, border_radius=12)

        self.screen.blit(
            self.font_section.render("2D PARKING & TRAFFIC FACILITY — ZONE A (12 BAYS)", True, COLOR_TEXT),
            (panel_rect.x + 18, panel_rect.y + 13),
        )

        lx = panel_rect.right - 255
        ly = panel_rect.y + 19
        for label, color in [("Available", COLOR_GREEN), ("Reserved", COLOR_AMBER), ("Occupied", COLOR_RED)]:
            pygame.draw.circle(self.screen, color, (lx, ly), 5)
            self.screen.blit(self.font_small.render(label, True, COLOR_TEXT_SEC), (lx + 10, ly - 8))
            lx += 82

        asphalt_rect = pygame.Rect(32, 108, 788, 580)
        pygame.draw.rect(self.screen, COLOR_ASPHALT, asphalt_rect, border_radius=10)
        pygame.draw.rect(self.screen, COLOR_BORDER, asphalt_rect, width=1, border_radius=10)

        self._draw_roads()
        self._draw_traffic_signals()
        self._draw_entrance_exit()

        for slot in self.manager.slots:
            self._draw_slot(slot)

        self._draw_cv_mapped_tracks()

        for vehicle in self.manager.vehicles.values():
            self._draw_vehicle_route(vehicle)

        for vehicle in self.manager.vehicles.values():
            self._draw_vehicle(vehicle)

    def _draw_roads(self) -> None:
        assert self.screen is not None
        road_rects = [
            pygame.Rect(50, 130, 72, 536),
            pygame.Rect(730, 130, 72, 536),
            pygame.Rect(50, 130, 752, 72),
            pygame.Rect(50, 330, 752, 72),
            pygame.Rect(50, 530, 752, 72),
        ]
        for rect in road_rects:
            pygame.draw.rect(self.screen, COLOR_ROAD, rect, border_radius=8)

        pygame.draw.rect(self.screen, COLOR_ROAD_EDGE, (50, 130, 752, 536), width=1, border_radius=8)

        for seg_id, lines in ROAD_SEGMENT_GEOMETRY.items():
            blocked = self.manager.planner.is_segment_blocked(seg_id)
            cong = self.manager.planner.segment_congestion.get(seg_id, 0.0)
            hovered = self._hovered_segment_id == seg_id

            for p1, p2 in lines:
                horizontal = abs(p2[0] - p1[0]) > abs(p2[1] - p1[1])
                if horizontal:
                    rx = min(p1[0], p2[0]) + (36 if p1[0] == 86 else 0)
                    rw = abs(p2[0] - p1[0]) - (36 if p1[0] == 86 else 0) - (36 if p2[0] == 766 else 0)
                    seg_rect = pygame.Rect(rx, p1[1] - 24, max(40, rw), 48)
                else:
                    ry = min(p1[1], p2[1]) + 36
                    rh = abs(p2[1] - p1[1]) - 72
                    seg_rect = pygame.Rect(p1[0] - 24, ry, 48, max(40, rh))

                self._road_hitboxes[seg_id] = seg_rect

                if blocked:
                    overlay = pygame.Surface(seg_rect.size, pygame.SRCALPHA)
                    overlay.fill((127, 29, 29, 150))
                    for sx in range(-seg_rect.height, seg_rect.width, 16):
                        pygame.draw.line(
                            overlay, (239, 68, 68, 205), (sx, seg_rect.height), (sx + seg_rect.height, 0), 3
                        )
                    self.screen.blit(overlay, seg_rect.topleft)
                    pygame.draw.rect(self.screen, COLOR_RED, seg_rect, width=2, border_radius=6)
                    blk_s = self.font_tiny.render("BLOCKED", True, COLOR_TEXT)
                    blk_bg = blk_s.get_rect(center=seg_rect.center).inflate(10, 4)
                    pygame.draw.rect(self.screen, (69, 10, 10), blk_bg, border_radius=4)
                    self.screen.blit(blk_s, blk_s.get_rect(center=blk_bg.center))
                elif cong > 0.05:
                    if cong >= 0.70:
                        seg_col, alpha = COLOR_RED, 80
                    elif cong >= 0.40:
                        seg_col, alpha = COLOR_AMBER, 60
                    else:
                        seg_col, alpha = COLOR_GREEN, 35
                    overlay = pygame.Surface(seg_rect.size, pygame.SRCALPHA)
                    pygame.draw.rect(overlay, (*seg_col, alpha), (0, 0, *seg_rect.size), border_radius=8)
                    self.screen.blit(overlay, seg_rect.topleft)

                if hovered and not blocked:
                    pygame.draw.rect(self.screen, COLOR_ACCENT, seg_rect, width=1, border_radius=6)

        for aisle_y in (166, 366, 566):
            for x in range(122, 730, 30):
                pygame.draw.line(self.screen, COLOR_LANE_MARK, (x, aisle_y), (min(x + 14, 730), aisle_y), 1)
        for road_x in (86, 766):
            for y in range(175, 620, 30):
                pygame.draw.line(self.screen, COLOR_LANE_MARK, (road_x, y), (road_x, min(y + 14, 620)), 1)

        arrow_col = (95, 114, 146)
        for ay in (266, 466):
            self._draw_chevron(100, ay, "up", arrow_col)
            self._draw_chevron(72, ay, "down", arrow_col)
            self._draw_chevron(752, ay, "down", arrow_col)
            self._draw_chevron(780, ay, "up", arrow_col)
        for ax in (270, 520):
            for ay in (166, 366, 566):
                self._draw_chevron(ax, ay + 14, "right", arrow_col)
                self._draw_chevron(ax + 30, ay - 14, "left", arrow_col)

    def _draw_traffic_signals(self) -> None:
        """Render NS and EW signal phase LEDs on the 4 controlled intersections."""
        assert self.screen is not None
        sig_colors = {
            SIGNAL_GREEN: COLOR_GREEN,
            SIGNAL_YELLOW: COLOR_AMBER,
            "RED": COLOR_RED,
        }
        for sig in self.manager.signal_manager.get_all_signals():
            ix, iy = int(sig.pos[0]), int(sig.pos[1])
            if sig.adaptive_enabled and not sig.is_active:
                pygame.draw.circle(self.screen, COLOR_ACCENT, (ix, iy), 8, width=1)
                continue
            ns_col = sig_colors[sig.ns_state]
            ew_col = sig_colors[sig.ew_state]
            # NS indicator dots (top & bottom edges of junction)
            pygame.draw.circle(self.screen, ns_col, (ix, iy - 33), 4)
            pygame.draw.circle(self.screen, ns_col, (ix, iy + 33), 4)
            # EW indicator dots (left & right edges of junction)
            pygame.draw.circle(self.screen, ew_col, (ix - 33, iy), 4)
            pygame.draw.circle(self.screen, ew_col, (ix + 33, iy), 4)

    def _draw_chevron(self, cx: int, cy: int, direction: str, color: Tuple[int, int, int]) -> None:
        assert self.screen is not None
        if direction == "up":
            pts = [(cx - 5, cy + 3), (cx, cy - 3), (cx + 5, cy + 3)]
        elif direction == "down":
            pts = [(cx - 5, cy - 3), (cx, cy + 3), (cx + 5, cy - 3)]
        elif direction == "left":
            pts = [(cx + 3, cy - 5), (cx - 3, cy), (cx + 3, cy + 5)]
        else:
            pts = [(cx - 3, cy - 5), (cx + 3, cy), (cx - 3, cy + 5)]
        pygame.draw.lines(self.screen, color, False, pts, 2)

    def _draw_entrance_exit(self) -> None:
        assert self.screen is not None
        ent_rect = pygame.Rect(42, 626, 88, 50)
        pygame.draw.rect(self.screen, COLOR_GREEN_BG, ent_rect, border_radius=8)
        pygame.draw.rect(self.screen, COLOR_GREEN, ent_rect, width=1, border_radius=8)
        pygame.draw.line(self.screen, COLOR_GREEN, (52, 626), (120, 626), 3)
        ent_lbl = self.font_tiny.render(
            f"ENTRANCE (Q:{self.manager.entrance_queue_len})" if self.manager.entrance_queue_len else "ENTRANCE",
            True,
            COLOR_GREEN,
        )
        self.screen.blit(ent_lbl, ent_lbl.get_rect(center=(ent_rect.centerx, ent_rect.centery + 9)))
        self._draw_chevron(ent_rect.centerx, ent_rect.top + 15, "up", COLOR_GREEN)

        exit_rect = pygame.Rect(722, 626, 88, 50)
        pygame.draw.rect(self.screen, COLOR_RED_BG, exit_rect, border_radius=8)
        pygame.draw.rect(self.screen, COLOR_RED, exit_rect, width=1, border_radius=8)
        pygame.draw.line(self.screen, COLOR_RED, (732, 626), (800, 626), 3)
        exit_lbl = self.font_tiny.render(
            f"EXIT (Q:{self.manager.exit_queue_len})" if self.manager.exit_queue_len else "EXIT",
            True,
            COLOR_RED,
        )
        self.screen.blit(exit_lbl, exit_lbl.get_rect(center=(exit_rect.centerx, exit_rect.centery - 9)))
        self._draw_chevron(exit_rect.centerx, exit_rect.bottom - 15, "down", COLOR_RED)

    def _draw_slot(self, slot: ParkingSlot) -> None:
        assert self.screen is not None
        x, y, w, h = slot.rect
        rect = pygame.Rect(x, y, w, h)

        assigned = self.manager.vehicles.get(slot.vehicle_id) if slot.vehicle_id is not None else None
        is_parked = assigned is not None and assigned.state == "parked"
        is_exiting = assigned is not None and assigned.state == "exiting"
        is_hovered = is_parked and slot.vehicle_id is not None and self._hovered_vehicle_id == slot.vehicle_id

        if slot.status == "available":
            fill, border, status_txt = COLOR_GREEN_BG, COLOR_GREEN, "AVAILABLE"
        elif slot.status == "reserved":
            fill = COLOR_AMBER_BG
            border = COLOR_AMBER
            status_txt = f"RES • {assigned.display_label}" if assigned else "RESERVED"
        else:
            fill = COLOR_RED_BG
            border = COLOR_ACCENT if is_hovered else COLOR_RED
            status_txt = "EXITING" if is_exiting else "OCCUPIED"

        pygame.draw.rect(self.screen, fill, rect, border_radius=6)
        if is_hovered:
            pygame.draw.rect(self.screen, COLOR_ACCENT, rect, width=2, border_radius=6)

        pygame.draw.line(self.screen, border, (x, y + 2), (x, y + h), 2)
        pygame.draw.line(self.screen, border, (x + w, y + 2), (x + w, y + h), 2)
        pygame.draw.line(self.screen, border, (x, y + h), (x + w, y + h), 2)
        pygame.draw.line(self.screen, border, (x, y + 2), (x + 10, y + 2), 2)
        pygame.draw.line(self.screen, border, (x + w - 10, y + 2), (x + w, y + 2), 2)
        pygame.draw.rect(self.screen, COLOR_AMBER, (x + 14, y + h - 10, w - 28, 4), border_radius=2)

        id_surf = self.font_slot.render(slot.slot_id, True, COLOR_TEXT)
        self.screen.blit(id_surf, id_surf.get_rect(center=(x + w // 2, y + 16)))

        if slot.cv_status != "unknown":
            cv_col = COLOR_RED if slot.cv_status == "occupied" else COLOR_GREEN
            pygame.draw.circle(self.screen, cv_col, (x + w - 10, y + 12), 3)

        if slot.status != "occupied" or is_exiting:
            st_surf = self.font_tiny.render(status_txt, True, border)
            self.screen.blit(st_surf, st_surf.get_rect(center=(x + w // 2, y + h - 22)))

        if slot.vehicle_id is not None:
            v_slot = self.manager.vehicles.get(slot.vehicle_id)
            if v_slot is not None and v_slot.state == "parked":
                self._slot_hitboxes[slot.vehicle_id] = rect
                if slot.vehicle_id == self.selected_vehicle_id:
                    pygame.draw.rect(self.screen, (250, 204, 21), rect.inflate(4, 4), width=2, border_radius=8)

    def _draw_cv_mapped_tracks(self) -> None:
        assert self.screen is not None
        if not self._latest_cv.has_homography or not self._latest_cv.tracks:
            return
        for mid, track in self._latest_cv.tracks.items():
            if len(track.facility_history) >= 2:
                pts = [(int(px), int(py)) for px, py in track.facility_history]
                pygame.draw.lines(self.screen, COLOR_ACCENT, False, pts, 2)
            if track.facility_pos is not None:
                fx, fy = int(track.facility_pos[0]), int(track.facility_pos[1])
                pygame.draw.circle(self.screen, COLOR_ACCENT, (fx, fy), 6, width=2)
                self.screen.blit(self.font_tiny.render(f"CV:{mid:02d}", True, COLOR_ACCENT), (fx + 8, fy - 10))

    def _draw_vehicle_route(self, vehicle: Vehicle) -> None:
        assert self.screen is not None
        if vehicle.state == "parked" or not vehicle.waypoints:
            return
        line_color = COLOR_AMBER if vehicle.state == "exiting" else vehicle.color
        points = [(vehicle.render_x, vehicle.render_y)] + list(vehicle.waypoints)
        for i in range(len(points) - 1):
            self._draw_dashed_segment(points[i], points[i + 1], line_color)
        tx, ty = points[-1]
        pygame.draw.circle(self.screen, line_color, (int(tx), int(ty)), 4)

    def _draw_dashed_segment(
        self,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        color: Tuple[int, int, int],
        dash_len: float = 8.0,
        gap_len: float = 6.0,
    ) -> None:
        assert self.screen is not None
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        dist = math.hypot(dx, dy)
        if dist < 1.0:
            return
        ux, uy = dx / dist, dy / dist
        pos = 0.0
        while pos < dist:
            end_pos = min(pos + dash_len, dist)
            sx, sy = p1[0] + ux * pos, p1[1] + uy * pos
            ex, ey = p1[0] + ux * end_pos, p1[1] + uy * end_pos
            pygame.draw.line(self.screen, color, (int(sx), int(sy)), (int(ex), int(ey)), 2)
            pos += dash_len + gap_len

    def _draw_vehicle(self, vehicle: Vehicle) -> None:
        assert self.screen is not None
        vx, vy = int(vehicle.render_x), int(vehicle.render_y)
        w2, h2 = 112, 64
        car_2x = pygame.Surface((w2, h2), pygame.SRCALPHA)

        pygame.draw.rect(car_2x, (0, 0, 0, 85), (12, 12, 92, 44), border_radius=14)
        for tx, ty in [(20, 4), (72, 4), (20, 52), (72, 52)]:
            pygame.draw.rect(car_2x, (15, 20, 30), (tx, ty, 20, 8), border_radius=3)

        pygame.draw.rect(car_2x, vehicle.color, (66, 6, 8, 6), border_radius=2)
        pygame.draw.rect(car_2x, vehicle.color, (66, 52, 8, 6), border_radius=2)
        pygame.draw.rect(car_2x, vehicle.color, (10, 9, 92, 46), border_radius=14)
        pygame.draw.rect(car_2x, (15, 23, 42), (10, 9, 92, 46), width=2, border_radius=14)

        roof_col = tuple(min(255, c + 24) for c in vehicle.color)
        pygame.draw.rect(car_2x, roof_col, (30, 14, 42, 36), border_radius=8)
        pygame.draw.rect(car_2x, (22, 32, 48), (64, 14, 18, 36), border_radius=5)
        pygame.draw.rect(car_2x, (22, 32, 48), (20, 16, 12, 32), border_radius=4)
        pygame.draw.rect(car_2x, (254, 249, 195), (96, 14, 5, 10), border_radius=2)
        pygame.draw.rect(car_2x, (254, 249, 195), (96, 40, 5, 10), border_radius=2)

        brake_col = (255, 65, 65) if vehicle.is_waiting else (200, 50, 50)
        brake_w = 7 if vehicle.is_waiting else 4
        pygame.draw.rect(car_2x, brake_col, (10, 15, brake_w, 9), border_radius=2)
        pygame.draw.rect(car_2x, brake_col, (10, 40, brake_w, 9), border_radius=2)

        car_surf = pygame.transform.smoothscale(car_2x, (54, 30))
        rotated = pygame.transform.rotate(car_surf, vehicle.display_angle_deg)
        self.screen.blit(rotated, rotated.get_rect(center=(vx, vy)))

        bd_col = COLOR_GREEN if vehicle.source == "CAM" else vehicle.color
        badge = self.font_car.render(vehicle.display_label, True, COLOR_TEXT)
        badge_bg = badge.get_rect(center=(vx, vy - 20)).inflate(8, 3)
        pygame.draw.rect(self.screen, (11, 17, 32), badge_bg, border_radius=4)
        pygame.draw.rect(self.screen, bd_col, badge_bg, width=1, border_radius=4)
        self.screen.blit(badge, badge.get_rect(center=badge_bg.center))

        if vehicle.rerouted_timer > 0:
            rr = self.font_car.render("REROUTED", True, COLOR_AMBER)
            self.screen.blit(rr, rr.get_rect(center=(vx, vy + 20)))
        elif vehicle.state == "exiting" and vehicle.exit_queue_state == "EXITING":
            ex_t = self.font_car.render("EXITING", True, COLOR_GREEN)
            self.screen.blit(ex_t, ex_t.get_rect(center=(vx, vy + 20)))
        elif vehicle.state == "exiting" and vehicle.exit_queue_pos > 0:
            q_col = COLOR_AMBER if vehicle.is_waiting else COLOR_ACCENT
            qt = self.font_car.render(f"EXIT #{vehicle.exit_queue_pos}", True, q_col)
            self.screen.blit(qt, qt.get_rect(center=(vx, vy + 20)))
        elif vehicle.is_waiting and vehicle.state != "parked":
            w_tag = (
                "NO ROUTE"
                if vehicle.wait_reason == "NO_ROUTE"
                else ("SIG WAIT" if vehicle.wait_reason == "SIGNAL" else "WAIT")
            )
            ws = self.font_car.render(w_tag, True, COLOR_RED)
            self.screen.blit(ws, ws.get_rect(center=(vx, vy + 20)))

    def _draw_dashboard_panels(self) -> None:
        assert self.screen is not None
        x0, w = 848, 416

        self._draw_scanner_panel(pygame.Rect(x0, 66, w, 164))
        self._draw_kpi_and_congestion(pygame.Rect(x0, 238, w, 168))
        self._draw_allocations_panel(pygame.Rect(x0, 414, w, 140))
        self._draw_history_panel(pygame.Rect(x0, 562, w, 122))

        controls = self.font_small.render(
            "[Space]Pause  [+/-]Speed  [S]Scen  [A]Auto  [M]CV  [E]Exit  [R]Reset",
            True,
            COLOR_TEXT_MUTED,
        )
        self.screen.blit(controls, controls.get_rect(center=(x0 + w // 2, 697)))

    def _draw_scanner_panel(self, rect: pygame.Rect) -> None:
        assert self.screen is not None
        pygame.draw.rect(self.screen, COLOR_CARD_BG, rect, border_radius=12)
        pygame.draw.rect(self.screen, COLOR_BORDER, rect, width=1, border_radius=12)

        self.screen.blit(self.font_section.render("ARUCO & CV PIPELINE SCANNER", True, COLOR_TEXT), (rect.x + 14, rect.y + 8))

        snap = self._latest_cv
        if self.webcam is None:
            badge_txt, badge_col = "DISABLED", COLOR_TEXT_MUTED
        elif not snap.is_active and snap.status_text != "Starting webcam...":
            badge_txt, badge_col = "OFFLINE", COLOR_RED
        elif snap.is_warming_up:
            badge_txt, badge_col = "WARMING UP", COLOR_AMBER
        else:
            badge_txt, badge_col = "LIVE", COLOR_GREEN

        bs = self.font_tiny.render(badge_txt, True, badge_col)
        bbox = pygame.Rect(rect.right - bs.get_width() - 26, rect.y + 7, bs.get_width() + 16, 17)
        pygame.draw.rect(self.screen, COLOR_CARD_ELEVATED, bbox, border_radius=8)
        pygame.draw.rect(self.screen, badge_col, bbox, width=1, border_radius=8)
        self.screen.blit(bs, bs.get_rect(center=bbox.center))

        cam_box = pygame.Rect(rect.x + 14, rect.y + 31, 204, 112)
        pygame.draw.rect(self.screen, COLOR_APP_BG, cam_box, border_radius=8)
        self._draw_webcam_preview(cam_box)
        pygame.draw.rect(self.screen, COLOR_BORDER_LIGHT, cam_box, width=1, border_radius=8)

        info = pygame.Rect(cam_box.right + 10, cam_box.y, rect.right - cam_box.right - 24, 112)
        pygame.draw.rect(self.screen, COLOR_CARD_ELEVATED, info, border_radius=8)
        pygame.draw.rect(self.screen, COLOR_BORDER, info, width=1, border_radius=8)

        self.screen.blit(self.font_tiny.render("DETECTED MARKER", True, COLOR_TEXT_MUTED), (info.x + 9, info.y + 6))
        id_str = f"ID: {self._visible_marker_ids[0]:02d}" if self._visible_marker_ids else "ID: --"
        id_col = COLOR_ACCENT if self._visible_marker_ids else COLOR_TEXT_SEC
        self.screen.blit(self.font_marker_id.render(id_str, True, id_col), (info.x + 9, info.y + 19))

        self.screen.blit(self.font_tiny.render("STATUS", True, COLOR_TEXT_MUTED), (info.x + 9, info.y + 44))
        det_str = self._truncate_text(self.font_small, self._scanner_detail, info.width - 16)
        self.screen.blit(self.font_small.render(det_str, True, COLOR_TEXT), (info.x + 9, info.y + 58))

        cal_s = "Cal:Y" if snap.has_calibration else "Cal:N"
        hom_s = "Hom:Y" if snap.has_homography else "Hom:N"
        self.screen.blit(
            self.font_small.render(f"{cal_s} | {hom_s} | Trk:{len(snap.tracks)}", True, COLOR_TEXT_SEC),
            (info.x + 9, info.y + 84),
        )

        prep_str = (
            f"Preproc[P]:{snap.preprocess_mode.upper()}  •  Flow:{snap.flow_magnitude_px:.1f}px  •  CV FPS:{snap.cv_fps:.1f}"
        )
        self.screen.blit(self.font_tiny.render(prep_str, True, COLOR_TEXT_MUTED), (rect.x + 14, rect.bottom - 16))

    def _draw_webcam_preview(self, cam_box: pygame.Rect) -> None:
        assert self.screen is not None
        if self.webcam is None:
            msg = self.font_small.render("Webcam disabled", True, COLOR_TEXT_MUTED)
            self.screen.blit(msg, msg.get_rect(center=cam_box.center))
            return

        snap = self._latest_cv
        frame = snap.cv_composite_frame if snap.cv_composite_frame is not None else snap.original_frame
        if frame is None:
            col = COLOR_TEXT_MUTED if snap.is_active or snap.status_text == "Starting webcam..." else COLOR_RED
            msg = self.font_small.render(self._truncate_text(self.font_small, snap.status_text, cam_box.width - 14), True, col)
            self.screen.blit(msg, msg.get_rect(center=cam_box.center))
            return

        resized = cv2.resize(frame, (cam_box.width, cam_box.height))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        surf = pygame.image.frombuffer(rgb.tobytes(), (cam_box.width, cam_box.height), "RGB")
        self.screen.blit(surf, cam_box.topleft)

    def _draw_kpi_and_congestion(self, rect: pygame.Rect) -> None:
        assert self.screen is not None
        card_w = (rect.width - 16) // 3
        card_h = 52
        m = self.manager.metrics
        kpis = [
            ("AVAIL / OCC", f"{self.manager.available_count} / {self.manager.occupied_count}", COLOR_GREEN),
            ("OCCUPANCY", f"{self.manager.occupancy_pct:.0f}% ({self.manager.registered_count})", COLOR_ACCENT),
            ("MOVING / WAIT", f"{self.manager.moving_count} / {self.manager.waiting_count}", COLOR_AMBER),
            ("ENT / EXIT Q", f"{self.manager.entrance_queue_len} / {self.manager.exit_queue_len}", COLOR_RED),
            ("SERVED", f"{m.total_vehicles_served} (Rr:{m.reroute_count})", COLOR_ACCENT),
            ("AVG WAIT / TRV", f"{m.avg_waiting_time_s:.1f}s / {m.avg_travel_time_s:.1f}s", COLOR_TEXT),
        ]

        for idx, (label, value, accent) in enumerate(kpis):
            col, row = idx % 3, idx // 3
            cx = rect.x + col * (card_w + 8)
            cy = rect.y + row * (card_h + 7)
            c_rect = pygame.Rect(cx, cy, card_w, card_h)
            pygame.draw.rect(self.screen, COLOR_CARD_BG, c_rect, border_radius=9)
            pygame.draw.rect(self.screen, COLOR_BORDER, c_rect, width=1, border_radius=9)
            pygame.draw.rect(self.screen, accent, (cx + 1, cy + 9, 3, card_h - 18), border_radius=2)
            self.screen.blit(self.font_tiny.render(label, True, COLOR_TEXT_MUTED), (cx + 10, cy + 7))
            self.screen.blit(self.font_kpi.render(value, True, COLOR_TEXT), (cx + 10, cy + 23))

        cong_rect = pygame.Rect(rect.x, rect.y + 122, rect.width, 44)
        pygame.draw.rect(self.screen, COLOR_CARD_BG, cong_rect, border_radius=9)
        pygame.draw.rect(self.screen, COLOR_BORDER, cong_rect, width=1, border_radius=9)

        summary = self.manager.get_congestion_summary()
        pct = int(summary["overall_pct"])
        level = str(summary["level"])
        busiest = summary["busiest_segment"]
        busiest_pct = int(summary["busiest_pct"])
        cong_col = COLOR_RED if level == "HIGH" else (COLOR_AMBER if level == "MODERATE" else COLOR_GREEN)

        self.screen.blit(self.font_tiny.render("TRAFFIC CONGESTION", True, COLOR_TEXT_MUTED), (cong_rect.x + 12, cong_rect.y + 7))
        detail = f"{busiest} ({busiest_pct}%)" if busiest else "Roads Clear"
        self.screen.blit(self.font_tiny.render(detail, True, COLOR_TEXT_SEC), (cong_rect.x + 132, cong_rect.y + 7))
        status_s = self.font_small.render(f"{level} • {pct}%", True, cong_col)
        self.screen.blit(status_s, (cong_rect.right - status_s.get_width() - 12, cong_rect.y + 6))

        bar = pygame.Rect(cong_rect.x + 12, cong_rect.y + 28, cong_rect.width - 24, 6)
        pygame.draw.rect(self.screen, COLOR_CARD_ELEVATED, bar, border_radius=3)
        fw = max(8, int(bar.width * pct / 100)) if pct > 0 else 12
        pygame.draw.rect(self.screen, cong_col, (bar.x, bar.y, fw, bar.height), border_radius=3)

    def _draw_allocations_panel(self, rect: pygame.Rect) -> None:
        assert self.screen is not None
        pygame.draw.rect(self.screen, COLOR_CARD_BG, rect, border_radius=12)
        pygame.draw.rect(self.screen, COLOR_BORDER, rect, width=1, border_radius=12)

        self.screen.blit(self.font_section.render("VEHICLE ALLOCATIONS", True, COLOR_TEXT), (rect.x + 14, rect.y + 9))

        sel_v = self.manager.vehicles.get(self.selected_vehicle_id) if self.selected_vehicle_id is not None else None
        if sel_v is not None and sel_v.state == "parked":
            c_btn = pygame.Rect(rect.right - 224, rect.y + 6, 80, 20)
            pygame.draw.rect(self.screen, COLOR_RED_BG, c_btn, border_radius=6)
            pygame.draw.rect(self.screen, COLOR_RED, c_btn, width=1, border_radius=6)
            ct = self.font_tiny.render(f"EXIT {sel_v.display_label}", True, COLOR_RED)
            self.screen.blit(ct, ct.get_rect(center=c_btn.center))
            self._confirm_sel_exit_rect = c_btn
            clr_btn = pygame.Rect(c_btn.x - 34, rect.y + 6, 30, 20)
            pygame.draw.rect(self.screen, COLOR_CARD_ELEVATED, clr_btn, border_radius=6)
            pygame.draw.rect(self.screen, COLOR_BORDER, clr_btn, width=1, border_radius=6)
            clt = self.font_tiny.render("CLR", True, COLOR_TEXT_SEC)
            self.screen.blit(clt, clt.get_rect(center=clr_btn.center))
            self._clear_sel_rect = clr_btn
            sim_btn = pygame.Rect(clr_btn.x - 72, rect.y + 6, 66, 20)
        else:
            sim_btn = pygame.Rect(rect.right - 232, rect.y + 6, 68, 20)
        # + SIM [N] test vehicle button
        pygame.draw.rect(self.screen, COLOR_ACCENT_DIM, sim_btn, border_radius=6)
        pygame.draw.rect(self.screen, COLOR_ACCENT, sim_btn, width=1, border_radius=6)
        sb_lbl = self.font_tiny.render("+ SIM [N]", True, COLOR_ACCENT)
        self.screen.blit(sb_lbl, sb_lbl.get_rect(center=sim_btn.center))
        self._spawn_btn_rect = sim_btn

        if self.manager.parked_count > 0 and self._confirm_sel_exit_rect is None:
            btn_rect = pygame.Rect(rect.right - 156, rect.y + 6, 86, 20)
            pygame.draw.rect(self.screen, COLOR_RED_BG, btn_rect, border_radius=6)
            pygame.draw.rect(self.screen, COLOR_RED, btn_rect, width=1, border_radius=6)
            btn_lbl = self.font_tiny.render("EXIT OLDEST", True, COLOR_RED)
            self.screen.blit(btn_lbl, btn_lbl.get_rect(center=btn_rect.center))
            self._exit_btn_rect = btn_rect

        cnt = self.font_tiny.render(f"{self.manager.registered_count}/{self.manager.total_slots}", True, COLOR_ACCENT)
        self.screen.blit(cnt, (rect.right - cnt.get_width() - 12, rect.y + 11))
        pygame.draw.line(self.screen, COLOR_BORDER, (rect.x + 12, rect.y + 30), (rect.right - 12, rect.y + 30), 1)

        vehicles = self.manager.get_ordered_vehicles()
        if not vehicles:
            es = self.font_small.render("Present an ArUco marker or press [N] to test.", True, COLOR_TEXT_MUTED)
            self.screen.blit(es, es.get_rect(center=(rect.centerx, rect.y + 82)))
            return

        col_w = (rect.width - 36) // 2
        for idx, v in enumerate(vehicles[:12]):
            col, row = idx // 6, idx % 6
            rx = rect.x + 14 + col * (col_w + 8)
            ry = rect.y + 36 + row * 16
            row_rect = pygame.Rect(rx - 2, ry, col_w, 15)
            self._alloc_hitboxes[v.vehicle_id] = row_rect
            if v.vehicle_id == self.selected_vehicle_id or self._hovered_vehicle_id == v.vehicle_id:
                pygame.draw.rect(self.screen, COLOR_CARD_ELEVATED, row_rect, border_radius=4)
                if v.vehicle_id == self.selected_vehicle_id:
                    pygame.draw.rect(self.screen, (250, 204, 21), row_rect, width=1, border_radius=4)

            pygame.draw.circle(self.screen, v.color, (rx + 5, ry + 7), 4)
            v_lbl = self.font_small.render(f"{v.display_label} -> {v.assigned_slot_id}", True, COLOR_TEXT)
            self.screen.blit(v_lbl, (rx + 14, ry))

            if v.state == "parked":
                ex_btn = pygame.Rect(rx + col_w - 36, ry + 1, 34, 13)
                pygame.draw.rect(self.screen, COLOR_RED_BG, ex_btn, border_radius=3)
                pygame.draw.rect(self.screen, COLOR_RED, ex_btn, width=1, border_radius=3)
                eb_t = self.font_car.render("EXIT", True, COLOR_RED)
                self.screen.blit(eb_t, eb_t.get_rect(center=ex_btn.center))
                self._alloc_exit_hitboxes[v.vehicle_id] = ex_btn
            else:
                if v.state == "exiting":
                    st_txt = f"Q#{v.exit_queue_pos}" if v.exit_queue_pos > 0 and v.exit_queue_state != "EXITING" else "EXIT"
                    st_col = COLOR_GREEN if v.exit_queue_state == "EXITING" else COLOR_AMBER
                elif v.is_waiting:
                    st_txt, st_col = "WAIT", COLOR_RED
                else:
                    st_txt, st_col = "MOV", COLOR_ACCENT
                st_s = self.font_tiny.render(st_txt, True, st_col)
                self.screen.blit(st_s, (rx + col_w - st_s.get_width() - 4, ry + 1))

    def _draw_history_panel(self, rect: pygame.Rect) -> None:
        assert self.screen is not None
        pygame.draw.rect(self.screen, COLOR_CARD_BG, rect, border_radius=12)
        pygame.draw.rect(self.screen, COLOR_BORDER, rect, width=1, border_radius=12)

        self.screen.blit(self.font_section.render("ALLOCATION & EVENT HISTORY", True, COLOR_TEXT), (rect.x + 14, rect.y + 8))
        pygame.draw.line(self.screen, COLOR_BORDER, (rect.x + 12, rect.y + 27), (rect.right - 12, rect.y + 27), 1)

        y_off = rect.y + 32
        alloc = self.manager.last_allocation
        if alloc is not None:
            alloc_str = self._truncate_text(self.font_small, f"Alloc {alloc.display_label}: {alloc.explanation}", rect.width - 24)
            self.screen.blit(self.font_small.render(alloc_str, True, COLOR_ACCENT), (rect.x + 12, y_off))
            y_off += 18

        level_colors = {
            "assigned": COLOR_ACCENT,
            "parked": COLOR_GREEN,
            "exit": COLOR_RED,
            "reroute": COLOR_AMBER,
            "warning": COLOR_RED,
            "reset": COLOR_AMBER,
            "info": COLOR_TEXT_SEC,
        }
        max_rows = 4 if alloc is None else 3
        for idx, entry in enumerate(self.manager.event_history[:max_rows]):
            ry = y_off + idx * 17
            pygame.draw.circle(self.screen, level_colors.get(entry.level, COLOR_TEXT_SEC), (rect.x + 18, ry + 7), 3)
            self.screen.blit(self.font_tiny.render(entry.timestamp, True, COLOR_TEXT_MUTED), (rect.x + 26, ry + 1))
            msg_str = self._truncate_text(self.font_small, entry.message, rect.width - 92)
            self.screen.blit(self.font_small.render(msg_str, True, COLOR_TEXT), (rect.x + 76, ry))


def run_simulation(camera_index: int = config.CAMERA_INDEX, use_webcam: bool = True) -> None:
    """Entry point to launch the complete Smart Parking Digital Twin."""
    sim = ParkingSimulator(camera_index=camera_index, use_webcam=use_webcam)
    sim.run()


if __name__ == "__main__":
    run_simulation()
