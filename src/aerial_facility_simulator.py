"""
Mode 2: Aerial-Image-Based Intelligent Parking & Traffic Digital Twin Simulator.

Uses the REAL extracted aerial photograph (assets/aerial/parking_facility_aoi.jpg)
as the simulation canvas while reusing ParkingManager, PathPlanner (NetworkX),
CollisionManager (OBB + spacing), TrafficSignalManager, SimulationMetrics, and
the Webcam/Video CV identification pipeline with preserved aspect ratio.
"""

import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pygame

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.aerial_image_manager import get_aerial_image_info
from src.aoi_detector import AOIExtractionResult
from src.cv_monitor import build_aerial_infrastructure_stages, render_cv_monitor_tab
from src.occupancy_detector import slot_rois_from_parking_slots
from src.parking_manager import ALL_SCENARIOS, ParkingManager, ParkingSlot, Vehicle
from src.path_planner import (
    ALL_ROUTING_MODES,
    ROUTING_MODE_CONGESTION,
    ROUTING_MODE_SAFEST,
    ROUTING_MODE_SHORTEST,
)
from src.simulator import CVFrameOutput, WebcamFeed
from src.spatial_mapper import (
    SpatialMapper,
    build_aerial_aoi_corners,
)
from src.traffic_signal import SIGNAL_GREEN, SIGNAL_YELLOW
from src.vehicle_marker_manager import is_valid_vehicle_id

# Dark technical palette consistent with Mode 1
COLOR_BG = (11, 17, 32)
COLOR_HEADER = (13, 21, 38)
COLOR_CARD = (19, 28, 46)
COLOR_ELEV = (26, 37, 59)
COLOR_BORDER = (38, 52, 77)
COLOR_BORDER_LT = (56, 75, 108)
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
COLOR_SLATE = (148, 163, 184)


class AerialParkingSimulator:
    """Interactive Digital Twin overlaid strictly onto the extracted aerial AOI image."""

    def __init__(
        self,
        camera_index: int = config.CAMERA_INDEX,
        use_webcam: bool = True,
        headless: bool = False,
        video_path: Optional[Path] = None,
        capture_factory=None,
        spatial_mapper: Optional[SpatialMapper] = None,
    ) -> None:
        self.camera_index = camera_index
        self.use_webcam = use_webcam
        self.headless = headless
        self.video_path = video_path
        self.capture_factory = capture_factory

        # Verify aerial photograph & extracted JSONs exist
        info = get_aerial_image_info()
        if not info.is_valid:
            raise FileNotFoundError(
                f"{info.message}. Run Aerial Digital Twin — Automatic Mode (Option 2)."
            )
        if not config.AERIAL_AOI_FILE.exists():
            raise FileNotFoundError(
                f"Extracted AOI image missing ({config.AERIAL_AOI_FILE}). Run Aerial Digital Twin — Automatic Mode (Option 2)."
            )
        if not config.PARKING_LAYOUT_FILE.exists() or not config.ROAD_NETWORK_FILE.exists():
            raise FileNotFoundError(
                "Missing extracted parking_layout.json or road_network.json. Run Aerial Digital Twin — Automatic Mode (Option 2)."
            )

        self.aoi_bgr = cv2.imread(str(config.AERIAL_AOI_FILE))
        if self.aoi_bgr is None:
            raise FileNotFoundError(f"Unable to read extracted AOI image: {config.AERIAL_AOI_FILE}")
        self.aoi_h, self.aoi_w = self.aoi_bgr.shape[:2]

        self.aruco_overview_bgr = cv2.imread(str(config.AERIAL_ARUCO_FILE))
        self.manager = ParkingManager.from_aerial_facility()
        self._source_dims = (int(info.width), int(info.height))

        aoi_corners = build_aerial_aoi_corners(self.aoi_w, self.aoi_h)
        self.spatial_mapper: SpatialMapper = (
            spatial_mapper
            if spatial_mapper is not None
            else SpatialMapper(
                auto_load=True,
                config_path=config.SPATIAL_AOI_CONFIG_FILE,
                target_corners=aoi_corners,
                target_bounds=(0.0, 0.0, float(self.aoi_w), float(self.aoi_h)),
                target_space="aerial_aoi",
                expected_aoi_dims=(self.aoi_w, self.aoi_h),
                expected_source_dims=self._source_dims,
            )
        )
        self._aerial_slot_rois = slot_rois_from_parking_slots(self.manager.slots)

        self.webcam: Optional[WebcamFeed] = None
        self.show_cv_monitor: bool = False
        self.cv_monitor_tab: int = 0
        self.show_overview_pip: bool = False
        self._cv_stages: Dict[str, np.ndarray] = {}
        self._cv_window_open: bool = False

        # Runtime state & confirmation tracking (never register facility IDs 40..43!)
        self.paused: bool = False
        self.sim_speed: float = 1.0
        self._speed_options: Tuple[float, ...] = (1.0, 2.0, 4.0)
        self._speed_idx: int = 0

        self._last_frame_seq: int = -1
        self._marker_confidence: Dict[int, int] = {}
        self._visible_marker_ids: List[int] = []
        self._scanner_detail: str = "Scanning for vehicle markers..."
        self._latest_cv: CVFrameOutput = CVFrameOutput(
            status_text="Video stream" if video_path else ("Webcam disabled" if not use_webcam else "Starting webcam...")
        )

        # Preserve aspect ratio cleanly while keeping both AOI & any exterior road apron inside panel
        self.view_panel = (16, 64, 824, 640)
        pad = 16
        max_w = self.view_panel[2] - 2 * pad
        max_h = self.view_panel[3] - 42 - pad

        node_pts = [
            data["pos"]
            for _, data in self.manager.planner.graph.nodes(data=True)
            if "pos" in data
        ]
        min_nx = min((p[0] for p in node_pts), default=0.0)
        max_nx = max((p[0] for p in node_pts), default=float(self.aoi_w))
        min_ny = min((p[1] for p in node_pts), default=0.0)
        max_ny = max((p[1] for p in node_pts), default=float(self.aoi_h))

        apron_pad = max(24.0, self.manager.collision_manager.vehicle_width_px * 1.15)
        self._world_min_x = min(0.0, min_nx - apron_pad)
        self._world_max_x = max(float(self.aoi_w), max_nx + apron_pad)
        self._world_min_y = min(0.0, min_ny - apron_pad)
        self._world_max_y = max(float(self.aoi_h), max_ny + apron_pad)
        self._has_apron = (
            self._world_min_x < -1.0
            or self._world_max_x > self.aoi_w + 1.0
            or self._world_min_y < -1.0
            or self._world_max_y > self.aoi_h + 1.0
        )

        world_w = max(1.0, self._world_max_x - self._world_min_x)
        world_h = max(1.0, self._world_max_y - self._world_min_y)
        self.scale = min(max_w / world_w, max_h / world_h)

        world_disp_w = world_w * self.scale
        world_disp_h = world_h * self.scale
        world_left = self.view_panel[0] + (self.view_panel[2] - world_disp_w) * 0.5
        world_top = self.view_panel[1] + 34 + (max_h - world_disp_h) * 0.5

        self.disp_x0 = int(round(world_left + (0.0 - self._world_min_x) * self.scale))
        self.disp_y0 = int(round(world_top + (0.0 - self._world_min_y) * self.scale))
        self.disp_w = int(round(self.aoi_w * self.scale))
        self.disp_h = int(round(self.aoi_h * self.scale))
        self._world_rect = pygame.Rect(
            int(round(world_left)),
            int(round(world_top)),
            int(round(world_disp_w)),
            int(round(world_disp_h)),
        )

        # Hitboxes
        self._slot_hitboxes: Dict[int, pygame.Rect] = {}
        self._vehicle_map_hitboxes: Dict[int, pygame.Rect] = {}
        self._vehicle_row_hitboxes: Dict[int, pygame.Rect] = {}
        self._vehicle_exit_hitboxes: Dict[int, pygame.Rect] = {}
        self._vehicle_cancel_hitboxes: Dict[int, pygame.Rect] = {}
        self._road_hitboxes: Dict[str, List[pygame.Rect]] = {}
        self._btns: Dict[str, pygame.Rect] = {}
        self.selected_vehicle_id: Optional[int] = None
        self.show_route_debug: bool = False
        self.show_cv_overlays: bool = False
        self._vehicle_scroll: int = 0
        self._hovered_vehicle_id: Optional[int] = None
        self._hovered_segment_id: Optional[str] = None
        self._bg_surface: Optional[pygame.Surface] = None
        self._overview_surface: Optional[pygame.Surface] = None

        if not self.headless:
            pygame.init()
            pygame.display.set_caption("Aerial-Image-Based Intelligent Parking Digital Twin (Mode 2)")
            self.screen = pygame.display.set_mode((config.SIM_WINDOW_WIDTH, config.SIM_WINDOW_HEIGHT))
            self.clock = pygame.time.Clock()
            self._init_fonts()
            self._prepare_surfaces()
        else:
            self.screen = None
            self.clock = None

    def _init_fonts(self) -> None:
        self.font_title = pygame.font.SysFont("segoeui", 16, bold=True)
        self.font_section = pygame.font.SysFont("segoeui", 12, bold=True)
        self.font_body = pygame.font.SysFont("segoeui", 12)
        self.font_small = pygame.font.SysFont("segoeui", 11)
        self.font_tiny = pygame.font.SysFont("segoeui", 10, bold=True)
        self.font_kpi = pygame.font.SysFont("segoeui", 16, bold=True)
        self.font_car = pygame.font.SysFont("segoeui", 9, bold=True)

    def _prepare_surfaces(self) -> None:
        resized = cv2.resize(self.aoi_bgr, (self.disp_w, self.disp_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        self._bg_surface = pygame.image.frombuffer(rgb.tobytes(), (self.disp_w, self.disp_h), "RGB").convert()

        if self.aruco_overview_bgr is not None:
            ow, oh = 240, 160
            ov = cv2.resize(self.aruco_overview_bgr, (ow, oh), interpolation=cv2.INTER_AREA)
            ov_rgb = cv2.cvtColor(ov, cv2.COLOR_BGR2RGB)
            self._overview_surface = pygame.image.frombuffer(ov_rgb.tobytes(), (ow, oh), "RGB").convert()

    def aoi_to_screen(self, x: float, y: float) -> Tuple[int, int]:
        return (
            int(round(self.disp_x0 + x * self.scale)),
            int(round(self.disp_y0 + y * self.scale)),
        )

    def process_detected_markers(self, detected_ids: List[int]) -> None:
        """Identify vehicles strictly from Vehicle ID range [0..39], ignoring refs 40-43 & landmarks 44-49."""
        vehicle_ids = [vid for vid in detected_ids if is_valid_vehicle_id(vid)]
        self._visible_marker_ids = list(vehicle_ids)
        detected_set = set(vehicle_ids)

        for vid in detected_set:
            self._marker_confidence[vid] = min(
                config.MARKER_CONFIRM_FRAMES, self._marker_confidence.get(vid, 0) + 1
            )
        for vid in list(self._marker_confidence.keys()):
            if vid not in detected_set:
                new_val = self._marker_confidence[vid] - 1
                if new_val <= 0:
                    del self._marker_confidence[vid]
                else:
                    self._marker_confidence[vid] = new_val

        if not vehicle_ids:
            self._scanner_detail = "Scanning for vehicle markers..."
            return

        primary = vehicle_ids[0]
        for vid in vehicle_ids:
            conf = self._marker_confidence.get(vid, 0)
            if conf >= config.MARKER_CONFIRM_FRAMES:
                if vid in self.manager.vehicles:
                    if vid == primary:
                        v = self.manager.vehicles[vid]
                        self._scanner_detail = (
                            f"Exiting ({v.assigned_slot_id})" if v.state == "exiting" else f"Registered ({v.assigned_slot_id})"
                        )
                elif self.manager.is_vehicle_queued(vid):
                    if vid == primary:
                        self._scanner_detail = "Queued at ENTRANCE"
                else:
                    ok, msg = self.manager.register_vehicle(vid, source="CAM")
                    if ok:
                        print(f"[AERIAL TWIN] {msg}")
                        if vid == primary:
                            self._scanner_detail = "Registered & routed"
                    elif vid == primary:
                        self._scanner_detail = "Lot full / blocked"
            elif vid == primary:
                self._scanner_detail = f"Confirming ({conf}/{config.MARKER_CONFIRM_FRAMES})..."

    def _cycle_routing_mode(self) -> str:
        cur = self.manager.routing_mode
        idx = ALL_ROUTING_MODES.index(cur) if cur in ALL_ROUTING_MODES else 0
        nxt = ALL_ROUTING_MODES[(idx + 1) % len(ALL_ROUTING_MODES)]
        return self.manager.set_routing_mode(nxt)

    def handle_click(self, pos: Tuple[int, int]) -> bool:
        for action, rect in self._btns.items():
            if rect.collidepoint(pos):
                if action == "pause":
                    self.paused = not self.paused
                elif action == "speed":
                    self._speed_idx = (self._speed_idx + 1) % len(self._speed_options)
                    self.sim_speed = self._speed_options[self._speed_idx]
                elif action == "scenario":
                    idx = ALL_SCENARIOS.index(self.manager.scenario) if self.manager.scenario in ALL_SCENARIOS else 0
                    self.manager.set_scenario(ALL_SCENARIOS[(idx + 1) % len(ALL_SCENARIOS)])
                elif action == "route_mode":
                    self._cycle_routing_mode()
                elif action == "debug":
                    self.show_route_debug = not self.show_route_debug
                elif action == "cv_ov":
                    self.show_cv_overlays = not self.show_cv_overlays
                elif action == "auto":
                    self.manager.auto_traffic_enabled = not self.manager.auto_traffic_enabled
                elif action == "cv":
                    self.toggle_cv_monitor()
                elif action == "overview":
                    self.show_overview_pip = not self.show_overview_pip
                elif action == "signal":
                    for sig in self.manager.signal_manager.get_all_signals():
                        sig.force_phase_shift()
                elif action == "reset":
                    self._perform_reset()
                elif action == "spawn":
                    self.manager.spawn_synthetic_vehicle()
                elif action == "exit_oldest":
                    ok, msg = self.manager.exit_oldest_parked()
                    if ok:
                        print(f"[AERIAL TWIN] {msg}")
                elif action == "confirm_sel_exit" and self.selected_vehicle_id is not None:
                    ok, msg = self.manager.request_vehicle_exit(self.selected_vehicle_id)
                    if ok:
                        print(f"[AERIAL TWIN] {msg}")
                elif action == "cancel_sel_exit" and self.selected_vehicle_id is not None:
                    ok, msg = self.manager.cancel_vehicle_exit(self.selected_vehicle_id)
                    if ok:
                        print(f"[AERIAL TWIN] {msg}")
                elif action == "clear_sel":
                    self.selected_vehicle_id = None
                elif action == "scroll_up":
                    self._vehicle_scroll = max(0, self._vehicle_scroll - 1)
                elif action == "scroll_down":
                    max_s = max(0, len(self.manager.vehicles) - 5)
                    self._vehicle_scroll = min(max_s, self._vehicle_scroll + 1)
                return True

        # Per-row explicit individual EXIT & CANCEL buttons (only affect that specific vehicle_id!)
        for vid, rect in self._vehicle_exit_hitboxes.items():
            if rect.collidepoint(pos):
                self.selected_vehicle_id = vid
                ok, msg = self.manager.request_vehicle_exit(vid)
                if ok:
                    print(f"[AERIAL TWIN] {msg}")
                return True

        for vid, rect in self._vehicle_cancel_hitboxes.items():
            if rect.collidepoint(pos):
                self.selected_vehicle_id = vid
                ok, msg = self.manager.cancel_vehicle_exit(vid)
                if ok:
                    print(f"[AERIAL TWIN] {msg}")
                return True

        # Clicking a vehicle row in dashboard selects it cleanly
        for vid, rect in self._vehicle_row_hitboxes.items():
            if rect.collidepoint(pos):
                self.selected_vehicle_id = vid
                return True

        # Clicking a vehicle or its bay on the aerial map selects it WITHOUT auto-triggering exit
        for vid, rect in self._vehicle_map_hitboxes.items():
            if rect.collidepoint(pos):
                self.selected_vehicle_id = vid
                return True
        for vid, rect in self._slot_hitboxes.items():
            if rect.collidepoint(pos):
                self.selected_vehicle_id = vid
                return True

        for seg_id, rects in self._road_hitboxes.items():
            for rect in rects:
                if rect.collidepoint(pos):
                    self.manager.toggle_road_blockage(seg_id)
                    return True

        if self._world_rect.collidepoint(pos):
            self.selected_vehicle_id = None
        return False

    def toggle_cv_monitor(self) -> bool:
        self.show_cv_monitor = not self.show_cv_monitor
        if self.show_cv_monitor and not self._cv_stages:
            self._cv_stages = build_aerial_infrastructure_stages()
        if not self.show_cv_monitor and self._cv_window_open:
            cv2.destroyWindow("CV Pipeline Monitor (Mode 2)")
            self._cv_window_open = False
        return self.show_cv_monitor

    def _perform_reset(self) -> None:
        self.manager.reset()
        self.selected_vehicle_id = None
        self._vehicle_scroll = 0
        self._marker_confidence.clear()
        self._visible_marker_ids.clear()
        self._scanner_detail = "Facility reset — scanning..."
        if self.webcam is not None:
            self.webcam.request_reset()

    def _build_monitor_telemetry(self) -> Dict[str, object]:
        s = self._latest_cv
        return {
            "webcam_attached": self.webcam is not None,
            "cam_active": s.is_active,
            "has_homography": s.has_homography,
            "has_3d_cal": s.has_calibration,
            "cam_res": s.camera_resolution,
            "aoi_dims": (self.aoi_w, self.aoi_h),
            "reproj_err_px": s.spatial_error_px,
            "cal_msg": s.calibration_message,
            "tracks": s.tracks,
            "vehicles": [v for v in self.manager.get_ordered_vehicles() if v.source == "CAM"],
            "alerts": list(self.manager.cv_mismatch_alerts),
            "lifecycles": list(self.manager.completed_lifecycles),
        }

    def step(self, dt: float) -> None:
        if self.webcam is not None:
            snap = self.webcam.get_latest_snapshot()
            self._latest_cv = snap
            if snap.is_warming_up and snap.is_active:
                self._scanner_detail = "Stabilizing feed..."
            elif snap.frame_seq != self._last_frame_seq:
                self._last_frame_seq = snap.frame_seq
                self.process_detected_markers(snap.detected_ids)
                if snap.occupancy:
                    self.manager.sync_cv_occupancy(snap.occupancy)
                self.manager.sync_cv_vehicle_observations(
                    snap.tracks,
                    has_valid_homography=snap.has_homography,
                    frame_seq=snap.frame_seq,
                    infra_detections=snap.infra_detections,
                    spatial_mapper=self.spatial_mapper,
                )

        if not self.paused:
            self.manager.update_vehicles(dt * self.sim_speed)

    def _update_cv_monitor(self) -> None:
        if self.headless or not self.show_cv_monitor:
            return
        if not self._cv_stages:
            self._cv_stages = build_aerial_infrastructure_stages()
        s = self._latest_cv
        occ_txt = f"Photo:{self.manager.occupied_count} Occ | {self.manager.available_count} Avail | {self.manager.unknown_count} Unk"
        canvas = render_cv_monitor_tab(
            self.cv_monitor_tab,
            self._cv_stages,
            live_frame=s.original_frame,
            live_comp=s.cv_composite_frame,
            live_flow=s.flow_vis_frame,
            live_fg=s.fg_mask_frame,
            occ_summary_text=occ_txt,
            telemetry=self._build_monitor_telemetry(),
        )
        cv2.imshow("CV Pipeline Monitor (Mode 2)", canvas)
        k = cv2.waitKey(1) & 0xFF
        if ord("0") <= k <= ord("6"):
            self.cv_monitor_tab = k - ord("0")
        self._cv_window_open = True

    def run(self) -> None:
        if self.use_webcam:
            factory = self.capture_factory
            if factory is None and self.video_path is not None:
                vpath = str(self.video_path)
                factory = lambda: cv2.VideoCapture(vpath)
            self.webcam = WebcamFeed(
                camera_index=self.camera_index,
                capture_factory=factory,
                spatial_mapper=self.spatial_mapper,
                slot_rois=self._aerial_slot_rois,
                aoi_dimensions=(self.aoi_w, self.aoi_h),
                source_dimensions=self._source_dims,
                entrance_pos=self.manager.entrance_pos,
                exit_pos=self.manager.exit_pos,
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
                        self._hovered_vehicle_id = None
                        self._hovered_segment_id = None
                        for vid, rect in (
                            list(self._vehicle_map_hitboxes.items())
                            + list(self._vehicle_row_hitboxes.items())
                            + list(self._slot_hitboxes.items())
                        ):
                            if rect.collidepoint(event.pos):
                                self._hovered_vehicle_id = vid
                                break
                        if self._hovered_vehicle_id is None:
                            for sid, rects in self._road_hitboxes.items():
                                if any(r.collidepoint(event.pos) for r in rects):
                                    self._hovered_segment_id = sid
                                    break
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
                        elif event.key == pygame.K_m:
                            self.toggle_cv_monitor()
                        elif event.key == pygame.K_d:
                            self.show_route_debug = not self.show_route_debug
                        elif event.key == pygame.K_l:
                            self.show_cv_overlays = not self.show_cv_overlays
                        elif event.key == pygame.K_v:
                            self._cycle_routing_mode()
                        elif event.key == pygame.K_o:
                            self.show_overview_pip = not self.show_overview_pip
                        elif event.key == pygame.K_t:
                            for sig in self.manager.signal_manager.get_all_signals():
                                sig.force_phase_shift()
                        elif event.key == pygame.K_n:
                            self.manager.spawn_synthetic_vehicle()
                        elif event.key == pygame.K_a:
                            self.manager.auto_traffic_enabled = not self.manager.auto_traffic_enabled
                        elif event.key == pygame.K_s:
                            idx = ALL_SCENARIOS.index(self.manager.scenario) if self.manager.scenario in ALL_SCENARIOS else 0
                            self.manager.set_scenario(ALL_SCENARIOS[(idx + 1) % len(ALL_SCENARIOS)])
                        elif pygame.K_1 <= event.key <= pygame.K_6:
                            self.manager.set_scenario(ALL_SCENARIOS[event.key - pygame.K_1])
                        elif event.key == pygame.K_e:
                            if self.selected_vehicle_id is not None:
                                self.manager.request_vehicle_exit(self.selected_vehicle_id)
                            else:
                                self.manager.exit_oldest_parked()
                        elif event.key == pygame.K_r:
                            self._perform_reset()

                self.step(dt)
                self.render()
                pygame.display.flip()
                self._update_cv_monitor()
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
        self._vehicle_map_hitboxes.clear()
        self._vehicle_row_hitboxes.clear()
        self._vehicle_exit_hitboxes.clear()
        self._vehicle_cancel_hitboxes.clear()
        self._road_hitboxes.clear()
        self._btns.clear()
        if self.selected_vehicle_id is not None and self.selected_vehicle_id not in self.manager.vehicles:
            self.selected_vehicle_id = None

        self.screen.fill(COLOR_BG)
        self._draw_header()
        self._draw_aerial_facility_viewport()
        self._draw_dashboard()

    def _draw_header(self) -> None:
        assert self.screen is not None
        pygame.draw.rect(self.screen, COLOR_HEADER, (0, 0, config.SIM_WINDOW_WIDTH, config.SIM_HEADER_HEIGHT))
        pygame.draw.line(self.screen, COLOR_BORDER, (0, 53), (config.SIM_WINDOW_WIDTH, 53), 1)
        pygame.draw.rect(self.screen, COLOR_ACCENT, (14, 11, 4, 30), border_radius=2)
        self.screen.blit(self.font_title.render("AERIAL PARKING DIGITAL TWIN", True, COLOR_TEXT), (26, 7))
        self.screen.blit(
            self.font_small.render(f"AOI: {self.aoi_w}x{self.aoi_h}px • {self.manager.total_slots} Spaces", True, COLOR_TEXT_SEC),
            (26, 28),
        )

        def pill(key: str, x: int, w: int, txt: str, fg, bg, bd) -> int:
            r = pygame.Rect(x, 12, w, 28)
            pygame.draw.rect(self.screen, bg, r, border_radius=6)
            pygame.draw.rect(self.screen, bd, r, width=1, border_radius=6)
            ts = self.font_tiny.render(txt, True, fg)
            self.screen.blit(ts, ts.get_rect(center=r.center))
            self._btns[key] = r
            return x + w + 4

        r_mode_tags = {
            ROUTING_MODE_SHORTEST: "RTE:SHRT",
            ROUTING_MODE_CONGESTION: "RTE:CONG",
            ROUTING_MODE_SAFEST: "RTE:SAFE",
        }
        r_tag = r_mode_tags.get(self.manager.routing_mode, "RTE:CONG")
        bx = 276
        bx = pill("pause", bx, 56, "RESUME" if self.paused else "PAUSE", COLOR_AMBER if self.paused else COLOR_TEXT_SEC, COLOR_AMBER_BG if self.paused else COLOR_ELEV, COLOR_AMBER if self.paused else COLOR_BORDER)
        bx = pill("speed", bx, 32, f"{int(self.sim_speed)}x", COLOR_ACCENT, COLOR_ELEV, COLOR_BORDER_LT)
        bx = pill("scenario", bx, 88, f"SCEN:{self.manager.scenario[:5]}", COLOR_ACCENT, COLOR_ACCENT_DIM, COLOR_ACCENT)
        bx = pill("route_mode", bx, 72, f"{r_tag}[V]", COLOR_GREEN if self.manager.routing_mode == ROUTING_MODE_SHORTEST else COLOR_ACCENT, COLOR_ELEV, COLOR_BORDER_LT)
        bx = pill("auto", bx, 56, "AUTO:ON" if self.manager.auto_traffic_enabled else "AUTO:OFF", COLOR_GREEN if self.manager.auto_traffic_enabled else COLOR_TEXT_MUTED, COLOR_GREEN_BG if self.manager.auto_traffic_enabled else COLOR_ELEV, COLOR_GREEN if self.manager.auto_traffic_enabled else COLOR_BORDER)
        bx = pill("signal", bx, 48, "SIG[T]", COLOR_TEXT_SEC, COLOR_ELEV, COLOR_BORDER)
        bx = pill("debug", bx, 48, "DBG[D]", COLOR_AMBER if self.show_route_debug else COLOR_TEXT_SEC, COLOR_AMBER_BG if self.show_route_debug else COLOR_ELEV, COLOR_AMBER if self.show_route_debug else COLOR_BORDER)
        bx = pill("cv_ov", bx, 48, "TRJ[L]", COLOR_ACCENT if self.show_cv_overlays else COLOR_TEXT_SEC, COLOR_ACCENT_DIM if self.show_cv_overlays else COLOR_ELEV, COLOR_ACCENT if self.show_cv_overlays else COLOR_BORDER)
        cal_ok = self._latest_cv.has_homography or self.spatial_mapper.has_valid_homography
        r_cal = pygame.Rect(bx, 12, 60, 28)
        pygame.draw.rect(self.screen, COLOR_GREEN_BG if cal_ok else COLOR_ELEV, r_cal, border_radius=6)
        pygame.draw.rect(self.screen, COLOR_GREEN if cal_ok else COLOR_BORDER, r_cal, width=1, border_radius=6)
        ts_cal = self.font_tiny.render("CAL:OK" if cal_ok else "CAL:SCAN", True, COLOR_GREEN if cal_ok else COLOR_TEXT_MUTED)
        self.screen.blit(ts_cal, ts_cal.get_rect(center=r_cal.center))
        bx += 64
        bx = pill("overview", bx, 48, "AOI[O]", COLOR_ACCENT if self.show_overview_pip else COLOR_TEXT_SEC, COLOR_ACCENT_DIM if self.show_overview_pip else COLOR_ELEV, COLOR_ACCENT if self.show_overview_pip else COLOR_BORDER)
        bx = pill("cv", bx, 46, "CV[M]", COLOR_ACCENT if self.show_cv_monitor else COLOR_TEXT_SEC, COLOR_ACCENT_DIM if self.show_cv_monitor else COLOR_ELEV, COLOR_ACCENT if self.show_cv_monitor else COLOR_BORDER_LT)
        bx = pill("reset", bx, 48, "RST[R]", COLOR_TEXT_SEC, COLOR_ELEV, COLOR_BORDER)

        pill_w = config.SIM_WINDOW_WIDTH - bx - 12
        if pill_w > 60:
            pr = pygame.Rect(bx, 12, pill_w, 28)
            pygame.draw.rect(self.screen, COLOR_ELEV, pr, border_radius=14)
            pygame.draw.rect(self.screen, COLOR_BORDER_LT, pr, width=1, border_radius=14)
            st = self.manager.last_event_message[:38]
            ss = self.font_small.render(st, True, COLOR_TEXT)
            self.screen.blit(ss, ss.get_rect(midleft=(pr.x + 10, pr.centery)))

    def _draw_aerial_facility_viewport(self) -> None:
        assert self.screen is not None
        vx, vy, vw, vh = self.view_panel
        pygame.draw.rect(self.screen, COLOR_CARD, self.view_panel, border_radius=12)
        pygame.draw.rect(self.screen, COLOR_BORDER, self.view_panel, width=1, border_radius=12)

        self.screen.blit(self.font_section.render("EXTRACTED AERIAL PARKING AOI — LIVE OVERLAY", True, COLOR_TEXT), (vx + 16, vy + 11))

        # Status legend
        lx = vx + vw - 310
        for lbl, col in [("Avail", COLOR_GREEN), ("Res", COLOR_AMBER), ("Occ", COLOR_RED), ("Unk", COLOR_SLATE)]:
            pygame.draw.circle(self.screen, col, (lx, vy + 18), 4)
            self.screen.blit(self.font_small.render(lbl, True, COLOR_TEXT_SEC), (lx + 8, vy + 10))
            lx += 75

        if self._has_apron:
            pygame.draw.rect(self.screen, (36, 43, 56), self._world_rect, border_radius=8)
            pygame.draw.rect(self.screen, (72, 86, 110), self._world_rect, width=1, border_radius=8)

        # Draw crisp perimeter asphalt roadbeds strictly UNDERNEATH the aerial photo
        roadbed_w = max(20, int(round(self.manager.collision_manager.vehicle_width_px * 1.50 * self.scale)))
        for seg_id, lines in self.manager.planner.segment_geometries.items():
            for p1, p2 in lines:
                ext1 = p1[0] < 0 or p1[0] > self.aoi_w or p1[1] < 0 or p1[1] > self.aoi_h
                ext2 = p2[0] < 0 or p2[0] > self.aoi_w or p2[1] < 0 or p2[1] > self.aoi_h
                if ext1 or ext2:
                    s1 = self.aoi_to_screen(p1[0], p1[1])
                    s2 = self.aoi_to_screen(p2[0], p2[1])
                    pygame.draw.line(self.screen, (52, 60, 74), s1, s2, roadbed_w)

        if self._bg_surface is not None:
            self.screen.blit(self._bg_surface, (self.disp_x0, self.disp_y0))
            pygame.draw.rect(self.screen, COLOR_ACCENT_DIM, (self.disp_x0, self.disp_y0, self.disp_w, self.disp_h), width=1)

        # Draw extracted NetworkX road network + congestion/blockage overlays
        for seg_id, lines in self.manager.planner.segment_geometries.items():
            blocked = self.manager.planner.is_segment_blocked(seg_id)
            cong = self.manager.planner.segment_congestion.get(seg_id, 0.0)
            hovered = self._hovered_segment_id == seg_id
            col = COLOR_RED if blocked else (COLOR_RED if cong >= 0.7 else (COLOR_AMBER if cong >= 0.4 else (COLOR_ACCENT if cong > 0.08 else (96, 138, 186))))
            width = 4 if blocked or hovered else (3 if cong > 0.08 else 2)
            for p1, p2 in lines:
                s1 = self.aoi_to_screen(p1[0], p1[1])
                s2 = self.aoi_to_screen(p2[0], p2[1])
                pygame.draw.line(self.screen, col, s1, s2, width)
                rx, ry = min(s1[0], s2[0]) - 8, min(s1[1], s2[1]) - 8
                rw, rh = abs(s2[0] - s1[0]) + 16, abs(s2[1] - s1[1]) + 16
                self._road_hitboxes.setdefault(seg_id, []).append(pygame.Rect(rx, ry, rw, rh))

        # Highlight midpoints of blocked segments
        for seg_id in self.manager.planner.blocked_segments:
            lines = self.manager.planner.segment_geometries.get(seg_id, [])
            if lines:
                mid_l = lines[len(lines) // 2]
                mx, my = 0.5 * (mid_l[0][0] + mid_l[1][0]), 0.5 * (mid_l[0][1] + mid_l[1][1])
                sx, sy = self.aoi_to_screen(mx, my)
                tag = self.font_tiny.render(f"BLOCKED:{seg_id}", True, COLOR_TEXT)
                bg_r = tag.get_rect(center=(sx, sy)).inflate(10, 4)
                pygame.draw.rect(self.screen, (110, 15, 20), bg_r, border_radius=4)
                pygame.draw.rect(self.screen, COLOR_RED, bg_r, width=1, border_radius=4)
                self.screen.blit(tag, tag.get_rect(center=bg_r.center))

        # Draw Entrance & Exit badges at AOI portal positions
        ent_s = self.aoi_to_screen(*self.manager.entrance_pos)
        ext_s = self.aoi_to_screen(*self.manager.exit_pos)
        for pos_s, lbl, fg, bg in [
            (ent_s, f"IN(Q:{self.manager.entrance_queue_len})", COLOR_GREEN, COLOR_GREEN_BG),
            (ext_s, f"OUT(Q:{self.manager.exit_queue_len})", COLOR_RED, COLOR_RED_BG),
        ]:
            ts = self.font_tiny.render(lbl, True, fg)
            rb = ts.get_rect(center=(max(vx + 36, min(vx + vw - 36, pos_s[0])), pos_s[1] - 18)).inflate(8, 4)
            pygame.draw.rect(self.screen, bg, rb, border_radius=4)
            pygame.draw.rect(self.screen, fg, rb, width=1, border_radius=4)
            self.screen.blit(ts, ts.get_rect(center=rb.center))

        # Draw Exit Queue holding slots & Exit Conflict Zone status cleanly when exits active
        eqm = self.manager.exit_queue_manager
        if eqm.active_count > 0 or eqm.reserved_vehicle_id is not None:
            mx_s, my_s = self.aoi_to_screen(*eqm.merge_pos)
            r_px = max(14, int(round(eqm.conflict_radius_px * self.scale)))
            zone_col = COLOR_AMBER if eqm.reserved_vehicle_id is not None else COLOR_ACCENT
            aoi_clip = pygame.Rect(self.disp_x0, self.disp_y0, self.disp_w, self.disp_h)
            prev_clip = self.screen.get_clip()
            self.screen.set_clip(aoi_clip)
            pygame.draw.circle(self.screen, zone_col, (mx_s, my_s), r_px, width=1)
            self.screen.set_clip(prev_clip)
            res_lbl = (
                f"ZONE: V{eqm.reserved_vehicle_id:02d}"
                if eqm.reserved_vehicle_id is not None and eqm.reserved_vehicle_id < 100
                else (
                    f"ZONE: S{eqm.reserved_vehicle_id - 100:02d}"
                    if eqm.reserved_vehicle_id is not None
                    else "ZONE: FREE"
                )
            )
            zt = self.font_tiny.render(res_lbl, True, zone_col)
            zr = zt.get_rect(center=(max(vx + 46, min(vx + vw - 46, mx_s)), my_s - r_px - 8)).inflate(6, 2)
            pygame.draw.rect(self.screen, COLOR_HEADER, zr, border_radius=3)
            pygame.draw.rect(self.screen, zone_col, zr, width=1, border_radius=3)
            self.screen.blit(zt, zt.get_rect(center=zr.center))

            for qslot in eqm.queue_slots[:4]:
                qx, qy = self.aoi_to_screen(*qslot.hold_pos)
                pygame.draw.circle(self.screen, (18, 28, 46), (qx, qy), 9)
                pygame.draw.circle(self.screen, COLOR_ACCENT, (qx, qy), 9, width=1)
                qt = self.font_car.render(f"Q{qslot.index}", True, COLOR_ACCENT)
                self.screen.blit(qt, qt.get_rect(center=(qx, qy)))

        # Draw Adaptive Traffic Signals at controlled intersections
        sig_cols = {SIGNAL_GREEN: COLOR_GREEN, SIGNAL_YELLOW: COLOR_AMBER, "RED": COLOR_RED}
        for sig in self.manager.signal_manager.get_all_signals():
            ix, iy = self.aoi_to_screen(*sig.pos)
            if sig.adaptive_enabled and not sig.is_active:
                pygame.draw.circle(self.screen, COLOR_ACCENT, (ix, iy), 6, width=1)
            else:
                pygame.draw.circle(self.screen, sig_cols[sig.ns_state], (ix, iy - 12), 4)
                pygame.draw.circle(self.screen, sig_cols[sig.ns_state], (ix, iy + 12), 4)
                pygame.draw.circle(self.screen, sig_cols[sig.ew_state], (ix - 12, iy), 4)
                pygame.draw.circle(self.screen, sig_cols[sig.ew_state], (ix + 12, iy), 4)

        # Draw extracted parking polygons cleanly scaled over aerial photo
        for slot in self.manager.slots:
            self._draw_aerial_slot(slot)

        # Draw selected/moving/exiting vehicle routes (highlight selected vehicle boldly)
        for v in self.manager.vehicles.values():
            is_sel = v.vehicle_id == self.selected_vehicle_id
            if (v.state != "parked" or is_sel) and len(v.waypoints) >= 1:
                col = (250, 204, 21) if is_sel else (COLOR_AMBER if v.state == "exiting" else v.color)
                w_px = 3 if is_sel else 2
                pts = [self.aoi_to_screen(v.render_x, v.render_y)] + [self.aoi_to_screen(wx, wy) for wx, wy in v.waypoints]
                for i in range(len(pts) - 1):
                    pygame.draw.line(self.screen, col, pts[i], pts[i + 1], w_px)
                if is_sel and pts:
                    pygame.draw.circle(self.screen, (250, 204, 21), pts[-1], 5)

        if self.show_route_debug:
            self._draw_route_debug_overlay()

        if self.show_cv_overlays or self.show_route_debug:
            self._draw_landmark_and_trajectory_overlays()

        for v in self.manager.vehicles.values():
            self._draw_aerial_vehicle(v)

        # Render live spatially mapped CV vehicles, footprints & trajectories (never landmarks as cars)
        self._draw_live_cv_tracks_overlay()

        if self.show_overview_pip and self._overview_surface is not None:
            px, py = self.disp_x0 + 10, self.disp_y0 + 10
            pygame.draw.rect(self.screen, COLOR_HEADER, (px - 4, py - 22, 248, 186), border_radius=6)
            pygame.draw.rect(self.screen, COLOR_ACCENT, (px - 4, py - 22, 248, 186), width=1, border_radius=6)
            self.screen.blit(self.font_tiny.render("FULL PHOTO + 4 ARUCO MARKERS (40-43)", True, COLOR_ACCENT), (px, py - 18))
            self.screen.blit(self._overview_surface, (px, py))

    def _draw_route_debug_overlay(self) -> None:
        """Visualize NetworkX graph nodes, edge weights/blocks, selected route & diagnostics."""
        assert self.screen is not None
        planner = self.manager.planner
        g = planner.graph
        drawn_edges = set()
        for u, v, data in g.edges(data=True):
            pair = tuple(sorted((u, v)))
            if pair in drawn_edges:
                continue
            drawn_edges.add(pair)
            p1 = self.aoi_to_screen(*g.nodes[u]["pos"])
            p2 = self.aoi_to_screen(*g.nodes[v]["pos"])
            seg_id = data.get("segment_id")
            blocked = seg_id in planner.blocked_segments
            u_type = g.nodes[u].get("node_type", "road")
            v_type = g.nodes[v].get("node_type", "road")
            is_spur = u_type == "parking_space" or v_type == "parking_space"
            col = COLOR_RED if blocked else ((75, 90, 115) if is_spur else (56, 189, 248))
            pygame.draw.line(self.screen, col, p1, p2, 2 if blocked else 1)
            if not is_spur:
                mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
                d_txt = self.font_car.render(f"{int(round(float(data.get('distance', 0.0))))}", True, (186, 230, 253))
                self.screen.blit(d_txt, d_txt.get_rect(center=(mx, my - 7)))

        for nid, data in g.nodes(data=True):
            npos = data.get("pos")
            if npos is None:
                continue
            ntype = data.get("node_type", "road")
            sx, sy = self.aoi_to_screen(*npos)
            ncol = (
                COLOR_GREEN
                if ntype == "entry"
                else (COLOR_RED if ntype == "exit" else (COLOR_AMBER if ntype == "intersection" else ((148, 163, 184) if ntype == "parking_space" else COLOR_ACCENT)))
            )
            pygame.draw.circle(self.screen, ncol, (sx, sy), 3 if ntype == "parking_space" else 4)
            if ntype in ("entry", "exit", "intersection", "slot_access"):
                nt = self.font_car.render(nid, True, COLOR_TEXT)
                self.screen.blit(nt, (sx + 4, sy - 11))

        # Highlight target debug vehicle route & diagnostics banner
        dbg_v = self.manager.vehicles.get(self.selected_vehicle_id) if self.selected_vehicle_id is not None else None
        if dbg_v is None:
            moving = [vv for vv in self.manager.get_ordered_vehicles() if vv.state != "parked" and vv.route_nodes]
            dbg_v = moving[-1] if moving else None
        if dbg_v is not None and dbg_v.route_nodes:
            rpts = [self.aoi_to_screen(*g.nodes[nid]["pos"]) for nid in dbg_v.route_nodes if nid in g]
            if len(rpts) >= 2:
                pygame.draw.lines(self.screen, (250, 204, 21), False, rpts, 3)
                pygame.draw.circle(self.screen, COLOR_GREEN, rpts[0], 6, width=2)
                pygame.draw.circle(self.screen, COLOR_RED, rpts[-1], 6, width=2)
            vx, vy, _, _ = self.view_panel
            diag = planner.last_route_diagnostics
            dline = (
                f"DBG [{self.manager.routing_mode}] {dbg_v.display_label}: {dbg_v.route_nodes[0]}->{dbg_v.route_nodes[-1]} "
                f"edges={max(0, len(dbg_v.route_nodes)-1)} dist={dbg_v.estimated_distance:.0f}px cost={dbg_v.route_cost:.0f}"
                + (f" valid={diag.is_valid}" if diag else "")
            )
            dt = self.font_tiny.render(dline[:92], True, (250, 204, 21))
            dr = dt.get_rect(topleft=(vx + 18, vy + 38)).inflate(10, 4)
            pygame.draw.rect(self.screen, (11, 17, 32), dr, border_radius=4)
            pygame.draw.rect(self.screen, (250, 204, 21), dr, width=1, border_radius=4)
            self.screen.blit(dt, dt.get_rect(center=dr.center))

    def _draw_landmark_and_trajectory_overlays(self) -> None:
        """Render optional landmark regions (44-49), checkpoint gates, and CV trajectories/warnings."""
        assert self.screen is not None
        aoi_clip = pygame.Rect(self.disp_x0, self.disp_y0, self.disp_w, self.disp_h)
        prev_clip = self.screen.get_clip()
        self.screen.set_clip(aoi_clip)

        jm = self.manager.junction_monitor
        # Draw Checkpoints (44 Entrance, 45 Exit) & Junctions (46-49) without treating them as vehicles
        for lid in config.LANDMARK_MARKER_IDS:
            spec = self.manager.marker_registry.get_spec(lid)
            if not spec.enabled or spec.expected_facility_pos is None:
                continue
            sx, sy = self.aoi_to_screen(*spec.expected_facility_pos)
            obs = jm.landmark_observations.get(lid)
            jstat = jm.junctions.get(lid)
            rad_px = max(12, int(round((spec.radius_px or config.JUNCTION_MONITOR_RADIUS_PX) * self.scale)))
            is_merge = lid == config.LANDMARK_EXIT_MERGE_ID
            is_unauth = bool(jstat and jstat.unauthorized_occupants)
            col = COLOR_RED if is_unauth else (COLOR_AMBER if is_merge or lid in (44, 45) else COLOR_ACCENT)
            pygame.draw.circle(self.screen, col, (sx, sy), rad_px, width=1)
            pygame.draw.rect(self.screen, col, (sx - 4, sy - 4, 8, 8), width=2)
            occ_s = f" Occ:{jstat.occupancy_count}" if jstat and jstat.occupancy_count > 0 else ""
            q_s = f" Q:{int(obs.quality * 100)}%" if (obs and obs.detected_in_frame) else ""
            l_tag = self.font_car.render(f"L{lid}:{spec.landmark_name[:8]}{occ_s}{q_s}", True, col)
            tag_y_off = -28 if sy > (self.disp_y0 + int(self.disp_h * 0.72)) else -14
            tag_x = max(self.disp_x0 + 56, min(self.disp_x0 + self.disp_w - 58, sx))
            lr = l_tag.get_rect(center=(tag_x, max(self.disp_y0 + 12, sy + tag_y_off))).inflate(6, 2)
            pygame.draw.rect(self.screen, (11, 17, 32), lr, border_radius=3)
            pygame.draw.rect(self.screen, col, lr, width=1, border_radius=3)
            self.screen.blit(l_tag, l_tag.get_rect(center=lr.center))

        self.screen.set_clip(prev_clip)

        # Draw CAM/selected trajectories and trajectory warning tags
        for v in self.manager.vehicles.values():
            if len(v.cv_trajectory_history) >= 2:
                pts = [self.aoi_to_screen(px, py) for px, py in v.cv_trajectory_history]
                pygame.draw.lines(self.screen, COLOR_ACCENT, False, pts, 2)
            if v.active_warnings:
                sx, sy = self.aoi_to_screen(v.render_x, v.render_y)
                wt = self.font_car.render(",".join(v.active_warnings)[:18], True, COLOR_RED)
                wr = wt.get_rect(center=(sx, sy - 24)).inflate(6, 2)
                pygame.draw.rect(self.screen, COLOR_RED_BG, wr, border_radius=3)
                pygame.draw.rect(self.screen, COLOR_RED, wr, width=1, border_radius=3)
                self.screen.blit(wt, wt.get_rect(center=wr.center))

    def _draw_live_cv_tracks_overlay(self) -> None:
        """Render calibrated live CV tracks & footprint alignment onto AOI canvas (never refs/landmarks)."""
        assert self.screen is not None
        snap = self._latest_cv
        if self.webcam is not None and not snap.has_homography:
            vx, vy, _, _ = self.view_panel
            warn = self.font_tiny.render("AOI SYNC: AUTO-WAITING (Cam-space tracking active)", True, COLOR_AMBER)
            wr = warn.get_rect(topleft=(vx + 18, vy + 40)).inflate(10, 4)
            pygame.draw.rect(self.screen, COLOR_AMBER_BG, wr, border_radius=4)
            pygame.draw.rect(self.screen, COLOR_AMBER, wr, width=1, border_radius=4)
            self.screen.blit(warn, warn.get_rect(center=wr.center))
            return

        if not snap.has_homography or not snap.tracks:
            return

        for mid, track in sorted(snap.tracks.items()):
            # Strictly exclude AOI reference (40-43) and landmark (44-49) markers
            if not is_valid_vehicle_id(mid):
                continue
            fhist = list(getattr(track, "facility_history", ()))
            if len(fhist) >= 2:
                pts = [self.aoi_to_screen(px, py) for px, py in fhist]
                pygame.draw.lines(self.screen, COLOR_ACCENT, False, pts, 2)

            v_obj = self.manager.vehicles.get(mid)
            ver_state = v_obj.parking_verification_state if v_obj is not None else str(getattr(track, "track_state", "TRACKED"))
            t_state = str(getattr(track, "track_state", "TRACKED"))
            pose_ok = bool(getattr(track, "pose_reliable", True))

            ring_col = (
                COLOR_RED
                if ver_state in ("PARKING_MISMATCH", "PARKING_REJECTED")
                else (
                    COLOR_GREEN
                    if ver_state == "CV_PARKED_VERIFIED"
                    else (COLOR_AMBER if (t_state == "LOST_TEMP" or not pose_ok) else COLOR_ACCENT)
                )
            )
            # Draw mapped rotated vehicle footprint when near bay or active verification
            if v_obj is not None and v_obj.cv_footprint_polygon and len(v_obj.cv_footprint_polygon) == 4:
                fpts = [self.aoi_to_screen(px, py) for px, py in v_obj.cv_footprint_polygon]
                pygame.draw.polygon(self.screen, ring_col, fpts, width=2)

            fpos = getattr(track, "facility_pos", None)
            if fpos is None:
                continue
            sx, sy = self.aoi_to_screen(fpos[0], fpos[1])
            pygame.draw.circle(self.screen, ring_col, (sx, sy), 13, width=2)
            pygame.draw.circle(self.screen, (15, 23, 42), (sx, sy), 5)
            pygame.draw.circle(self.screen, ring_col, (sx, sy), 4)

            h_aoi = getattr(track, "marker_heading_aoi_deg", None)
            if h_aoi is not None:
                hr = math.radians(float(h_aoi))
                ax = int(round(sx + 20.0 * math.cos(hr)))
                ay = int(round(sy - 20.0 * math.sin(hr)))
                pygame.draw.line(self.screen, (250, 204, 21), (sx, sy), (ax, ay), 2)
                pygame.draw.circle(self.screen, (250, 204, 21), (ax, ay), 3)

            spd = float(getattr(track, "speed_px_per_sec", 0.0))
            if ver_state == "PARKING_MISMATCH":
                short_st = "MISMATCH!"
            elif ver_state == "PARKING_REJECTED":
                short_st = "REJECTED!"
            elif not pose_ok:
                short_st = "UNCERTAIN"
            elif ver_state == "CV_PARKED_VERIFIED":
                short_st = f"VER {int(v_obj.cv_footprint_containment*100)}%" if v_obj else "VERIFIED"
            elif ver_state in ("PARKING_PENDING", "ENTERING_SLOT"):
                short_st = f"CHK {int(v_obj.cv_footprint_containment*100)}%" if v_obj else "ENTERING"
            elif t_state == "LOST_TEMP":
                short_st = "LOST?"
            else:
                short_st = f"{spd:.0f}px/s"
            tag = self.font_tiny.render(f"CV:{mid:02d} {short_st}", True, COLOR_TEXT)
            tr = tag.get_rect(center=(sx, sy + 19)).inflate(8, 3)
            pygame.draw.rect(self.screen, (11, 17, 32), tr, border_radius=4)
            pygame.draw.rect(self.screen, ring_col, tr, width=1, border_radius=4)
            self.screen.blit(tag, tag.get_rect(center=tr.center))

    def _draw_aerial_slot(self, slot: ParkingSlot) -> None:
        assert self.screen is not None
        col = COLOR_GREEN if slot.status == "available" else (COLOR_AMBER if slot.status == "reserved" else (COLOR_SLATE if slot.status == "unknown" else COLOR_RED))
        if slot.polygon and len(slot.polygon) >= 3:
            pts = [self.aoi_to_screen(px, py) for px, py in slot.polygon]
            pygame.draw.polygon(self.screen, col, pts, 2 if slot.status != "available" else 1)
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            rect = pygame.Rect(min(xs), min(ys), max(8, max(xs) - min(xs)), max(8, max(ys) - min(ys)))
        else:
            sx, sy = self.aoi_to_screen(*slot.park_pos)
            rect = pygame.Rect(sx - 16, sy - 30, 32, 60)
            pygame.draw.rect(self.screen, col, rect, width=1)

        if slot.status == "occupied" and slot.occupancy_source == "static_photo":
            tag = self.font_car.render("CAR", True, COLOR_RED)
            self.screen.blit(tag, tag.get_rect(center=(rect.centerx, rect.centery + 12)))
        elif slot.status == "reserved":
            tag = self.font_car.render("RES", True, COLOR_AMBER)
            self.screen.blit(tag, tag.get_rect(center=(rect.centerx, rect.centery + 10)))

        lbl = self.font_car.render(slot.slot_id, True, (235, 245, 255))
        self.screen.blit(lbl, lbl.get_rect(center=(rect.centerx, rect.top + 8)))

        if slot.vehicle_id is not None:
            v = self.manager.vehicles.get(slot.vehicle_id)
            if v is not None and v.state == "parked":
                self._slot_hitboxes[slot.vehicle_id] = rect
                if slot.vehicle_id == self.selected_vehicle_id:
                    pygame.draw.rect(self.screen, (250, 204, 21), rect.inflate(4, 4), width=2, border_radius=4)

    def _draw_aerial_vehicle(self, vehicle: Vehicle) -> None:
        assert self.screen is not None
        sx, sy = self.aoi_to_screen(vehicle.render_x, vehicle.render_y)
        cm = self.manager.collision_manager
        lw = max(24, int(round(cm.vehicle_length_px * self.scale)))
        ww = max(12, int(round(cm.vehicle_width_px * self.scale)))

        # High-resolution 3x supersampled top-down car sprite matching exact physical OBB size
        pad_x, pad_y = 12, 8
        cw, ch = 156, 78
        surf3x = pygame.Surface((cw, ch), pygame.SRCALPHA)

        # Soft ground shadow
        pygame.draw.rect(surf3x, (0, 0, 0, 95), (pad_x - 3, pad_y + 4, cw - 2 * pad_x + 4, ch - 2 * pad_y + 2), border_radius=18)

        # 4 dark rubber tires protruding slightly from wheel wells
        for tx, ty in [(24, 2), (104, 2), (24, ch - 12), (104, ch - 12)]:
            pygame.draw.rect(surf3x, (16, 20, 28), (tx, ty, 28, 10), border_radius=4)

        # Main sculpted car body + crisp outline
        body_rect = pygame.Rect(pad_x, pad_y, cw - 2 * pad_x, ch - 2 * pad_y)
        body_col = vehicle.color
        dark_col = tuple(max(0, int(c * 0.65)) for c in body_col)
        roof_col = tuple(min(255, int(c + 26)) for c in body_col)
        hood_col = tuple(min(255, int(c + 12)) for c in body_col)

        # Side mirrors aligned near front A-pillar
        pygame.draw.rect(surf3x, body_col, (94, 3, 10, 7), border_radius=2)
        pygame.draw.rect(surf3x, body_col, (94, ch - 10, 10, 7), border_radius=2)

        pygame.draw.rect(surf3x, body_col, body_rect, border_radius=18)
        pygame.draw.rect(surf3x, (15, 23, 42), body_rect, width=3, border_radius=18)

        # Subtle sculpted hood taper + beltline trim
        pygame.draw.rect(surf3x, hood_col, (96, 15, 38, ch - 30), border_radius=10)
        pygame.draw.line(surf3x, dark_col, (104, 22), (132, 20), 2)
        pygame.draw.line(surf3x, dark_col, (104, ch - 22), (132, ch - 20), 2)

        # Panoramic front windshield + rear glass + glossy roof cabin
        pygame.draw.polygon(
            surf3x,
            (20, 30, 46),
            [(80, 13), (104, 17), (104, ch - 17), (80, ch - 13)],
        )
        pygame.draw.polygon(
            surf3x,
            (22, 34, 50),
            [(22, 16), (38, 13), (38, ch - 13), (22, ch - 16)],
        )
        pygame.draw.rect(surf3x, roof_col, (36, 15, 48, ch - 30), border_radius=9)
        pygame.draw.rect(surf3x, dark_col, (36, 15, 48, ch - 30), width=2, border_radius=9)

        # Crisp warm LED headlights (glow subtly while moving)
        head_col = (255, 250, 210)
        pygame.draw.rect(surf3x, head_col, (cw - pad_x - 6, 15, 6, 12), border_radius=3)
        pygame.draw.rect(surf3x, head_col, (cw - pad_x - 6, ch - 27, 6, 12), border_radius=3)

        # Bright red taillights (wider & glowing brighter when braking/stopped)
        braking = vehicle.is_waiting or vehicle.speed_factor < 0.7
        tail_col = (255, 62, 62) if braking else (185, 38, 38)
        tail_w = 8 if braking else 5
        pygame.draw.rect(surf3x, tail_col, (pad_x, 15, tail_w, 12), border_radius=3)
        pygame.draw.rect(surf3x, tail_col, (pad_x, ch - 27, tail_w, 12), border_radius=3)

        # Slight margin for protruding shadow/mirrors inside cw x ch canvas
        sprite = pygame.transform.smoothscale(surf3x, (lw + 6, ww + 6))
        rot = pygame.transform.rotate(sprite, vehicle.display_angle_deg)
        self.screen.blit(rot, rot.get_rect(center=(sx, sy)))

        # Register map vehicle selection hitbox cleanly (clicking selects, never auto-exits)
        hbox = pygame.Rect(0, 0, max(32, lw + 8), max(26, ww + 10))
        hbox.center = (sx, sy)
        self._vehicle_map_hitboxes[vehicle.vehicle_id] = hbox

        is_selected = vehicle.vehicle_id == self.selected_vehicle_id
        is_hovered = vehicle.vehicle_id == self._hovered_vehicle_id
        if is_selected or is_hovered:
            sel_col = (250, 204, 21) if is_selected else COLOR_ACCENT
            pygame.draw.rect(self.screen, sel_col, hbox.inflate(4, 4), width=2 if is_selected else 1, border_radius=6)

        # Crisp compact vehicle ID badge offset cleanly above chassis
        bd = (250, 204, 21) if is_selected else (COLOR_GREEN if vehicle.source == "CAM" else vehicle.color)
        btxt = self.font_car.render(vehicle.display_label, True, COLOR_TEXT)
        badge_y = sy - max(15, ww // 2 + 10)
        bg_r = btxt.get_rect(center=(sx, badge_y)).inflate(6, 2)
        pygame.draw.rect(self.screen, (11, 17, 32), bg_r, border_radius=3)
        pygame.draw.rect(self.screen, bd, bg_r, width=1, border_radius=3)
        self.screen.blit(btxt, btxt.get_rect(center=bg_r.center))

        bot_tag = None
        bot_col = None
        if vehicle.rerouted_timer > 0:
            bot_tag, bot_col = "REROUTED", COLOR_AMBER
        elif vehicle.state == "exiting" and vehicle.exit_queue_state == "EXITING":
            bot_tag, bot_col = "EXITING", COLOR_GREEN
        elif vehicle.state == "exiting" and vehicle.exit_queue_state == "EXIT_REQUESTED":
            bot_tag, bot_col = "EXIT REQUESTED", COLOR_AMBER
        elif vehicle.state == "exiting" and vehicle.exit_queue_pos > 0:
            bot_col = COLOR_AMBER if vehicle.exit_holding_in_bay or vehicle.wait_reason in ("EXIT_QUEUE", "EXIT_STAGED") else COLOR_ACCENT
            bot_tag = f"#{vehicle.exit_queue_pos} WAIT" if vehicle.is_waiting else f"QUEUED #{vehicle.exit_queue_pos}"
        elif vehicle.state == "parked" and is_selected:
            bot_tag, bot_col = "PARKED", COLOR_GREEN
        elif vehicle.is_waiting and vehicle.state != "parked":
            bot_col = COLOR_RED
            bot_tag = (
                "NO ROUTE"
                if vehicle.wait_reason == "NO_ROUTE"
                else ("SIG" if vehicle.wait_reason == "SIGNAL" else "WAITING")
            )
        if bot_tag and bot_col:
            bt = self.font_car.render(bot_tag, True, bot_col)
            br = bt.get_rect(center=(sx, sy + max(15, ww // 2 + 10))).inflate(6, 2)
            pygame.draw.rect(self.screen, (11, 17, 32), br, border_radius=3)
            pygame.draw.rect(self.screen, bot_col, br, width=1, border_radius=3)
            self.screen.blit(bt, bt.get_rect(center=br.center))

    def _draw_dashboard(self) -> None:
        assert self.screen is not None
        x0, w = 852, 412

        # 1. Scanner Panel
        sr = pygame.Rect(x0, 62, w, 142)
        pygame.draw.rect(self.screen, COLOR_CARD, sr, border_radius=12)
        pygame.draw.rect(self.screen, COLOR_BORDER, sr, width=1, border_radius=12)
        self.screen.blit(self.font_section.render("VEHICLE ARUCO & TRACKER STREAM", True, COLOR_TEXT), (sr.x + 12, sr.y + 8))

        cam_r = pygame.Rect(sr.x + 12, sr.y + 28, 184, 102)
        pygame.draw.rect(self.screen, COLOR_BG, cam_r, border_radius=6)
        snap = self._latest_cv
        frame = snap.cv_composite_frame if snap.cv_composite_frame is not None else snap.original_frame
        if frame is not None:
            res = cv2.resize(frame, (cam_r.width, cam_r.height))
            rgb = cv2.cvtColor(res, cv2.COLOR_BGR2RGB)
            self.screen.blit(pygame.image.frombuffer(rgb.tobytes(), (cam_r.width, cam_r.height), "RGB"), cam_r.topleft)
        else:
            st_msg = self.font_small.render(snap.status_text[:24], True, COLOR_TEXT_MUTED)
            self.screen.blit(st_msg, st_msg.get_rect(center=cam_r.center))
        pygame.draw.rect(self.screen, COLOR_BORDER_LT, cam_r, width=1, border_radius=6)

        ix = cam_r.right + 10
        id_str = f"ID: {self._visible_marker_ids[0]:02d}" if self._visible_marker_ids else "ID: --"
        cam_status = "CAMERA CONNECTED" if (self.webcam is not None and snap.is_active) else "CAMERA DISCONNECTED"
        cal_status = "AUTO-CAL LOCKED" if snap.has_homography or self.spatial_mapper.has_valid_homography else "AUTO-CAL SCAN"
        self.screen.blit(self.font_kpi.render(id_str, True, COLOR_ACCENT if self._visible_marker_ids else COLOR_TEXT_SEC), (ix, sr.y + 28))
        self.screen.blit(
            self.font_tiny.render(f"{cam_status[:16]} | {cal_status}", True, COLOR_GREEN if (snap.is_active and snap.has_homography) else COLOR_AMBER),
            (ix, sr.y + 52),
        )
        self.screen.blit(self.font_small.render(self._scanner_detail[:27], True, COLOR_TEXT), (ix, sr.y + 70))
        self.screen.blit(self.font_small.render(f"Tracks:{len(snap.tracks)}  Flow:{snap.flow_magnitude_px:.1f}px", True, COLOR_TEXT_SEC), (ix, sr.y + 90))
        if self.manager.cv_mismatch_alerts:
            self.screen.blit(self.font_tiny.render(self.manager.cv_mismatch_alerts[0][:28], True, COLOR_RED), (ix, sr.y + 111))
        else:
            cal_foot = "Auto-Cal: Active (Refs 40-43)" if (snap.has_homography or self.spatial_mapper.has_valid_homography) else "Auto-Cal: Scanning Refs 40-43"
            self.screen.blit(self.font_small.render(cal_foot, True, COLOR_TEXT_MUTED), (ix, sr.y + 110))

        # 2. Complete KPI Grid (all Section 10 required metrics)
        m = self.manager.metrics
        summary = self.manager.get_congestion_summary()
        kpis = [
            ("TOTAL / AVAIL", f"{self.manager.total_slots} / {self.manager.available_count}", COLOR_GREEN),
            ("OCC / UNK", f"{self.manager.occupied_count} / {self.manager.unknown_count}", COLOR_RED),
            ("OCC % (REG)", f"{self.manager.occupancy_pct:.0f}% ({self.manager.registered_count})", COLOR_ACCENT),
            ("MOV / WAIT", f"{self.manager.moving_count} / {self.manager.waiting_count}", COLOR_AMBER),
            ("ENT / EXIT Q", f"{self.manager.entrance_queue_len} / {self.manager.exit_queue_len}", COLOR_ACCENT),
            ("SERVED (Rr)", f"{m.total_vehicles_served} (Rr:{m.reroute_count})", COLOR_GREEN),
            ("AVG WAIT / TRV", f"{m.avg_waiting_time_s:.1f}s / {m.avg_travel_time_s:.1f}s", COLOR_TEXT),
            ("CONGESTION", f"{summary['level']} {summary['overall_pct']}%", COLOR_RED if summary["level"] == "HIGH" else COLOR_AMBER),
            ("BUSIEST ROAD", str(summary["busiest_segment"] or "Clear")[:13], COLOR_ACCENT),
        ]
        kw, kh = (w - 16) // 3, 44
        ky0 = 212
        for idx, (lbl, val, acc) in enumerate(kpis):
            col, row = idx % 3, idx // 3
            cx, cy = x0 + col * (kw + 8), ky0 + row * (kh + 5)
            cr = pygame.Rect(cx, cy, kw, kh)
            pygame.draw.rect(self.screen, COLOR_CARD, cr, border_radius=8)
            pygame.draw.rect(self.screen, COLOR_BORDER, cr, width=1, border_radius=8)
            pygame.draw.rect(self.screen, acc, (cx + 1, cy + 7, 3, kh - 14), border_radius=2)
            self.screen.blit(self.font_tiny.render(lbl, True, COLOR_TEXT_MUTED), (cx + 8, cy + 4))
            self.screen.blit(self.font_small.render(val, True, COLOR_TEXT), (cx + 8, cy + 20))

        # 3. Vehicle Management & Individual Exit Control Card
        ar = pygame.Rect(x0, 362, w, 206)
        pygame.draw.rect(self.screen, COLOR_CARD, ar, border_radius=12)
        pygame.draw.rect(self.screen, COLOR_BORDER, ar, width=1, border_radius=12)
        self.screen.blit(self.font_section.render("VEHICLE MANAGEMENT", True, COLOR_TEXT), (ar.x + 12, ar.y + 8))

        b1 = pygame.Rect(ar.right - 156, ar.y + 6, 68, 20)
        b2 = pygame.Rect(ar.right - 82, ar.y + 6, 70, 20)
        for rect, key, txt, fg, bg, bd in [
            (b1, "spawn", "+ SIM [N]", COLOR_ACCENT, COLOR_ACCENT_DIM, COLOR_ACCENT),
            (b2, "exit_oldest", "OLDEST", COLOR_TEXT_SEC, COLOR_ELEV, COLOR_BORDER),
        ]:
            pygame.draw.rect(self.screen, bg, rect, border_radius=5)
            pygame.draw.rect(self.screen, bd, rect, width=1, border_radius=5)
            ts = self.font_tiny.render(txt, True, fg)
            self.screen.blit(ts, ts.get_rect(center=rect.center))
            self._btns[key] = rect

        # Contextual selected-vehicle confirmation bar OR latest allocation telemetry
        sel_v = self.manager.vehicles.get(self.selected_vehicle_id) if self.selected_vehicle_id is not None else None
        bar_r = pygame.Rect(ar.x + 10, ar.y + 31, ar.width - 20, 26)
        if sel_v is not None:
            pygame.draw.rect(self.screen, COLOR_ELEV, bar_r, border_radius=6)
            pygame.draw.rect(self.screen, (250, 204, 21), bar_r, width=1, border_radius=6)
            s_lbl = self.manager.get_vehicle_lifecycle_label(sel_v)
            if sel_v.source == "CAM":
                hdg_v = sel_v.cv_heading_deg if sel_v.cv_heading_deg is not None else sel_v.display_angle_deg
                info_line = (
                    f"H:{hdg_v:+.0f}d V:{sel_v.cv_speed_px:.0f} Cnt:{int(sel_v.cv_footprint_containment*100)}% "
                    f"Err:{sel_v.cv_angle_error_deg:.0f}d Chk:{sel_v.last_checkpoint[:12]}"
                )
                sel_txt = info_line if self.show_cv_overlays else f"SEL: {sel_v.display_label} • {sel_v.assigned_slot_id} • {s_lbl}"
            else:
                sel_txt = f"SEL: {sel_v.display_label} • Slot {sel_v.assigned_slot_id} • {s_lbl}"
            self.screen.blit(self.font_small.render(sel_txt[:33], True, (250, 204, 21)), (bar_r.x + 8, bar_r.y + 5))

            clr_r = pygame.Rect(bar_r.right - 34, bar_r.y + 3, 28, 20)
            pygame.draw.rect(self.screen, COLOR_CARD, clr_r, border_radius=4)
            pygame.draw.rect(self.screen, COLOR_BORDER, clr_r, width=1, border_radius=4)
            ct = self.font_tiny.render("CLR", True, COLOR_TEXT_SEC)
            self.screen.blit(ct, ct.get_rect(center=clr_r.center))
            self._btns["clear_sel"] = clr_r

            if sel_v.state == "parked":
                act_r = pygame.Rect(clr_r.x - 86, bar_r.y + 3, 80, 20)
                pygame.draw.rect(self.screen, COLOR_RED_BG, act_r, border_radius=4)
                pygame.draw.rect(self.screen, COLOR_RED, act_r, width=1, border_radius=4)
                at = self.font_tiny.render(f"EXIT {sel_v.display_label}", True, COLOR_RED)
                self.screen.blit(at, at.get_rect(center=act_r.center))
                self._btns["confirm_sel_exit"] = act_r
            elif sel_v.state == "exiting" and sel_v.exit_queue_state != "EXITING":
                act_r = pygame.Rect(clr_r.x - 76, bar_r.y + 3, 70, 20)
                pygame.draw.rect(self.screen, COLOR_AMBER_BG, act_r, border_radius=4)
                pygame.draw.rect(self.screen, COLOR_AMBER, act_r, width=1, border_radius=4)
                at = self.font_tiny.render("CANCEL", True, COLOR_AMBER)
                self.screen.blit(at, at.get_rect(center=act_r.center))
                self._btns["cancel_sel_exit"] = act_r
        else:
            alloc = self.manager.last_allocation
            pygame.draw.rect(self.screen, COLOR_BG, bar_r, border_radius=6)
            if alloc is not None:
                fline = f"Alloc {alloc.display_label}->{alloc.slot_id}: {int(alloc.distance_px)}px | {alloc.est_travel_time_s:.1f}s | {alloc.route_congestion_pct}% load"
                self.screen.blit(self.font_small.render(fline[:52], True, COLOR_ACCENT), (bar_r.x + 8, bar_r.y + 5))
            else:
                self.screen.blit(self.font_small.render("Click a car/row to select or click row EXIT.", True, COLOR_TEXT_MUTED), (bar_r.x + 8, bar_r.y + 5))

        # Column Headers: Vehicle | Slot | Status | Action
        hy = ar.y + 62
        self.screen.blit(self.font_tiny.render("VEHICLE", True, COLOR_TEXT_MUTED), (ar.x + 14, hy))
        self.screen.blit(self.font_tiny.render("SLOT", True, COLOR_TEXT_MUTED), (ar.x + 114, hy))
        self.screen.blit(self.font_tiny.render("STATUS", True, COLOR_TEXT_MUTED), (ar.x + 166, hy))
        self.screen.blit(self.font_tiny.render("ACTION", True, COLOR_TEXT_MUTED), (ar.right - 66, hy))
        pygame.draw.line(self.screen, COLOR_BORDER, (ar.x + 10, hy + 14), (ar.right - 10, hy + 14), 1)

        ordered = self.manager.get_ordered_vehicles()
        max_rows = 5
        self._vehicle_scroll = min(self._vehicle_scroll, max(0, len(ordered) - max_rows))
        visible = ordered[self._vehicle_scroll : self._vehicle_scroll + max_rows]

        if len(ordered) > max_rows:
            up_r = pygame.Rect(ar.right - 40, hy - 1, 14, 13)
            dn_r = pygame.Rect(ar.right - 22, hy - 1, 14, 13)
            pygame.draw.rect(self.screen, COLOR_ELEV, up_r, border_radius=3)
            pygame.draw.rect(self.screen, COLOR_ELEV, dn_r, border_radius=3)
            self.screen.blit(self.font_car.render("^", True, COLOR_TEXT), up_r.move(3, 1))
            self.screen.blit(self.font_car.render("v", True, COLOR_TEXT), dn_r.move(3, 0))
            self._btns["scroll_up"] = up_r
            self._btns["scroll_down"] = dn_r

        if not ordered:
            es = self.font_small.render("Present ArUco marker (0..39) or press [N] to add vehicle.", True, COLOR_TEXT_MUTED)
            self.screen.blit(es, es.get_rect(center=(ar.centerx, ar.y + 132)))
        else:
            for idx, v in enumerate(visible):
                ry = ar.y + 80 + idx * 24
                row_r = pygame.Rect(ar.x + 10, ry, ar.width - 20, 21)
                self._vehicle_row_hitboxes[v.vehicle_id] = row_r
                is_sel = v.vehicle_id == self.selected_vehicle_id
                if is_sel or v.vehicle_id == self._hovered_vehicle_id:
                    pygame.draw.rect(self.screen, COLOR_ELEV, row_r, border_radius=5)
                    pygame.draw.rect(self.screen, (250, 204, 21) if is_sel else COLOR_BORDER_LT, row_r, width=1, border_radius=5)

                pygame.draw.circle(self.screen, v.color, (row_r.x + 9, row_r.centery), 4)
                self.screen.blit(self.font_small.render(f"{v.display_label} [{v.source}]", True, COLOR_TEXT), (row_r.x + 18, row_r.y + 3))
                self.screen.blit(self.font_small.render(v.assigned_slot_id, True, COLOR_TEXT_SEC), (ar.x + 114, row_r.y + 3))

                if v.source == "CAM" and v.parking_verification_state in (
                    "CV_PARKED_VERIFIED",
                    "PARKING_MISMATCH",
                    "PARKING_REJECTED",
                    "PARKING_PENDING",
                    "ENTERING_SLOT",
                ):
                    st_map = {
                        "CV_PARKED_VERIFIED": ("CV OK", COLOR_GREEN),
                        "PARKING_MISMATCH": ("MISMATCH", COLOR_RED),
                        "PARKING_REJECTED": ("REJECTED", COLOR_RED),
                        "PARKING_PENDING": ("ALIGN CHK", COLOR_AMBER),
                        "ENTERING_SLOT": ("MANOEUVRE", COLOR_ACCENT),
                    }
                    st_txt, st_col = st_map[v.parking_verification_state]
                elif v.state == "exiting" and v.exit_queue_state == "EXITING":
                    st_txt, st_col = ("EXITING", COLOR_GREEN)
                elif v.state == "exiting" and v.exit_queue_pos > 0:
                    st_txt = f"QUEUED #{v.exit_queue_pos}"
                    st_col = COLOR_AMBER if v.is_waiting else COLOR_ACCENT
                elif v.state == "exiting":
                    st_txt, st_col = ("EXIT REQUESTED", COLOR_AMBER)
                elif v.state == "parked":
                    st_txt, st_col = ("PARKED", COLOR_GREEN)
                elif v.is_waiting:
                    st_txt, st_col = ((v.wait_reason or "WAITING")[:12], COLOR_RED)
                else:
                    st_txt, st_col = ("MOVING", COLOR_ACCENT)

                st_s = self.font_tiny.render(st_txt[:14], True, st_col)
                self.screen.blit(st_s, (ar.x + 166, row_r.y + 4))

                # Individual Exit / Cancel / Disabled action pill
                act_btn = pygame.Rect(row_r.right - 56, row_r.y + 2, 52, 17)
                if v.state == "parked":
                    pygame.draw.rect(self.screen, COLOR_RED_BG, act_btn, border_radius=4)
                    pygame.draw.rect(self.screen, COLOR_RED, act_btn, width=1, border_radius=4)
                    at = self.font_tiny.render("EXIT", True, COLOR_RED)
                    self.screen.blit(at, at.get_rect(center=act_btn.center))
                    self._vehicle_exit_hitboxes[v.vehicle_id] = act_btn
                elif v.state == "exiting" and v.exit_queue_state != "EXITING":
                    pygame.draw.rect(self.screen, COLOR_AMBER_BG, act_btn, border_radius=4)
                    pygame.draw.rect(self.screen, COLOR_AMBER, act_btn, width=1, border_radius=4)
                    at = self.font_tiny.render("CANCEL", True, COLOR_AMBER)
                    self.screen.blit(at, at.get_rect(center=act_btn.center))
                    self._vehicle_cancel_hitboxes[v.vehicle_id] = act_btn
                else:
                    pygame.draw.rect(self.screen, COLOR_BG, act_btn, border_radius=4)
                    pygame.draw.rect(self.screen, COLOR_BORDER, act_btn, width=1, border_radius=4)
                    dis_lbl = "IN ZONE" if v.state == "exiting" else "PARKING"
                    at = self.font_car.render(dis_lbl, True, COLOR_TEXT_MUTED)
                    self.screen.blit(at, at.get_rect(center=act_btn.center))

        # 4. Event Log
        hr = pygame.Rect(x0, 574, w, 128)
        pygame.draw.rect(self.screen, COLOR_CARD, hr, border_radius=12)
        pygame.draw.rect(self.screen, COLOR_BORDER, hr, width=1, border_radius=12)
        self.screen.blit(self.font_section.render("EVENT LOG (CLICK ROAD TO BLOCK • [V] MODE • [D] DBG)", True, COLOR_TEXT), (hr.x + 12, hr.y + 8))
        for idx, entry in enumerate(self.manager.event_history[:5]):
            ry = hr.y + 30 + idx * 18
            self.screen.blit(self.font_tiny.render(entry.timestamp, True, COLOR_TEXT_MUTED), (hr.x + 14, ry + 1))
            self.screen.blit(self.font_small.render(entry.message[:48], True, COLOR_TEXT), (hr.x + 64, ry))


def run_aerial_simulation(
    camera_index: int = config.CAMERA_INDEX,
    use_webcam: bool = True,
    video_path: Optional[Path] = None,
) -> None:
    """Entry point to launch the Mode 2 Aerial-Image Digital Twin."""
    sim = AerialParkingSimulator(camera_index=camera_index, use_webcam=use_webcam, video_path=video_path)
    sim.run()


if __name__ == "__main__":
    run_aerial_simulation()
