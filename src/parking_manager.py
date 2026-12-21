"""
Intelligent Parking & Traffic Management Module.

Coordinates:
  - 12 parking slots (P1-P12) & complete 12-stage vehicle lifecycle
  - Multi-factor weighted normalized slot allocation (distance, travel time,
    congestion, route turns, accessibility/priority) + baseline comparison mode
  - NetworkX congestion-aware & blockage-aware dynamic rerouting
  - Lane following, collision avoidance, traffic signals, and entrance/exit queues
  - 6 traffic scenarios (Normal, Peak-Hour, Entrance Congestion, Exit Congestion,
    Road Blockage, Nearly Full) and optional synthetic traffic for testing/benchmarking
  - CV occupancy synchronization & SimulationMetrics telemetry
"""

from dataclasses import dataclass, field
from datetime import datetime
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import networkx as nx
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.collision_manager import CollisionManager
from src.exit_queue_manager import (
    EXIT_APPROACHING,
    EXIT_COMPLETED,
    EXIT_QUEUED,
    EXIT_READY,
    EXIT_REQUESTED,
    EXITING,
    ExitQueueManager,
)
from src.marker_detector import angular_diff_mod180
from src.occupancy_detector import (
    ParkingManoeuvreVerifier,
    ParkingVerificationResult,
)
from src.path_planner import (
    ALL_ROUTING_MODES,
    ROUTING_MODE_CONGESTION,
    ROUTING_MODE_SAFEST,
    ROUTING_MODE_SHORTEST,
    PathPlanner,
)
from src.simulation_metrics import SimulationMetrics
from src.traffic_monitor import (
    STATE_EXIT_CONFLICT_ZONE_ENTERED,
    STATE_EXIT_QUEUED,
    STATE_EXIT_REQUESTED,
    STATE_PHYSICALLY_EXIT_VERIFIED,
    STATE_SIMULATED_EXIT_COMPLETED,
    CheckpointMonitor,
    JunctionAndConflictMonitor,
)
from src.traffic_signal import TrafficSignalManager
from src.trajectory_analyzer import TrajectoryAnalyzer
from src.vehicle_marker_manager import (
    CentralMarkerRegistry,
    VehicleMarkerRegistry,
    get_marker_id_for_vehicle,
    is_infrastructure_marker_id,
)

SCENARIO_NORMAL = "Normal"
SCENARIO_PEAK = "Peak-Hour"
SCENARIO_ENTRANCE_CONG = "Entrance Congestion"
SCENARIO_EXIT_CONG = "Exit Congestion"
SCENARIO_BLOCKAGE = "Road Blockage"
SCENARIO_NEARLY_FULL = "Nearly Full"

ALL_SCENARIOS: Tuple[str, ...] = (
    SCENARIO_NORMAL,
    SCENARIO_PEAK,
    SCENARIO_ENTRANCE_CONG,
    SCENARIO_EXIT_CONG,
    SCENARIO_BLOCKAGE,
    SCENARIO_NEARLY_FULL,
)

VEHICLE_COLORS: List[Tuple[int, int, int]] = [
    (56, 189, 248),   # Cyan-blue
    (251, 146, 60),   # Amber-orange
    (167, 139, 250),  # Soft violet
    (52, 211, 153),   # Emerald
    (244, 114, 182),  # Rose
    (250, 204, 21),   # Gold
    (96, 165, 250),   # Cobalt blue
    (248, 113, 113),  # Coral
]


def _shortest_angle_diff(current_deg: float, target_deg: float) -> float:
    return (target_deg - current_deg + 180.0) % 360.0 - 180.0


def init_lower_or(val: str) -> str:
    return val if val in ("available", "occupied", "unknown") else "unknown"


@dataclass
class ParkingSlot:
    """Represents a single parking bay inside the 2D facility."""

    slot_id: str
    row: int
    rect: Tuple[int, int, int, int]
    entry_aisle_y: float
    park_pos: Tuple[float, float]
    status: str = "available"          # "available", "reserved", "occupied", or "unknown"
    vehicle_id: Optional[int] = None
    cv_status: str = "unknown"         # Latest confirmed live camera CV occupancy
    polygon: Optional[List[List[float]]] = None
    orientation_deg: float = -90.0
    static_status: str = "available"   # Initial static aerial-image classification
    occupancy_source: str = "empty"    # "empty", "static_photo", "live_cam", or "sim"
    occupancy_origin: str = "EMPTY"    # "EMPTY", "STATIC_PHOTO", "LIVE_CAMERA", "SIMULATION"
    cv_observed_vehicle_id: Optional[int] = None
    cv_mismatch_alert: Optional[str] = None


@dataclass
class Vehicle:
    """Represents an active or parked vehicle in the digital twin."""

    vehicle_id: int
    display_label: str
    source: str                        # "CAM" (ArUco webcam) or "SIM" (synthetic)
    assigned_slot_id: str
    x: float
    y: float
    render_x: float
    render_y: float
    angle_deg: float
    display_angle_deg: float = 90.0
    lane_shift: float = 0.0
    waypoints: List[Tuple[float, float]] = field(default_factory=list)
    segment_ids: List[Optional[str]] = field(default_factory=list)
    route_nodes: List[str] = field(default_factory=list)
    estimated_distance: float = 0.0
    route_cost: float = 0.0
    state: str = "moving"              # "moving", "parked", or "exiting"
    color: Tuple[int, int, int] = (56, 189, 248)
    priority: float = 1.0
    is_waiting: bool = False
    wait_reason: Optional[str] = None
    speed_factor: float = 1.0
    blocked_no_route: bool = False
    rerouted_timer: float = 0.0
    travel_time_s: float = 0.0
    waiting_time_s: float = 0.0
    exit_wait_s: float = 0.0
    parked_elapsed_s: float = 0.0
    auto_stay_duration_s: Optional[float] = None

    # ArUco identity, live CV tracking & verification fields
    aruco_marker_id: Optional[int] = None
    observed_slot_id: Optional[str] = None
    cv_track_state: str = "NONE"             # DETECTED, TRACKED, LOST_TEMP, RECOVERED, LOST, NONE
    parking_verification_state: str = "APPROACHING"  # APPROACHING, ENTERING_SLOT, PARKING_PENDING, CV_PARKED_VERIFIED, PARKING_MISMATCH, SIM_PARKED, DEPARTING
    cv_cam_center: Optional[Tuple[float, float]] = None
    cv_aoi_center: Optional[Tuple[float, float]] = None
    cv_heading_deg: Optional[float] = None
    cv_direction_deg: Optional[float] = None
    cv_speed_px: float = 0.0
    cv_is_stationary: bool = False
    cv_confidence: float = 0.0
    cv_pos_valid: bool = False
    cv_angle_valid: bool = False
    cv_verify_streak: int = 0
    cv_exit_streak: int = 0
    last_cv_update_ts: float = 0.0
    entry_timestamp: str = ""
    entry_elapsed_s: float = 0.0
    park_confirmed_timestamp: Optional[str] = None
    park_confirmed_elapsed_s: Optional[float] = None
    exit_timestamp: Optional[str] = None
    exit_elapsed_s: Optional[float] = None

    # Exit Queue coordination & deadlock recovery telemetry
    exit_queue_state: Optional[str] = None
    exit_queue_pos: int = 0
    exit_holding_in_bay: bool = False
    stuck_wait_s: float = 0.0
    deadlock_override_timer: float = 0.0

    # Extended ArUco pose, footprint alignment, checkpoint & trajectory intelligence
    cv_footprint_containment: float = 0.0
    cv_center_error_px: float = 0.0
    cv_angle_error_deg: float = 0.0
    cv_adjacent_overlap: float = 0.0
    cv_stationary_duration_s: float = 0.0
    cv_pose_reliable: bool = True
    cv_motion_mode: str = "STATIONARY"
    parking_manoeuvre_stage: str = "PARKING_ALLOCATED"
    cv_footprint_polygon: List[Tuple[float, float]] = field(default_factory=list)
    cv_trajectory_history: List[Tuple[float, float]] = field(default_factory=list)
    last_checkpoint: str = "-"
    active_warnings: List[str] = field(default_factory=list)
    physical_exit_verified: bool = False
    exit_verification_status: str = ""


@dataclass
class AllocationExplanation:
    """Multi-factor explainable decision snapshot for a slot allocation."""

    vehicle_id: int
    display_label: str
    source: str
    slot_id: str
    distance_px: float
    est_travel_time_s: float
    weighted_cost: float
    route_congestion_pct: int
    turn_count: int
    accessibility_penalty: float
    combined_score: float
    available_slots: int
    explanation: str


@dataclass
class EventEntry:
    timestamp: str
    level: str  # "info", "assigned", "parked", "exit", "reroute", "warning", "reset"
    message: str


class ParkingManager:
    """Coordinates parking, traffic signals, collisions, queues, scenarios & metrics."""

    def __init__(
        self,
        allocation_mode: str = "intelligent",
        planner_override: Optional[PathPlanner] = None,
        slots_override: Optional[List[ParkingSlot]] = None,
        signal_intersections: Optional[Dict[str, Tuple[float, float]]] = None,
        collision_manager_override: Optional[CollisionManager] = None,
        entrance_pos: Tuple[float, float] = config.ENTRANCE_POS,
        exit_pos: Tuple[float, float] = config.EXIT_POS,
        vehicle_speed_px: float = config.VEHICLE_SPEED_PX_PER_SEC,
        safe_follow_px: float = config.SAFE_FOLLOW_DISTANCE_PX,
        lane_offset_px: float = config.LANE_OFFSET_PX,
        default_blockage_segment: str = "West-Lower",
        routing_mode: Optional[str] = None,
    ) -> None:
        self.allocation_mode = allocation_mode  # "intelligent" or "baseline"
        if routing_mode in ALL_ROUTING_MODES:
            self.routing_mode: str = str(routing_mode)
        else:
            self.routing_mode = (
                ROUTING_MODE_SHORTEST if allocation_mode == "baseline" else ROUTING_MODE_CONGESTION
            )
        self.planner = planner_override if planner_override is not None else PathPlanner()
        self.signal_manager = TrafficSignalManager(intersections=signal_intersections, adaptive=True)
        self.collision_manager = (
            collision_manager_override if collision_manager_override is not None else CollisionManager()
        )
        self.planner.set_static_obstacles(self.collision_manager.static_obstacles)
        self.metrics = SimulationMetrics()

        self.entrance_pos = entrance_pos
        self.exit_pos = exit_pos
        self.vehicle_speed_px = float(vehicle_speed_px)
        self.safe_follow_px = float(safe_follow_px)
        self.lane_offset_px = float(lane_offset_px)
        self._default_blockage_segment = (
            default_blockage_segment
            if default_blockage_segment in self.planner.segment_geometries
            else next(iter(self.planner.segment_geometries), "")
        )

        self.slots: List[ParkingSlot] = (
            list(slots_override) if slots_override is not None else self._create_slots()
        )
        self._slot_lookup: Dict[str, ParkingSlot] = {s.slot_id: s for s in self.slots}
        self.vehicles: Dict[int, Vehicle] = {}
        self.registration_order: List[int] = []
        self.entrance_queue: List[Tuple[int, str, Optional[float], float]] = []
        self.event_history: List[EventEntry] = []
        self.last_allocation: Optional[AllocationExplanation] = None
        self.last_event_message: str = "Facility ready — waiting for ArUco vehicle markers"
        self.marker_registry = CentralMarkerRegistry()
        self.unmatched_cv_slot_ids: List[str] = []
        self._logged_unmatched_slots: Set[str] = set()
        self.cv_mismatch_alerts: List[str] = []
        self.cv_events: List[Dict[str, object]] = []
        self._cv_prev_timestamps: Dict[int, float] = {}
        self.completed_lifecycles: List[Dict[str, object]] = []
        self.exit_queue_manager = ExitQueueManager(
            planner=self.planner,
            slots=self.slots,
            vehicle_length_px=self.collision_manager.vehicle_length_px,
            vehicle_width_px=self.collision_manager.vehicle_width_px,
            safe_follow_px=self.safe_follow_px,
            lane_offset_px=self.lane_offset_px,
        )

        # Configure landmark coordinates & checkpoints cleanly from facility graph
        node_pos_map = {
            nid: data["pos"]
            for nid, data in self.planner.graph.nodes(data=True)
            if "pos" in data
        }
        self.marker_registry.configure_from_facility(
            node_positions=node_pos_map,
            entrance_pos=self.entrance_pos,
            exit_pos=self.exit_pos,
            merge_pos=self.exit_queue_manager.merge_pos,
        )
        ent_dir = (1.0, 0.0)
        if self.planner.graph.has_node(self.planner.entrance_node):
            nbrs = list(self.planner.graph.neighbors(self.planner.entrance_node))
            if nbrs:
                np1 = self.planner.get_node_pos(nbrs[0])
                ent_dir = (np1[0] - self.entrance_pos[0], np1[1] - self.entrance_pos[1])
        ext_dir = (
            self.exit_pos[0] - self.exit_queue_manager.merge_pos[0],
            self.exit_pos[1] - self.exit_queue_manager.merge_pos[1],
        )
        self.parking_verifier = ParkingManoeuvreVerifier(
            vehicle_length_px=self.collision_manager.vehicle_length_px,
            vehicle_width_px=self.collision_manager.vehicle_width_px,
        )
        self.trajectory_analyzer = TrajectoryAnalyzer()
        self.checkpoint_monitor = CheckpointMonitor(
            entrance_pos=self.entrance_pos,
            entrance_dir=ent_dir,
            exit_pos=self.exit_pos,
            exit_dir=ext_dir,
        )
        self.junction_monitor = JunctionAndConflictMonitor(
            registry=self.marker_registry,
            segment_geometries=self.planner.segment_geometries,
        )
        self._junction_segment_loads: Dict[str, float] = {}

        self.scenario: str = SCENARIO_NORMAL
        self.auto_traffic_enabled: bool = False
        self._next_sim_seq: int = 1
        self._spawn_timer: float = 0.0
        self._exit_gate_cooldown: float = 0.0
        self._reroute_check_timer: float = 0.0

        self._log_event("info", f"System initialized — {len(self.slots)} parking slots ready")

    @classmethod
    def from_aerial_facility(
        cls,
        allocation_mode: str = "intelligent",
        layout_path: Path = config.PARKING_LAYOUT_FILE,
        road_path: Path = config.ROAD_NETWORK_FILE,
        routing_mode: Optional[str] = None,
    ) -> "ParkingManager":
        """Build a ParkingManager operating on extracted AOI spaces and NetworkX roads."""
        from src.facility_data_manager import (
            build_networkx_from_facility,
            load_parking_layout,
            load_road_network,
        )

        spaces = load_parking_layout(layout_path)
        nodes, segments, entry_node, exit_node, controlled_nodes = load_road_network(road_path)
        graph, seg_geoms, blocked_defaults, slot_meta, node_lookup = build_networkx_from_facility(
            spaces, nodes, segments
        )

        planner = PathPlanner(
            custom_graph=graph,
            segment_geometries=seg_geoms,
            controlled_nodes=set(controlled_nodes),
            entrance_node=entry_node,
            exit_node=exit_node,
            segment_capacity=config.AERIAL_SEGMENT_CAPACITY,
            vehicle_speed=config.AERIAL_VEHICLE_SPEED_PX,
            slot_meta=slot_meta,
            blocked_defaults=blocked_defaults,
        )

        slots: List[ParkingSlot] = []
        for sp in spaces:
            xs = [p[0] for p in sp.polygon]
            ys = [p[1] for p in sp.polygon]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
            aisle_y = node_lookup[sp.access_node_id][1] if sp.access_node_id in node_lookup else sp.centroid[1]
            st_lower = sp.static_occupancy.lower()
            init_status = "occupied" if st_lower == "occupied" else ("unknown" if st_lower == "unknown" else "available")
            init_src = "static_photo" if st_lower == "occupied" else "empty"
            slots.append(
                ParkingSlot(
                    slot_id=sp.space_id,
                    row=sp.row,
                    rect=(int(round(x0)), int(round(y0)), int(round(x1 - x0)), int(round(y1 - y0))),
                    entry_aisle_y=float(aisle_y),
                    park_pos=sp.centroid,
                    status=init_status,
                    vehicle_id=None,
                    cv_status=st_lower if st_lower in ("available", "occupied", "unknown") else "unknown",
                    polygon=sp.polygon,
                    orientation_deg=sp.orientation_deg,
                    static_status=init_lower_or(st_lower),
                    occupancy_source=init_src,
                    occupancy_origin="STATIC_PHOTO" if st_lower == "occupied" else "EMPTY",
                )
            )

        bay_widths = sorted(sp.width_px for sp in spaces if sp.width_px > 10.0)
        bay_heights = sorted(sp.height_px for sp in spaces if sp.height_px > 10.0)
        med_bay_w = bay_widths[len(bay_widths) // 2] if bay_widths else 74.0
        med_bay_d = bay_heights[len(bay_heights) // 2] if bay_heights else 120.0
        v_scale = min(1.0, max(0.45, med_bay_w / 80.0))

        # Proportional vehicle dimensions matched cleanly to bay geometry & aisle width
        veh_len = min(med_bay_d * 0.68, max(46.0, 82.0 * v_scale))
        veh_wid = min(med_bay_w * 0.47, max(20.0, 36.0 * v_scale))
        scaled_lane_off = round(max(13.0, min(16.0, max(veh_wid * 0.52, 18.0 * v_scale))), 1)
        scaled_emerg_stop = max(veh_len * 1.18, 56.0 * v_scale)
        scaled_safe_follow = max(veh_len * 1.48, 76.0 * v_scale)
        scaled_speed = config.AERIAL_VEHICLE_SPEED_PX * max(0.75, v_scale)

        static_obs: List[Tuple[str, float, float, float, float, float]] = [
            (
                sp.space_id,
                float(sp.centroid[0]),
                float(sp.centroid[1]),
                float(sp.orientation_deg),
                max(veh_len, float(sp.height_px) * 0.74),
                max(veh_wid, float(sp.width_px) * 0.58),
            )
            for sp in spaces
            if sp.static_occupancy.upper() == "OCCUPIED"
        ]

        sig_intersections = {nid: node_lookup[nid] for nid in controlled_nodes if nid in node_lookup}
        coll_mgr = CollisionManager(
            safe_follow_px=scaled_safe_follow,
            emergency_stop_px=scaled_emerg_stop,
            intersection_radius_px=max(32.0, 52.0 * v_scale),
            stop_line_outer_px=max(44.0, 70.0 * v_scale),
            vehicle_length_px=veh_len,
            vehicle_width_px=veh_wid,
            opposing_clear_lat_px=max(veh_wid * 0.92, 21.0),
            static_obstacles=static_obs,
        )
        default_blk = "Lower-West" if "Lower-West" in seg_geoms else (next(iter(seg_geoms), ""))
        return cls(
            allocation_mode=allocation_mode,
            planner_override=planner,
            slots_override=slots,
            signal_intersections=sig_intersections,
            collision_manager_override=coll_mgr,
            entrance_pos=node_lookup[entry_node],
            exit_pos=node_lookup[exit_node],
            vehicle_speed_px=scaled_speed,
            safe_follow_px=scaled_safe_follow,
            lane_offset_px=scaled_lane_off,
            default_blockage_segment=default_blk,
            routing_mode=routing_mode,
        )

    def _active_routing_mode(self) -> str:
        if self.allocation_mode == "baseline":
            return ROUTING_MODE_SHORTEST
        return self.routing_mode if self.routing_mode in ALL_ROUTING_MODES else ROUTING_MODE_CONGESTION

    def set_routing_mode(self, mode: str) -> str:
        """Switch routing strategy cleanly between shortest_distance, congestion_aware, and safest."""
        if mode not in ALL_ROUTING_MODES:
            raise ValueError(f"Unsupported routing mode '{mode}'. Expected one of {ALL_ROUTING_MODES}.")
        self.routing_mode = mode
        if mode == ROUTING_MODE_SHORTEST and self.allocation_mode == "baseline":
            pass
        self.last_event_message = f"Routing mode set to {mode.upper().replace('_', ' ')}"
        self._log_event("info", self.last_event_message)
        return self.routing_mode

    @staticmethod
    def get_vehicle_lifecycle_label(vehicle: Vehicle) -> str:
        """Return standardized human-readable lifecycle badge for UI & diagnostics."""
        if vehicle.state == "parked":
            return "PARKED"
        if vehicle.state == "exiting":
            qst = vehicle.exit_queue_state
            if qst == EXITING:
                return "EXITING"
            if qst == EXIT_REQUESTED:
                return "EXIT REQUESTED"
            if qst == EXIT_COMPLETED:
                return "COMPLETED"
            if vehicle.exit_queue_pos > 0:
                if qst == EXIT_READY and vehicle.is_waiting:
                    return f"QUEUED #{vehicle.exit_queue_pos} READY"
                return f"QUEUED #{vehicle.exit_queue_pos}"
            return "EXIT REQUESTED"
        if vehicle.is_waiting:
            return vehicle.wait_reason or "WAITING"
        return "MOVING"

    def _log_event(self, level: str, message: str) -> None:
        now_str = datetime.now().strftime("%H:%M:%S")
        self.event_history.insert(0, EventEntry(timestamp=now_str, level=level, message=message))
        if len(self.event_history) > 40:
            self.event_history.pop()

    def _record_cv_event(
        self,
        event_type: str,
        vehicle_id: int,
        marker_id: Optional[int],
        confidence: float,
        pos: Optional[Tuple[float, float]],
        details: str,
        source: str = "LIVE_CAMERA",
    ) -> None:
        self.cv_events.insert(
            0,
            {
                "source": source,
                "vehicle_id": int(vehicle_id),
                "marker_id": int(marker_id) if marker_id is not None else None,
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "confidence": round(float(confidence), 3),
                "event_type": event_type,
                "spatial_pos": (round(pos[0], 1), round(pos[1], 1)) if pos is not None else None,
                "details": details,
            },
        )
        if len(self.cv_events) > 80:
            self.cv_events.pop()

    def _create_slots(self) -> List[ParkingSlot]:
        slots: List[ParkingSlot] = []
        slot_w, slot_h, gap_x, start_x = 80, 100, 14, 152
        row_configs = [
            (0, 216, 166.0),
            (1, 416, 366.0),
        ]
        slot_num = 1
        for row_idx, top_y, aisle_y in row_configs:
            for col_idx in range(6):
                x = start_x + col_idx * (slot_w + gap_x)
                cx = x + slot_w / 2.0
                cy = top_y + slot_h / 2.0
                slots.append(
                    ParkingSlot(
                        slot_id=f"P{slot_num}",
                        row=row_idx,
                        rect=(x, top_y, slot_w, slot_h),
                        entry_aisle_y=aisle_y,
                        park_pos=(cx, cy),
                    )
                )
                slot_num += 1
        return slots

    def _recompute_traffic_loads(self) -> None:
        """Count active vehicles once per vehicle + 1-hop immediate lookahead."""
        loads: Dict[str, float] = {seg: 0.0 for seg in self.planner.segment_geometries}
        peak_mult = 1.5 if self.scenario in (SCENARIO_PEAK, SCENARIO_ENTRANCE_CONG) else 1.0

        for vehicle in self.vehicles.values():
            if vehicle.state not in ("moving", "exiting") or not vehicle.segment_ids:
                continue

            current_seg = vehicle.segment_ids[0]
            if current_seg is not None and current_seg in loads:
                loads[current_seg] += 1.0 * peak_mult

            for seg in vehicle.segment_ids[1:]:
                if seg is not None and seg != current_seg:
                    if seg in loads:
                        loads[seg] += 0.35 * peak_mult
                    break

        for seg_id, j_load in self._junction_segment_loads.items():
            if seg_id in loads:
                loads[seg_id] += 0.65 * j_load

        self.planner.update_segment_loads(loads)

    def _is_entrance_clear(self) -> bool:
        ex, ey = self.entrance_pos
        for v in self.vehicles.values():
            if v.state != "parked" and math.hypot(v.x - ex, v.y - ey) < self.safe_follow_px:
                return False
        return True

    def is_vehicle_queued(self, vehicle_id: int) -> bool:
        return any(q[0] == vehicle_id for q in self.entrance_queue)

    def register_vehicle(
        self,
        vehicle_id: int,
        source: str = "CAM",
        priority: float = 1.0,
        auto_stay_duration_s: Optional[float] = None,
    ) -> Tuple[bool, str]:
        """
        Register a vehicle (CAM or SIM). If the entrance gate is temporarily
        occupied, enqueue it cleanly rather than spawning overlapping cars.
        """
        if source == "CAM" and is_infrastructure_marker_id(vehicle_id):
            return False, f"Marker ID {vehicle_id:02d} is reserved for facility reference/landmark role."

        if vehicle_id in self.vehicles or self.is_vehicle_queued(vehicle_id):
            return False, f"Vehicle {vehicle_id:02d} is already registered."

        available_ids = [s.slot_id for s in self.slots if s.status == "available"]
        if not available_ids:
            self.last_event_message = f"LOT FULL: Cannot register V{vehicle_id:02d}"
            self._log_event("warning", f"Lot full — rejected V{vehicle_id:02d}")
            return False, self.last_event_message

        if not self._is_entrance_clear():
            self.entrance_queue.append(
                (vehicle_id, source, auto_stay_duration_s, self.metrics.sim_elapsed_s)
            )
            lbl = f"S{vehicle_id - 100:02d}" if source == "SIM" else f"V{vehicle_id:02d}"
            self.last_event_message = f"{lbl} queued at ENTRANCE (queue={len(self.entrance_queue)})"
            self._log_event("info", f"{lbl} entered entrance queue")
            return True, self.last_event_message

        return self._dispatch_vehicle_now(vehicle_id, source, priority, auto_stay_duration_s)

    def _dispatch_vehicle_now(
        self,
        vehicle_id: int,
        source: str,
        priority: float = 1.0,
        auto_stay_duration_s: Optional[float] = None,
        initial_wait_s: float = 0.0,
    ) -> Tuple[bool, str]:
        already_assigned = {v.assigned_slot_id for v in self.vehicles.values()}
        available_ids = [
            s.slot_id
            for s in self.slots
            if s.status == "available" and s.vehicle_id is None and s.slot_id not in already_assigned
        ]
        if not available_ids:
            return False, "Facility full."

        self._recompute_traffic_loads()
        t0 = time.perf_counter()
        occupied_ids = {s.slot_id for s in self.slots if s.status != "available"}

        r_mode = self._active_routing_mode()
        try:
            if self.allocation_mode == "baseline" or r_mode == ROUTING_MODE_SHORTEST:
                if self.allocation_mode == "baseline":
                    best_slot_id, route_plan = self.planner.select_nearest_baseline_slot(available_ids)
                else:
                    evals = self.planner.evaluate_slots_multifactor(
                        available_ids,
                        occupied_slot_ids=occupied_ids,
                        vehicle_priority=priority,
                        routing_mode=ROUTING_MODE_SHORTEST,
                    )
                    best_slot_id, route_plan = evals[0].slot_id, evals[0].plan
                combined_score = route_plan.raw_distance
                turn_count = route_plan.turn_count
                acc_pen = 0.0
                reason = f"Shortest-distance slot {best_slot_id} ({int(route_plan.raw_distance)}px)"
            else:
                evals = self.planner.evaluate_slots_multifactor(
                    available_ids,
                    occupied_slot_ids=occupied_ids,
                    vehicle_priority=priority,
                    routing_mode=r_mode,
                )
                top = evals[0]
                best_slot_id = top.slot_id
                route_plan = top.plan
                combined_score = top.combined_score
                turn_count = top.turn_count
                acc_pen = top.accessibility_penalty

                if "S_MID" in route_plan.node_path:
                    reason = f"{best_slot_id} via South-Lane detour (score={combined_score:.2f})"
                elif len(evals) > 1 and evals[1].plan.weighted_cost > route_plan.weighted_cost + 20:
                    runner = evals[1]
                    reason = (
                        f"{best_slot_id} (score={combined_score:.2f}, {route_plan.route_congestion_pct}% load) "
                        f"over {runner.slot_id}"
                    )
                else:
                    reason = (
                        f"{best_slot_id} (score={combined_score:.2f}, "
                        f"{int(route_plan.raw_distance)}px, {turn_count} turns)"
                    )
        except nx.NetworkXNoPath:
            self.last_event_message = f"No reachable slot for V{vehicle_id:02d} (roads blocked)"
            self._log_event("warning", f"No reachable slot for V{vehicle_id:02d}")
            return False, self.last_event_message

        alloc_ms = (time.perf_counter() - t0) * 1000.0
        slot = self._slot_lookup[best_slot_id]
        slot.status = "reserved"
        slot.vehicle_id = vehicle_id
        slot.occupancy_source = "live_cam" if source == "CAM" else "sim"
        slot.occupancy_origin = "LIVE_CAMERA" if source == "CAM" else "SIMULATION"

        marker_id = get_marker_id_for_vehicle(vehicle_id) if source == "CAM" else None
        if marker_id is not None:
            try:
                self.marker_registry.bind(vehicle_id, marker_id)
            except ValueError:
                pass

        label = f"S{vehicle_id - 100:02d}" if source == "SIM" else f"V{vehicle_id:02d}"
        start_x, start_y = self.entrance_pos
        color = VEHICLE_COLORS[vehicle_id % len(VEHICLE_COLORS)]

        # Right-hand lane start offset along initial route direction
        if route_plan.waypoints:
            wx, wy = route_plan.waypoints[0]
            init_angle = math.degrees(math.atan2(-(wy - start_y), wx - start_x))
        else:
            init_angle = 90.0
        init_rad = math.radians(init_angle)
        iux, iuy = math.cos(init_rad), -math.sin(init_rad)
        init_shift = self.lane_offset_px
        now_hms = datetime.now().strftime("%H:%M:%S")
        vehicle = Vehicle(
            vehicle_id=vehicle_id,
            display_label=label,
            source=source,
            assigned_slot_id=slot.slot_id,
            x=start_x,
            y=start_y,
            render_x=start_x - iuy * init_shift,
            render_y=start_y + iux * init_shift,
            angle_deg=init_angle,
            display_angle_deg=init_angle,
            lane_shift=init_shift,
            waypoints=list(route_plan.waypoints),
            segment_ids=list(route_plan.segment_ids),
            route_nodes=list(route_plan.node_path),
            estimated_distance=route_plan.raw_distance,
            route_cost=route_plan.weighted_cost,
            state="moving",
            color=color,
            priority=priority,
            waiting_time_s=float(initial_wait_s),
            auto_stay_duration_s=auto_stay_duration_s,
            aruco_marker_id=marker_id,
            entry_timestamp=now_hms,
            entry_elapsed_s=self.metrics.sim_elapsed_s,
        )

        self.vehicles[vehicle_id] = vehicle
        self.registration_order.append(vehicle_id)
        self.metrics.record_allocation(route_plan.raw_distance, route_plan.weighted_cost, alloc_ms)
        self._recompute_traffic_loads()

        self.last_allocation = AllocationExplanation(
            vehicle_id=vehicle_id,
            display_label=label,
            source=source,
            slot_id=slot.slot_id,
            distance_px=route_plan.raw_distance,
            est_travel_time_s=route_plan.estimated_travel_time_s,
            weighted_cost=route_plan.weighted_cost,
            route_congestion_pct=route_plan.route_congestion_pct,
            turn_count=turn_count,
            accessibility_penalty=acc_pen,
            combined_score=combined_score,
            available_slots=len(available_ids),
            explanation=reason,
        )

        self.last_event_message = f"{label} [{source}] -> {slot.slot_id} ({int(route_plan.raw_distance)}px)"
        self._log_event("assigned", f"{label} [{source}]: {reason}")
        return True, self.last_event_message

    def spawn_synthetic_vehicle(self, auto_stay_duration_s: Optional[float] = 9.0) -> Tuple[bool, str]:
        """Spawn a simulated test vehicle (clearly tagged SIM, distinct from CAM)."""
        vid = 100 + self._next_sim_seq
        self._next_sim_seq += 1
        return self.register_vehicle(vid, source="SIM", auto_stay_duration_s=auto_stay_duration_s)

    def request_vehicle_exit(self, vehicle_id: int) -> Tuple[bool, str]:
        vehicle = self.vehicles.get(vehicle_id)
        if vehicle is None:
            if any(int(c.get("vehicle_id", -1)) == vehicle_id for c in self.completed_lifecycles):
                return False, f"Vehicle {vehicle_id:02d} has already departed."
            return False, f"Vehicle {vehicle_id:02d} not found."
        if vehicle.state == "moving":
            return False, f"{vehicle.display_label} is still parking."
        if vehicle.state == "exiting" or self.exit_queue_manager.is_enqueued(vehicle_id):
            return False, f"{vehicle.display_label} is already exiting."

        self._recompute_traffic_loads()
        r_mode = self._active_routing_mode()
        try:
            exit_plan = self.planner.plan_exit_route(
                vehicle.assigned_slot_id,
                ignore_congestion=(r_mode == ROUTING_MODE_SHORTEST),
                routing_mode=r_mode,
            )
        except nx.NetworkXNoPath:
            self.last_event_message = f"Exit path blocked for {vehicle.display_label}"
            self._log_event("warning", f"Exit path blocked for {vehicle.display_label}")
            return False, self.last_event_message

        vehicle.state = "exiting"
        vehicle.exit_queue_state = EXIT_REQUESTED
        vehicle.parking_verification_state = "DEPARTING"
        vehicle.waypoints = list(exit_plan.waypoints)
        vehicle.segment_ids = list(exit_plan.segment_ids)
        vehicle.route_nodes = list(exit_plan.node_path)
        vehicle.estimated_distance = exit_plan.raw_distance
        vehicle.route_cost = exit_plan.weighted_cost
        vehicle.exit_wait_s = 0.0
        vehicle.stuck_wait_s = 0.0

        _, entry = self.exit_queue_manager.register_exit(
            vehicle_id=vehicle_id,
            display_label=vehicle.display_label,
            slot_id=vehicle.assigned_slot_id,
            now_s=self.metrics.sim_elapsed_s,
        )
        self.exit_queue_manager.schedule(
            self.vehicles, self.planner, now_s=self.metrics.sim_elapsed_s
        )
        self._sync_exit_queue_fields()
        self._recompute_traffic_loads()

        self.last_event_message = f"{vehicle.display_label} queued EXIT #{entry.queue_position} ({vehicle.assigned_slot_id})"
        self._log_event("exit", f"{vehicle.display_label} queued EXIT #{entry.queue_position} from {vehicle.assigned_slot_id}")
        return True, self.last_event_message

    def _sync_exit_queue_fields(self) -> None:
        """Propagate scheduled ExitQueueManager ranks & states onto every active vehicle."""
        for v in self.vehicles.values():
            entry = self.exit_queue_manager.get_entry(v.vehicle_id)
            if entry is not None:
                v.exit_queue_state = entry.state
                v.exit_queue_pos = entry.queue_position
                v.exit_holding_in_bay = entry.holding_in_bay
            elif v.state != "exiting":
                v.exit_queue_state = None
                v.exit_queue_pos = 0
                v.exit_holding_in_bay = False

    def cancel_vehicle_exit(self, vehicle_id: int) -> Tuple[bool, str]:
        """Cancel an active exit request cleanly and transfer queue/zone reservation."""
        vehicle = self.vehicles.get(vehicle_id)
        if vehicle is None:
            self.exit_queue_manager.release_vehicle(vehicle_id, completed=False)
            return False, f"Vehicle {vehicle_id:02d} not found."
        if vehicle.state != "exiting" and not self.exit_queue_manager.is_enqueued(vehicle_id):
            return False, f"{vehicle.display_label} has no active exit request."

        was_in_bay = bool(vehicle.exit_holding_in_bay)
        self.exit_queue_manager.release_vehicle(vehicle_id, completed=False)
        vehicle.exit_queue_state = None
        vehicle.exit_queue_pos = 0
        vehicle.exit_holding_in_bay = False
        vehicle.stuck_wait_s = 0.0
        vehicle.is_waiting = False
        vehicle.wait_reason = None

        slot = self._slot_lookup.get(vehicle.assigned_slot_id)
        at_bay = slot is not None and math.hypot(vehicle.x - slot.park_pos[0], vehicle.y - slot.park_pos[1]) <= 6.0
        if was_in_bay or at_bay:
            vehicle.state = "parked"
            vehicle.waypoints = []
            vehicle.parking_verification_state = "SIM_PARKED"
        else:
            # Re-route cleanly back from current road anchor to its assigned parking bay
            anchor = vehicle.route_nodes[1] if len(vehicle.route_nodes) >= 2 else (vehicle.route_nodes[0] if vehicle.route_nodes else None)
            if slot is not None and anchor is not None and anchor != slot.slot_id:
                try:
                    r_mode = self._active_routing_mode()
                    ret_plan = self.planner.plan_route(
                        anchor,
                        slot.slot_id,
                        ignore_congestion=(r_mode == ROUTING_MODE_SHORTEST),
                        routing_mode=r_mode,
                    )
                    vehicle.state = "moving"
                    vehicle.waypoints = [self.planner.get_node_pos(anchor)] + ret_plan.waypoints
                    vehicle.segment_ids = [vehicle.segment_ids[0] if vehicle.segment_ids else None] + ret_plan.segment_ids
                    vehicle.route_nodes = [vehicle.route_nodes[0]] + ret_plan.node_path
                    vehicle.parking_verification_state = "APPROACHING"
                except nx.NetworkXNoPath:
                    vehicle.state = "parked"
                    vehicle.waypoints = []
            else:
                vehicle.state = "parked"
                vehicle.waypoints = []

        self.exit_queue_manager.schedule(self.vehicles, self.planner, now_s=self.metrics.sim_elapsed_s)
        self._sync_exit_queue_fields()
        self._recompute_traffic_loads()
        self.last_event_message = f"Cancelled exit for {vehicle.display_label}"
        self._log_event("info", self.last_event_message)
        return True, self.last_event_message

    def remove_vehicle(self, vehicle_id: int, release_slot: bool = True) -> bool:
        """Safely remove a disappeared/dropped vehicle and free its exit reservation & slot."""
        vehicle = self.vehicles.pop(vehicle_id, None)
        if vehicle_id in self.registration_order:
            self.registration_order.remove(vehicle_id)
        self.entrance_queue = [q for q in self.entrance_queue if q[0] != vehicle_id]
        self.exit_queue_manager.release_vehicle(vehicle_id, completed=False)
        self.marker_registry.unbind_vehicle(vehicle_id)
        self.parking_verifier.clear_vehicle(vehicle_id)
        self.trajectory_analyzer.clear_vehicle(vehicle_id)
        self.checkpoint_monitor.release_vehicle(vehicle_id)
        self._cv_prev_timestamps.pop(vehicle_id, None)
        if vehicle is not None and release_slot:
            slot = self._slot_lookup.get(vehicle.assigned_slot_id)
            if slot is not None and slot.vehicle_id == vehicle_id and slot.static_status != "occupied":
                slot.status = "available"
                slot.vehicle_id = None
                slot.occupancy_source = "empty"
                slot.occupancy_origin = "EMPTY"
        self.exit_queue_manager.schedule(self.vehicles, self.planner, now_s=self.metrics.sim_elapsed_s)
        self._recompute_traffic_loads()
        return vehicle is not None

    def exit_oldest_parked(self) -> Tuple[bool, str]:
        for vid in self.registration_order:
            vehicle = self.vehicles.get(vid)
            if vehicle is not None and vehicle.state == "parked":
                return self.request_vehicle_exit(vid)
        return False, "No parked vehicles available to exit."

    def toggle_road_blockage(self, segment_id: str) -> bool:
        now_blocked = self.planner.toggle_segment_block(segment_id)
        if now_blocked:
            self._log_event("warning", f"Road BLOCKED: {segment_id}")
            self.last_event_message = f"Road {segment_id} BLOCKED — rerouting traffic"
            self.reroute_affected_vehicles(force_congestion_check=False)
        else:
            for v in self.vehicles.values():
                if v.blocked_no_route:
                    v.blocked_no_route = False
                    v.is_waiting = False
                    v.wait_reason = None
            self.reroute_affected_vehicles(force_congestion_check=False)
            self._log_event("info", f"Road reopened: {segment_id}")
            self.last_event_message = f"Road {segment_id} reopened"
        return now_blocked

    def set_scenario(self, scenario_name: str, spawn_if_empty: bool = True) -> None:
        """Apply one of the 6 traffic scenarios with real simulation effects."""
        self.scenario = scenario_name
        self._spawn_timer = 0.25

        if scenario_name == SCENARIO_NORMAL:
            self.planner.clear_blocked_segments()
            self.last_event_message = "Scenario: Normal Traffic"
            self._log_event("info", "Scenario: Normal Traffic")
        elif scenario_name == SCENARIO_PEAK:
            self.planner.clear_blocked_segments()
            self.last_event_message = "Scenario: Peak-Hour Traffic (elevated congestion sensitivity)"
            self._log_event("warning", "Scenario: Peak-Hour Traffic active")
            self._recompute_traffic_loads()
            self.reroute_affected_vehicles(force_congestion_check=True)
        elif scenario_name == SCENARIO_ENTRANCE_CONG:
            self.planner.clear_blocked_segments()
            self.last_event_message = "Scenario: Entrance Congestion (queued arrival wave)"
            self._log_event("warning", "Scenario: Entrance Congestion burst")
            if spawn_if_empty and self.available_count >= 3:
                for _ in range(3):
                    self.spawn_synthetic_vehicle(auto_stay_duration_s=10.0)
        elif scenario_name == SCENARIO_EXIT_CONG:
            self.planner.clear_blocked_segments()
            self.last_event_message = "Scenario: Exit Congestion (simultaneous departures)"
            self._log_event("warning", "Scenario: Exit Congestion")
            exited = 0
            for vid in list(self.registration_order):
                if self.vehicles[vid].state == "parked":
                    self.request_vehicle_exit(vid)
                    exited += 1
                    if exited >= 3:
                        break
        elif scenario_name == SCENARIO_BLOCKAGE:
            if not self.planner.blocked_segments and self._default_blockage_segment:
                self.planner.block_segment(self._default_blockage_segment)
                self._log_event("warning", f"Scenario: Road Blockage ({self._default_blockage_segment} closed)")
            self.last_event_message = "Scenario: Road Blockage — NetworkX detour active"
            self.reroute_affected_vehicles(force_congestion_check=False)
        elif scenario_name == SCENARIO_NEARLY_FULL:
            self.planner.clear_blocked_segments()
            self._prefill_nearly_full()
            self.last_event_message = f"Scenario: Nearly Full ({self.occupied_count + self.reserved_count}/{self.total_slots} occupied)"
            self._log_event("warning", f"Scenario: Nearly Full ({self.occupied_count + self.reserved_count}/{self.total_slots} occupied)")

    def _prefill_nearly_full(self) -> None:
        """Immediately fill up to (N-2) bays with stationary SIM vehicles to test scarcity."""
        target_occupied = max(2, self.total_slots - 2)
        while (self.occupied_count + self.reserved_count) < target_occupied and self.available_count > 0:
            vid = 100 + self._next_sim_seq
            self._next_sim_seq += 1
            avail = [s.slot_id for s in self.slots if s.status == "available"]
            if not avail:
                break
            sid = avail[0]
            slot = self._slot_lookup[sid]
            slot.status = "occupied"
            slot.vehicle_id = vid
            color = VEHICLE_COLORS[vid % len(VEHICLE_COLORS)]
            self.vehicles[vid] = Vehicle(
                vehicle_id=vid,
                display_label=f"S{vid - 100:02d}",
                source="SIM",
                assigned_slot_id=sid,
                x=slot.park_pos[0],
                y=slot.park_pos[1],
                render_x=slot.park_pos[0],
                render_y=slot.park_pos[1],
                angle_deg=-90.0,
                display_angle_deg=-90.0,
                state="parked",
                color=color,
                auto_stay_duration_s=18.0,
            )
            self.registration_order.append(vid)
        self._recompute_traffic_loads()

    def reroute_affected_vehicles(self, force_congestion_check: bool = False) -> int:
        """Recalculate NetworkX routes for moving/exiting vehicles while preventing oscillation."""
        self._recompute_traffic_loads()
        rerouted = 0
        r_mode = self._active_routing_mode()
        if r_mode == ROUTING_MODE_SHORTEST:
            force_congestion_check = False

        for vehicle in self.vehicles.values():
            if vehicle.state == "parked" or not vehicle.segment_ids or len(vehicle.route_nodes) < 2:
                continue

            hits_block = any(
                seg in self.planner.blocked_segments for seg in vehicle.segment_ids if seg is not None
            )
            hits_heavy_cong = force_congestion_check and any(
                self.planner.segment_congestion.get(seg, 0.0) >= 0.85
                for seg in vehicle.segment_ids[1:]
                if seg is not None
            )
            if not hits_block and not hits_heavy_cong:
                if vehicle.blocked_no_route:
                    vehicle.blocked_no_route = False
                    vehicle.wait_reason = None
                continue

            target_node = "EXIT" if vehicle.state == "exiting" else vehicle.assigned_slot_id
            prev_node = vehicle.route_nodes[0]
            next_node = vehicle.route_nodes[1]
            curr_seg_blocked = vehicle.segment_ids[0] in self.planner.blocked_segments

            # Current remaining weighted cost along existing route_nodes[1:] for anti-oscillation hysteresis
            curr_rem_cost = 0.0
            for i in range(1, len(vehicle.route_nodes) - 1):
                eu, ev = vehicle.route_nodes[i], vehicle.route_nodes[i + 1]
                if self.planner.graph.has_edge(eu, ev):
                    curr_rem_cost += self.planner._edge_weight_for_mode(
                        eu, ev, self.planner.graph[eu][ev], r_mode
                    )

            # Snap safely to prev_node if current edge is blocked, else next_node (never snap across bay obstacles)
            anchors = [prev_node] if curr_seg_blocked else [next_node]
            if curr_seg_blocked and prev_node not in self.planner.graph:
                snapped_n, _ = self.planner.snap_point_to_road(
                    (vehicle.x, vehicle.y), target_node=target_node, prefer_reachable=True
                )
                anchors = [snapped_n]
            found_plan = False
            for anchor in anchors:
                if anchor == target_node:
                    continue
                try:
                    plan = self.planner.plan_route(
                        anchor,
                        target_node,
                        ignore_congestion=(r_mode == ROUTING_MODE_SHORTEST),
                        routing_mode=r_mode,
                    )
                    if anchor == next_node:
                        if plan.node_path == vehicle.route_nodes[1:]:
                            found_plan = True
                            continue
                        # Prevent oscillation between equivalent routes on congestion-only checks
                        if not hits_block:
                            if len(plan.node_path) >= 2 and plan.node_path[1] == prev_node:
                                continue
                            if curr_rem_cost > 0.0 and plan.weighted_cost > curr_rem_cost * 0.92:
                                continue
                        anchor_pos = self.planner.get_node_pos(next_node)
                        vehicle.waypoints = [anchor_pos] + plan.waypoints
                        vehicle.segment_ids = [vehicle.segment_ids[0]] + plan.segment_ids
                        vehicle.route_nodes = [prev_node] + plan.node_path
                    else:
                        # Currently on a blocked leg -> reverse safely to prev_node then follow plan
                        anchor_pos = self.planner.get_node_pos(anchor)
                        if math.hypot(vehicle.x - anchor_pos[0], vehicle.y - anchor_pos[1]) <= 1.0:
                            vehicle.waypoints = list(plan.waypoints)
                            vehicle.segment_ids = list(plan.segment_ids)
                            vehicle.route_nodes = list(plan.node_path)
                        else:
                            vehicle.waypoints = [anchor_pos] + plan.waypoints
                            vehicle.segment_ids = [None] + plan.segment_ids
                            vehicle.route_nodes = [next_node] + plan.node_path

                    vehicle.blocked_no_route = False
                    vehicle.estimated_distance = plan.raw_distance
                    vehicle.route_cost = plan.weighted_cost
                    vehicle.rerouted_timer = 3.0
                    rerouted += 1
                    found_plan = True
                    self.metrics.reroute_count += 1
                    self._log_event("reroute", f"Rerouted {vehicle.display_label} -> {target_node}")
                    break
                except nx.NetworkXNoPath:
                    continue

            if hits_block and not found_plan:
                if not vehicle.blocked_no_route:
                    self._log_event("warning", f"No alternative route for {vehicle.display_label} -> {target_node}")
                vehicle.blocked_no_route = True
                vehicle.is_waiting = True
                vehicle.speed_factor = 0.0
                vehicle.wait_reason = "NO_ROUTE"

        if rerouted > 0:
            self.last_event_message = f"Rerouted {rerouted} vehicle(s) via NetworkX"
        self._recompute_traffic_loads()
        return rerouted

    def _find_slot_containing_point(
        self, pt_aoi: Tuple[float, float]
    ) -> Optional[ParkingSlot]:
        """Return the ParkingSlot polygon (or rect) containing an AOI point via pointPolygonTest."""
        px, py = float(pt_aoi[0]), float(pt_aoi[1])
        pt_cv = (px, py)
        for slot in self.slots:
            if slot.polygon and len(slot.polygon) >= 3:
                poly = np.asarray(slot.polygon, dtype=np.float32).reshape(-1, 1, 2)
                if cv2.pointPolygonTest(poly, pt_cv, False) >= 0:
                    return slot
            else:
                rx, ry, rw, rh = slot.rect
                if rx <= px <= rx + rw and ry <= py <= ry + rh:
                    return slot
        return None

    def validate_state_consistency(self) -> Tuple[bool, List[str]]:
        """Verify strict 1:1 invariants across vehicles, markers, and slots."""
        issues: List[str] = []
        seen_slots: Dict[str, int] = {}
        for vid, v in self.vehicles.items():
            if v.state != "exiting" and v.parking_verification_state != "DEPARTING":
                if v.assigned_slot_id in seen_slots:
                    issues.append(
                        f"Slot {v.assigned_slot_id} claimed by both V{seen_slots[v.assigned_slot_id]:02d} and V{vid:02d}"
                    )
                seen_slots[v.assigned_slot_id] = vid
        for slot in self.slots:
            if slot.static_status == "occupied" and slot.vehicle_id is not None:
                issues.append(f"Static photo bay {slot.slot_id} overwritten by V{slot.vehicle_id:02d}")
            if slot.vehicle_id is not None and slot.vehicle_id not in self.vehicles:
                issues.append(f"Slot {slot.slot_id} references unknown vehicle {slot.vehicle_id}")
        return (len(issues) == 0), issues

    def confirm_cv_vehicle_exit(self, vehicle_id: int, reached_exit_region: bool = False) -> Tuple[bool, str]:
        """Release slot safely after confirmed CV departure without disturbing other slots."""
        vehicle = self.vehicles.get(vehicle_id)
        if vehicle is None:
            return False, f"Vehicle {vehicle_id:02d} not found."
        if vehicle.parking_verification_state == "DEPARTING" and not reached_exit_region:
            return False, f"{vehicle.display_label} departure already recorded."

        slot = self._slot_lookup.get(vehicle.assigned_slot_id)
        now_hms = datetime.now().strftime("%H:%M:%S")
        vehicle.exit_timestamp = now_hms
        vehicle.exit_elapsed_s = self.metrics.sim_elapsed_s
        vehicle.parking_verification_state = "DEPARTING"

        # Guarded release: NEVER release a slot belonging to another vehicle or static photo car
        if slot is not None and slot.vehicle_id == vehicle_id and slot.static_status != "occupied":
            slot.status = "available"
            slot.vehicle_id = None
            slot.occupancy_source = "empty"
            slot.occupancy_origin = "EMPTY"
            slot.cv_status = "available"
            slot.cv_observed_vehicle_id = None
            slot.cv_mismatch_alert = None

        duration_s = (
            max(0.0, vehicle.exit_elapsed_s - (vehicle.park_confirmed_elapsed_s or vehicle.entry_elapsed_s))
            if vehicle.exit_elapsed_s is not None
            else 0.0
        )

        if reached_exit_region:
            self.vehicles.pop(vehicle_id, None)
            if vehicle_id in self.registration_order:
                self.registration_order.remove(vehicle_id)
            self.exit_queue_manager.release_vehicle(vehicle_id, completed=True)
            self.marker_registry.unbind_vehicle(vehicle_id)
            self.parking_verifier.clear_vehicle(vehicle_id)
            self.trajectory_analyzer.clear_vehicle(vehicle_id)
            self.checkpoint_monitor.release_vehicle(vehicle_id)
            self._cv_prev_timestamps.pop(vehicle_id, None)
            vehicle.physical_exit_verified = True
            vehicle.exit_verification_status = STATE_PHYSICALLY_EXIT_VERIFIED
            self.metrics.record_vehicle_served(vehicle.exit_wait_s)
            self.completed_lifecycles.insert(
                0,
                {
                    "vehicle_id": vehicle_id,
                    "label": vehicle.display_label,
                    "slot_id": vehicle.assigned_slot_id,
                    "entry_ts": vehicle.entry_timestamp,
                    "park_ts": vehicle.park_confirmed_timestamp or "-",
                    "exit_ts": now_hms,
                    "duration_s": round(duration_s, 1),
                    "mode": "CV_VERIFIED",
                    "verification_status": STATE_PHYSICALLY_EXIT_VERIFIED,
                },
            )
            self.completed_lifecycles = self.completed_lifecycles[:12]
            self.last_event_message = f"CV EXIT: {vehicle.display_label} exited — {vehicle.assigned_slot_id} released"
            self._record_cv_event(
                "EXIT_VERIFIED",
                vehicle_id,
                vehicle.aruco_marker_id,
                vehicle.cv_confidence,
                vehicle.cv_aoi_center,
                self.last_event_message,
            )
            self._log_event("exit", self.last_event_message)
            self._recompute_traffic_loads()
            return True, self.last_event_message

        # Transition virtual twin to exiting state without blocking re-allocation of released slot
        r_mode = self._active_routing_mode()
        try:
            exit_plan = self.planner.plan_exit_route(
                vehicle.assigned_slot_id,
                ignore_congestion=(r_mode == ROUTING_MODE_SHORTEST),
                routing_mode=r_mode,
            )
            vehicle.waypoints = list(exit_plan.waypoints)
            vehicle.segment_ids = list(exit_plan.segment_ids)
            vehicle.route_nodes = list(exit_plan.node_path)
        except nx.NetworkXNoPath:
            vehicle.waypoints = []
        vehicle.state = "exiting"
        if not self.exit_queue_manager.is_enqueued(vehicle_id):
            _, entry = self.exit_queue_manager.register_exit(
                vehicle_id=vehicle_id,
                display_label=vehicle.display_label,
                slot_id=vehicle.assigned_slot_id,
                now_s=self.metrics.sim_elapsed_s,
            )
            self.exit_queue_manager.schedule(
                self.vehicles, self.planner, now_s=self.metrics.sim_elapsed_s
            )
            vehicle.exit_queue_state = entry.state
            vehicle.exit_queue_pos = entry.queue_position
            vehicle.exit_holding_in_bay = entry.holding_in_bay
        self.last_event_message = f"CV DEPARTURE: {vehicle.display_label} left {vehicle.assigned_slot_id}"
        self._log_event("exit", self.last_event_message)
        self._recompute_traffic_loads()
        return True, self.last_event_message

    def sync_cv_occupancy(self, observations: Dict[str, object]) -> None:
        unmatched: List[str] = []
        for slot_id, obs in observations.items():
            slot = self._slot_lookup.get(slot_id)
            if slot is None:
                unmatched.append(slot_id)
                if slot_id not in self._logged_unmatched_slots:
                    self._logged_unmatched_slots.add(slot_id)
                    self._log_event(
                        "warning",
                        f"CV ROI mismatch: unmatched observation for '{slot_id}' (facility expects {self.slots[0].slot_id if self.slots else 'none'}..)",
                    )
                continue
            status = getattr(obs, "status", "unknown")
            confirmed = getattr(obs, "confirmed", False)
            obs_mid = getattr(obs, "marker_id", None)
            obs_vid = getattr(obs, "vehicle_id", None)
            # Never erase static aerial photo occupancy with empty live camera observation
            if slot.static_status == "occupied":
                slot.occupancy_origin = "STATIC_PHOTO"
            slot.cv_status = status if confirmed else "unknown"
            slot.cv_observed_vehicle_id = obs_vid if (confirmed and status == "occupied") else (obs_mid if (confirmed and status == "occupied") else None)
        self.unmatched_cv_slot_ids = unmatched

    def sync_cv_vehicle_observations(
        self,
        tracks: Dict[int, object],
        has_valid_homography: bool = False,
        frame_seq: int = 0,
        infra_detections: Optional[Dict[int, object]] = None,
        spatial_mapper: Optional[object] = None,
    ) -> None:
        """
        Synchronize ArUco VehicleTracker state, Multi-Condition Parking Verification,
        Trajectory Analysis, Checkpoint Crossings (44/45), and Junction Intelligence (46-49).
          - Strictly separates infrastructure IDs (40-49) from vehicle tracks (0-39)
          - Requires identity + centre + mod-180 orientation + footprint containment +
            adjacent clear + pose reliability + sustained stationary duration + confirm frames
          - Leaves SIM vehicles, SIM_PARKED states, and STATIC_PHOTO bays isolated
        """
        if infra_detections is not None:
            self.junction_monitor.update_landmark_detections(infra_detections, spatial_mapper=spatial_mapper)

        active_cam_vehicles = [
            v
            for v in list(self.vehicles.values())
            if v.source == "CAM" and v.aruco_marker_id is not None and not is_infrastructure_marker_id(v.aruco_marker_id)
        ]
        if not active_cam_vehicles:
            return

        if not has_valid_homography:
            for v in active_cam_vehicles:
                tr = tracks.get(v.aruco_marker_id)  # type: ignore[arg-type]
                if tr is not None:
                    v.cv_track_state = str(getattr(tr, "track_state", "TRACKED"))
                    v.cv_cam_center = getattr(tr, "current_center", None)
                    v.cv_speed_px = float(getattr(tr, "speed_px_per_sec", 0.0))
                    v.cv_direction_deg = getattr(tr, "direction_deg", None)
                    v.cv_is_stationary = bool(getattr(tr, "is_stationary", False))
                    v.cv_confidence = float(getattr(tr, "detection_confidence", 0.0))
                    v.cv_pose_reliable = bool(getattr(tr, "pose_reliable", True))
                    v.cv_motion_mode = str(getattr(tr, "motion_mode", "STATIONARY"))
                    v.cv_stationary_duration_s = float(getattr(tr, "stationary_duration_s", 0.0))
                    v.last_cv_update_ts = float(getattr(tr, "last_seen_timestamp", 0.0))
                else:
                    v.cv_track_state = "LOST"
            return

        alerts: List[str] = []
        for s in self.slots:
            if s.static_status != "occupied":
                s.cv_mismatch_alert = None

        chk_inputs: List[Tuple[int, int, Tuple[float, float], List[Tuple[float, float]], float]] = []
        junc_inputs: List[Tuple[int, Tuple[float, float], float, float, bool]] = []

        for v in active_cam_vehicles:
            mid = v.aruco_marker_id
            assert mid is not None
            tr = tracks.get(mid)
            if tr is None:
                v.cv_track_state = "LOST"
                continue

            t_state = str(getattr(tr, "track_state", "TRACKED"))
            v.cv_track_state = t_state
            v.cv_cam_center = getattr(tr, "current_center", None)
            v.cv_speed_px = float(getattr(tr, "speed_px_per_sec", 0.0))
            v.cv_direction_deg = getattr(tr, "direction_deg", None)
            v.cv_is_stationary = bool(getattr(tr, "is_stationary", False))
            v.cv_confidence = float(getattr(tr, "detection_confidence", 0.0))
            v.cv_pose_reliable = bool(getattr(tr, "pose_reliable", True))
            v.cv_motion_mode = str(getattr(tr, "motion_mode", "STATIONARY"))
            obs_ts = float(getattr(tr, "last_seen_timestamp", 0.0))
            v.last_cv_update_ts = obs_ts

            if t_state == "LOST_TEMP":
                continue

            fac_pos = getattr(tr, "facility_pos", None)
            if fac_pos is None:
                continue
            fac_pt = (float(fac_pos[0]), float(fac_pos[1]))
            v.cv_aoi_center = fac_pt
            h_aoi = getattr(tr, "marker_heading_aoi_deg", None)
            if h_aoi is not None:
                v.cv_heading_deg = float(h_aoi)
            v.cv_trajectory_history = [
                (float(p[0]), float(p[1])) for p in list(getattr(tr, "facility_history", ()))
            ]

            obs_slot = self._find_slot_containing_point(fac_pt)
            v.observed_slot_id = obs_slot.slot_id if obs_slot is not None else None
            assigned_slot = self._slot_lookup[v.assigned_slot_id]
            region = str(getattr(tr, "region", "UNMAPPED"))

            chk_inputs.append(
                (v.vehicle_id, mid, fac_pt, v.cv_trajectory_history, v.cv_confidence)
            )
            junc_inputs.append(
                (
                    v.vehicle_id,
                    fac_pt,
                    v.cv_heading_deg if v.cv_heading_deg is not None else v.angle_deg,
                    v.cv_speed_px,
                    v.cv_is_stationary,
                )
            )

            # Trajectory & manoeuvre analysis against PathPlanner route (isolated per vehicle)
            route_pts = [(float(v.x), float(v.y))] + list(v.waypoints) if v.waypoints else []
            traj = self.trajectory_analyzer.analyze_vehicle(
                vehicle_id=v.vehicle_id,
                marker_id=mid,
                track=tr,
                assigned_slot_pos=assigned_slot.park_pos,
                planned_route_pts=route_pts,
                vehicle_state=v.state,
                parking_verification_state=v.parking_verification_state,
                timestamp=obs_ts,
                is_waiting_intentionally=bool(v.is_waiting),
                inside_assigned_slot=(obs_slot is not None and obs_slot.slot_id == assigned_slot.slot_id),
            )
            v.active_warnings = list(traj.active_warnings)
            v.cv_motion_mode = traj.motion_mode

            for tev in traj.events:
                self._record_cv_event(
                    tev.event_type,
                    v.vehicle_id,
                    mid,
                    tev.confidence,
                    tev.facility_pos,
                    tev.details,
                )
                if tev.event_type in ("WRONG_WAY", "ROUTE_DEVIATION", "POST_VERIFY_MOVEMENT"):
                    alerts.append(f"{v.display_label}: {tev.event_type} ({tev.details})")

            if traj.needs_replan and v.state in ("moving", "exiting"):
                tgt_n = self.planner.exit_node if v.state == "exiting" else v.assigned_slot_id
                try:
                    snap_n, _ = self.planner.snap_point_to_road(
                        fac_pt, target_node=tgt_n, prefer_reachable=True
                    )
                    if snap_n != tgt_n:
                        r_mode = self._active_routing_mode()
                        re_plan = self.planner.plan_route(
                            snap_n,
                            tgt_n,
                            ignore_congestion=(r_mode == ROUTING_MODE_SHORTEST),
                            routing_mode=r_mode,
                        )
                        v.waypoints = [self.planner.get_node_pos(snap_n)] + re_plan.waypoints
                        v.segment_ids = [None] + re_plan.segment_ids
                        v.route_nodes = [snap_n] + re_plan.node_path
                        v.rerouted_timer = 2.5
                        self.metrics.reroute_count += 1
                        self._log_event("reroute", f"Deviation replan: {v.display_label} via {snap_n}->{tgt_n}")
                except Exception:
                    pass

            # Already exiting/departing: finalize lifecycle once reaching EXIT region
            if v.parking_verification_state == "DEPARTING" or v.state == "exiting":
                if self.exit_queue_manager.is_inside_conflict_zone(fac_pt[0], fac_pt[1]):
                    v.exit_verification_status = STATE_EXIT_CONFLICT_ZONE_ENTERED
                elif v.exit_queue_pos > 0:
                    v.exit_verification_status = STATE_EXIT_QUEUED
                else:
                    v.exit_verification_status = STATE_EXIT_REQUESTED
                if region == "EXIT":
                    self.confirm_cv_vehicle_exit(v.vehicle_id, reached_exit_region=True)
                continue

            # Exit detection for already CV_PARKED_VERIFIED vehicles
            if v.parking_verification_state == "CV_PARKED_VERIFIED":
                ver_hold = self.parking_verifier.evaluate(
                    vehicle_id=v.vehicle_id,
                    marker_id=mid,
                    assigned_slot=assigned_slot,
                    all_slots=self.slots,
                    observed_slot=obs_slot,
                    facility_pos=fac_pt,
                    heading_deg=v.cv_heading_deg,
                    speed_px=v.cv_speed_px,
                    is_stationary=v.cv_is_stationary,
                    stationary_duration_s=getattr(tr, "stationary_duration_s", None),
                    detection_confidence=v.cv_confidence,
                    pose_reliable=v.cv_pose_reliable,
                    track_state=t_state,
                    timestamp=obs_ts,
                    require_stationary_duration=hasattr(tr, "stationary_duration_s"),
                    already_verified=True,
                    motion_mode=v.cv_motion_mode,
                )
                v.cv_footprint_containment = ver_hold.footprint_containment
                v.cv_center_error_px = ver_hold.center_error_px
                v.cv_angle_error_deg = ver_hold.angular_error_deg
                v.cv_adjacent_overlap = ver_hold.adjacent_overlap_ratio
                v.cv_stationary_duration_s = ver_hold.stationary_duration_s
                v.cv_footprint_polygon = ver_hold.footprint_polygon
                if obs_slot is not None and obs_slot.slot_id == assigned_slot.slot_id:
                    v.cv_exit_streak = 0
                else:
                    v.cv_exit_streak += 1
                    if v.cv_exit_streak >= config.CV_EXIT_CONFIRM_FRAMES or (
                        region == "EXIT" and v.cv_exit_streak >= 2
                    ):
                        self.confirm_cv_vehicle_exit(
                            v.vehicle_id,
                            reached_exit_region=(region == "EXIT"),
                        )
                continue

            # Preserve SIM_PARKED cleanly unless live CV has genuine mismatch or verification
            prev_ts = self._cv_prev_timestamps.get(v.vehicle_id)
            has_advancing_ts = (prev_ts is not None and obs_ts > prev_ts) or hasattr(tr, "stationary_duration_s")
            self._cv_prev_timestamps[v.vehicle_id] = obs_ts
            has_stat_attr = hasattr(tr, "stationary_duration_s")
            raw_stat_dur = float(getattr(tr, "stationary_duration_s")) if has_stat_attr else None

            ver: ParkingVerificationResult = self.parking_verifier.evaluate(
                vehicle_id=v.vehicle_id,
                marker_id=mid,
                assigned_slot=assigned_slot,
                all_slots=self.slots,
                observed_slot=obs_slot,
                facility_pos=fac_pt,
                heading_deg=v.cv_heading_deg,
                speed_px=v.cv_speed_px,
                is_stationary=v.cv_is_stationary,
                stationary_duration_s=raw_stat_dur,
                detection_confidence=v.cv_confidence,
                pose_reliable=v.cv_pose_reliable,
                track_state=t_state,
                timestamp=obs_ts,
                require_stationary_duration=has_advancing_ts,
                already_verified=False,
                motion_mode=v.cv_motion_mode,
            )
            v.cv_pos_valid = ver.pos_valid
            v.cv_angle_valid = ver.angle_valid
            v.cv_verify_streak = ver.consecutive_frames
            v.cv_footprint_containment = ver.footprint_containment
            v.cv_center_error_px = ver.center_error_px
            v.cv_angle_error_deg = ver.angular_error_deg
            v.cv_adjacent_overlap = ver.adjacent_overlap_ratio
            v.cv_stationary_duration_s = ver.stationary_duration_s
            v.cv_footprint_polygon = ver.footprint_polygon
            v.parking_manoeuvre_stage = ver.stage

            if ver.legacy_state == "PARKING_MISMATCH" and obs_slot is not None:
                alert = f"MISMATCH: {v.display_label} assigned {assigned_slot.slot_id}, detected in {obs_slot.slot_id}"
                alerts.append(alert)
                obs_slot.cv_mismatch_alert = alert
                if obs_slot.static_status != "occupied":
                    obs_slot.cv_status = "occupied"
                    obs_slot.cv_observed_vehicle_id = v.vehicle_id
                if v.parking_verification_state != "PARKING_MISMATCH":
                    v.parking_verification_state = "PARKING_MISMATCH"
                    self.last_event_message = alert
                    self._record_cv_event("INCORRECT_PARKING", v.vehicle_id, mid, v.cv_confidence, fac_pt, alert)
                    self._log_event("warning", alert)
                continue

            if ver.verified:
                v.parking_verification_state = "CV_PARKED_VERIFIED"
                v.parking_manoeuvre_stage = "CV_PARKED_VERIFIED"
                v.state = "parked"
                v.is_waiting = False
                v.wait_reason = None
                v.waypoints = []
                v.x, v.y = fac_pt
                v.render_x, v.render_y = fac_pt
                if v.cv_heading_deg is not None:
                    v.angle_deg = v.cv_heading_deg
                    v.display_angle_deg = v.cv_heading_deg
                v.lane_shift = 0.0
                v.parked_elapsed_s = 0.0
                v.cv_exit_streak = 0
                if v.park_confirmed_timestamp is None:
                    v.park_confirmed_timestamp = datetime.now().strftime("%H:%M:%S")
                    v.park_confirmed_elapsed_s = self.metrics.sim_elapsed_s
                    self.metrics.record_trip_completed(v.travel_time_s, v.waiting_time_s)
                assigned_slot.status = "occupied"
                assigned_slot.vehicle_id = v.vehicle_id
                assigned_slot.occupancy_source = "live_cam"
                assigned_slot.occupancy_origin = "LIVE_CAMERA"
                assigned_slot.cv_status = "occupied"
                assigned_slot.cv_observed_vehicle_id = v.vehicle_id
                self.last_event_message = f"CV VERIFIED: {v.display_label} parked in {assigned_slot.slot_id}"
                self._record_cv_event(
                    "PARKING_ALIGNED_VERIFIED",
                    v.vehicle_id,
                    mid,
                    v.cv_confidence,
                    fac_pt,
                    f"Containment={int(ver.footprint_containment*100)}% AngErr={ver.angular_error_deg:.1f}deg",
                )
                self._log_event("parked", f"CV VERIFIED: {v.display_label} parked in {assigned_slot.slot_id}")
            else:
                if v.parking_verification_state != "SIM_PARKED" or ver.legacy_state == "PARKING_REJECTED":
                    v.parking_verification_state = ver.legacy_state
                    if ver.legacy_state == "PARKING_REJECTED":
                        r_txt = ",".join(ver.failure_reasons)
                        alerts.append(f"REJECTED {v.display_label}: {r_txt}")

        # Checkpoint Gate (44/45) & Junction/Merge Monitoring (46-49) without bypassing ExitQueueManager
        if chk_inputs:
            ent_ov = self.marker_registry.get_spec(config.LANDMARK_ENTRANCE_ID).expected_facility_pos
            ext_ov = self.marker_registry.get_spec(config.LANDMARK_EXIT_ID).expected_facility_pos
            cevs = self.checkpoint_monitor.evaluate_tracks(
                chk_inputs,
                timestamp=self.metrics.sim_elapsed_s,
                entrance_pos_override=ent_ov,
                exit_pos_override=ext_ov,
            )
            for cev in cevs:
                vv = self.vehicles.get(cev.vehicle_id)
                if vv is not None:
                    vv.last_checkpoint = f"{cev.event_type} (ID {cev.checkpoint_id})"
                    if cev.event_type == "EXIT_CHECKPOINT":
                        vv.physical_exit_verified = True
                        vv.exit_verification_status = STATE_PHYSICALLY_EXIT_VERIFIED
                self._record_cv_event(
                    cev.event_type,
                    cev.vehicle_id,
                    cev.marker_id,
                    cev.confidence,
                    cev.curr_pos,
                    f"{cev.checkpoint_name} dot={cev.direction_dot:+.2f}",
                )
                self._log_event("info" if "REVERSE" not in cev.event_type else "warning", f"{cev.event_type}: V{cev.vehicle_id:02d}")

        if junc_inputs:
            _, j_loads = self.junction_monitor.update_traffic(
                junc_inputs,
                timestamp=self.metrics.sim_elapsed_s,
                reserved_exit_vehicle_id=self.exit_queue_manager.reserved_vehicle_id,
            )
            self._junction_segment_loads = j_loads
            alerts.extend(self.junction_monitor.merge_alerts)

        self.cv_mismatch_alerts = alerts

    def _update_auto_traffic(self, dt: float) -> None:
        if not self.auto_traffic_enabled:
            return
        self._spawn_timer -= dt
        interval = 1.25 if self.scenario == SCENARIO_PEAK else 2.8
        if self._spawn_timer <= 0:
            self._spawn_timer = interval
            if self.available_count > 0 and len(self.entrance_queue) < 4:
                self.spawn_synthetic_vehicle(auto_stay_duration_s=7.5 if self.scenario == SCENARIO_PEAK else 9.5)

        for vid in list(self.registration_order):
            v = self.vehicles.get(vid)
            if (
                v is not None
                and v.state == "parked"
                and v.auto_stay_duration_s is not None
                and v.parked_elapsed_s >= v.auto_stay_duration_s
            ):
                self.request_vehicle_exit(vid)
                break

    def update_vehicles(self, dt: float) -> None:
        """Advance signals, queues, collision avoidance, vehicle motion, and metrics."""
        if dt <= 0:
            return

        max_sub_dt = 0.025
        remaining_dt = float(dt)
        while remaining_dt > 1e-6:
            sub_dt = min(max_sub_dt, remaining_dt)
            remaining_dt -= sub_dt
            self._step_substep(sub_dt)

    def _step_substep(self, dt: float) -> None:
        """Advance one physics substep (<= 25ms) for tunnel-free signal & OBB collision checks."""
        self.metrics.sim_elapsed_s += dt
        self._update_auto_traffic(dt)

        # Drain entrance queue when gate clears
        if self.entrance_queue and self._is_entrance_clear() and self.available_count > 0:
            q_vid, q_src, q_stay, q_enq_t = self.entrance_queue.pop(0)
            q_wait = max(0.0, self.metrics.sim_elapsed_s - q_enq_t)
            self._dispatch_vehicle_now(
                q_vid, q_src, auto_stay_duration_s=q_stay, initial_wait_s=q_wait
            )

        # Periodic congestion check every ~1.5s for intelligent routing (never in shortest-distance mode)
        if self.allocation_mode == "intelligent" and self._active_routing_mode() != ROUTING_MODE_SHORTEST:
            self._reroute_check_timer += dt
            if self._reroute_check_timer >= 1.5:
                self._reroute_check_timer = 0.0
                self.reroute_affected_vehicles(force_congestion_check=True)

        if self._exit_gate_cooldown > 0:
            self._exit_gate_cooldown = max(0.0, self._exit_gate_cooldown - dt)

        # Update Exit Queue states, reservations & holding slots before advancing vehicles
        self.exit_queue_manager.schedule(self.vehicles, self.planner, now_s=self.metrics.sim_elapsed_s)
        self._sync_exit_queue_fields()

        # Continuously evaluate intersection traffic conflicts and adapt signals cleanly
        self.signal_manager.update_adaptive(
            dt=dt,
            vehicles=self.vehicles.values(),
            planner=self.planner,
            stop_line_outer_px=self.collision_manager.stop_line_outer_px,
            intersection_radius_px=self.collision_manager.intersection_radius_px,
            default_speed_px=self.vehicle_speed_px,
            exit_queue_manager=self.exit_queue_manager,
        )

        base_step = self.vehicle_speed_px * dt
        turn_rate_deg = (360.0 if self.planner._is_custom else 600.0) * dt
        completed_exits: List[int] = []

        for vehicle in list(self.vehicles.values()):
            if vehicle.rerouted_timer > 0:
                vehicle.rerouted_timer = max(0.0, vehicle.rerouted_timer - dt)
            if vehicle.deadlock_override_timer > 0:
                vehicle.deadlock_override_timer = max(0.0, vehicle.deadlock_override_timer - dt)

            if vehicle.state == "parked" or vehicle.exit_holding_in_bay:
                if vehicle.state == "parked":
                    vehicle.parked_elapsed_s += dt
                else:
                    vehicle.travel_time_s += dt
                    vehicle.waiting_time_s += dt
                    vehicle.exit_wait_s += dt
                    vehicle.is_waiting = True
                    vehicle.speed_factor = 0.0
                    vehicle.wait_reason = "EXIT_STAGED"
                diff = _shortest_angle_diff(vehicle.display_angle_deg, vehicle.angle_deg)
                vehicle.display_angle_deg += (
                    diff if abs(diff) <= turn_rate_deg else math.copysign(turn_rate_deg, diff)
                )
                vehicle.lane_shift = max(0.0, vehicle.lane_shift - 90.0 * dt)
                vehicle.render_x, vehicle.render_y = vehicle.x, vehicle.y
                continue

            if not vehicle.waypoints:
                if vehicle.state == "exiting":
                    completed_exits.append(vehicle.vehicle_id)
                continue

            vehicle.travel_time_s += dt

            # Flush zero-length waypoints
            tx, ty = vehicle.waypoints[0]
            dx, dy = tx - vehicle.x, ty - vehicle.y
            dist = math.hypot(dx, dy)
            while dist <= 1e-6 and vehicle.waypoints:
                vehicle.waypoints.pop(0)
                if vehicle.segment_ids:
                    vehicle.segment_ids.pop(0)
                if len(vehicle.route_nodes) > 1:
                    vehicle.route_nodes.pop(0)
                if not vehicle.waypoints:
                    break
                tx, ty = vehicle.waypoints[0]
                dx, dy = tx - vehicle.x, ty - vehicle.y
                dist = math.hypot(dx, dy)

            if vehicle.waypoints and dist > 1e-6:
                ux, uy = dx / dist, dy / dist
                vehicle.angle_deg = math.degrees(math.atan2(-dy, dx))

                decision = self.collision_manager.evaluate_vehicle_motion(
                    vehicle=vehicle,
                    all_vehicles=self.vehicles.values(),
                    signal_manager=self.signal_manager,
                    ux=ux,
                    uy=uy,
                    blocked_segments=self.planner.blocked_segments,
                    lookahead_px=max(3.5, base_step + 1.0),
                    exit_queue_manager=self.exit_queue_manager,
                )

                # Deadlock watchdog: detect non-intentional multi-second stalls and break ties/reroute
                if (
                    decision.speed_factor < 0.08
                    and decision.wait_reason not in ("SIGNAL", "EXIT_QUEUE", "EXIT_STAGED", "NO_ROUTE")
                ):
                    vehicle.stuck_wait_s += dt
                    if vehicle.stuck_wait_s >= 2.2:
                        vehicle.stuck_wait_s = 0.0
                        # Attempt NetworkX rerouting around local congestion/obstruction first
                        if vehicle.route_nodes and len(vehicle.route_nodes) >= 2:
                            target_n = "EXIT" if vehicle.state == "exiting" else vehicle.assigned_slot_id
                            anchor_n = vehicle.route_nodes[1]
                            if anchor_n != target_n:
                                try:
                                    wd_mode = self._active_routing_mode()
                                    re_p = self.planner.plan_route(
                                        anchor_n,
                                        target_n,
                                        ignore_congestion=(wd_mode == ROUTING_MODE_SHORTEST),
                                        routing_mode=wd_mode,
                                    )
                                    if re_p.node_path != vehicle.route_nodes[1:]:
                                        vehicle.waypoints = [self.planner.get_node_pos(anchor_n)] + re_p.waypoints
                                        vehicle.segment_ids = [vehicle.segment_ids[0] if vehicle.segment_ids else None] + re_p.segment_ids
                                        vehicle.route_nodes = [vehicle.route_nodes[0]] + re_p.node_path
                                        vehicle.rerouted_timer = 2.0
                                        self.metrics.reroute_count += 1
                                except nx.NetworkXNoPath:
                                    pass
                        vehicle.deadlock_override_timer = 1.6
                else:
                    vehicle.stuck_wait_s = 0.0

                # Exit-congestion gate throttling right before reaching EXIT
                if (
                    self.scenario == SCENARIO_EXIT_CONG
                    and vehicle.state == "exiting"
                    and len(vehicle.waypoints) == 1
                    and dist < 45.0
                    and self._exit_gate_cooldown > 0.0
                ):
                    decision.speed_factor = 0.0
                    decision.wait_reason = "EXIT_GATE"

                # Smooth steering slowdown around sharp turns + reverse straight out of nose-in stalls
                backing_out = (
                    vehicle.state == "exiting"
                    and bool(vehicle.route_nodes)
                    and vehicle.route_nodes[0] == vehicle.assigned_slot_id
                    and abs(_shortest_angle_diff(vehicle.display_angle_deg, vehicle.angle_deg)) > 115.0
                )
                turn_diff = 0.0 if backing_out else abs(_shortest_angle_diff(vehicle.display_angle_deg, vehicle.angle_deg))
                turn_mod = max(0.58, 1.0 - min(0.42, turn_diff / 135.0)) if self.planner._is_custom else 1.0
                vehicle.speed_factor = decision.speed_factor * turn_mod
                vehicle.wait_reason = decision.wait_reason
                vehicle.is_waiting = decision.speed_factor < 0.25
                if vehicle.is_waiting:
                    vehicle.waiting_time_s += dt
                    if vehicle.state == "exiting":
                        vehicle.exit_wait_s += dt

                remaining = base_step * vehicle.speed_factor
                while remaining > 0 and vehicle.waypoints:
                    tx, ty = vehicle.waypoints[0]
                    dx, dy = tx - vehicle.x, ty - vehicle.y
                    dist = math.hypot(dx, dy)
                    if dist <= 1e-6:
                        vehicle.waypoints.pop(0)
                        if vehicle.segment_ids:
                            vehicle.segment_ids.pop(0)
                        if len(vehicle.route_nodes) > 1:
                            vehicle.route_nodes.pop(0)
                        continue
                    vehicle.angle_deg = math.degrees(math.atan2(-dy, dx))
                    if dist <= remaining:
                        vehicle.x, vehicle.y = tx, ty
                        remaining -= dist
                        vehicle.waypoints.pop(0)
                        if vehicle.segment_ids:
                            vehicle.segment_ids.pop(0)
                        if len(vehicle.route_nodes) > 1:
                            vehicle.route_nodes.pop(0)
                    else:
                        vehicle.x += (dx / dist) * remaining
                        vehicle.y += (dy / dist) * remaining
                        remaining = 0

                # Keep right-hand lane shift on roads/aprons; smoothly center before & inside bay spurs
                in_bay_spur = (
                    len(vehicle.route_nodes) >= 2
                    and (
                        vehicle.route_nodes[1] in self._slot_lookup
                        or vehicle.route_nodes[0] in self._slot_lookup
                    )
                )
                approaching_spur = (
                    len(vehicle.route_nodes) >= 3
                    and vehicle.route_nodes[2] in self._slot_lookup
                    and vehicle.waypoints
                    and math.hypot(vehicle.waypoints[0][0] - vehicle.x, vehicle.waypoints[0][1] - vehicle.y)
                    < max(24.0, self.lane_offset_px * 2.2)
                )
                target_shift = 0.0 if (in_bay_spur or approaching_spur) else self.lane_offset_px
                shift_rate = 62.0 * dt if self.planner._is_custom else 95.0 * dt
                if abs(target_shift - vehicle.lane_shift) <= shift_rate:
                    vehicle.lane_shift = target_shift
                else:
                    vehicle.lane_shift += math.copysign(shift_rate, target_shift - vehicle.lane_shift)

                rad = math.radians(vehicle.display_angle_deg)
                vux, vuy = math.cos(rad), -math.sin(rad)
                vehicle.render_x = vehicle.x - vuy * vehicle.lane_shift
                vehicle.render_y = vehicle.y + vux * vehicle.lane_shift

            backing_out_post = (
                vehicle.state == "exiting"
                and bool(vehicle.route_nodes)
                and vehicle.route_nodes[0] == vehicle.assigned_slot_id
                and abs(_shortest_angle_diff(vehicle.display_angle_deg, vehicle.angle_deg)) > 115.0
            )
            if not backing_out_post:
                diff = _shortest_angle_diff(vehicle.display_angle_deg, vehicle.angle_deg)
                if abs(diff) <= turn_rate_deg:
                    vehicle.display_angle_deg = vehicle.angle_deg
                else:
                    vehicle.display_angle_deg += math.copysign(turn_rate_deg, diff)

            if not vehicle.waypoints:
                if vehicle.state == "moving":
                    vehicle.state = "parked"
                    vehicle.is_waiting = False
                    vehicle.wait_reason = None
                    slot = self._slot_lookup[vehicle.assigned_slot_id]
                    # Align cleanly along stall axis in nose-in direction (avoid 180-deg flip in stall)
                    alt_ang = (slot.orientation_deg + 180.0) % 360.0
                    d_pos = abs(_shortest_angle_diff(vehicle.display_angle_deg, slot.orientation_deg))
                    d_neg = abs(_shortest_angle_diff(vehicle.display_angle_deg, alt_ang))
                    vehicle.angle_deg = slot.orientation_deg if d_pos <= d_neg else alt_ang
                    vehicle.lane_shift = 0.0
                    vehicle.render_x, vehicle.render_y = vehicle.x, vehicle.y
                    vehicle.parked_elapsed_s = 0.0
                    slot.status = "occupied"
                    if vehicle.parking_verification_state != "CV_PARKED_VERIFIED":
                        vehicle.parking_verification_state = "SIM_PARKED"
                        slot.occupancy_origin = "SIMULATION"
                    if vehicle.park_confirmed_timestamp is None:
                        vehicle.park_confirmed_timestamp = datetime.now().strftime("%H:%M:%S")
                        vehicle.park_confirmed_elapsed_s = self.metrics.sim_elapsed_s
                    self.metrics.record_trip_completed(vehicle.travel_time_s, vehicle.waiting_time_s)
                    self.last_event_message = f"{vehicle.display_label} parked in {slot.slot_id}"
                    self._log_event("parked", f"{vehicle.display_label} parked in {slot.slot_id}")
                elif vehicle.state == "exiting":
                    completed_exits.append(vehicle.vehicle_id)

        for vid in completed_exits:
            vehicle = self.vehicles.pop(vid, None)
            if vid in self.registration_order:
                self.registration_order.remove(vid)
            self.exit_queue_manager.release_vehicle(vid, completed=True)
            self.marker_registry.unbind_vehicle(vid)
            self.parking_verifier.clear_vehicle(vid)
            self.trajectory_analyzer.clear_vehicle(vid)
            self.checkpoint_monitor.release_vehicle(vid)
            self._cv_prev_timestamps.pop(vid, None)
            if vehicle is not None:
                now_hms = datetime.now().strftime("%H:%M:%S")
                slot = self._slot_lookup[vehicle.assigned_slot_id]
                if slot.vehicle_id == vid and slot.static_status != "occupied":
                    slot.status = "available"
                    slot.vehicle_id = None
                    slot.occupancy_source = "empty"
                    slot.occupancy_origin = "EMPTY"
                    slot.cv_observed_vehicle_id = None
                    slot.cv_mismatch_alert = None
                self.metrics.record_vehicle_served(vehicle.exit_wait_s)
                dur = max(0.0, self.metrics.sim_elapsed_s - (vehicle.park_confirmed_elapsed_s or vehicle.entry_elapsed_s))
                v_status = (
                    STATE_PHYSICALLY_EXIT_VERIFIED
                    if vehicle.physical_exit_verified
                    else STATE_SIMULATED_EXIT_COMPLETED
                )
                vehicle.exit_verification_status = v_status
                self.completed_lifecycles.insert(
                    0,
                    {
                        "vehicle_id": vid,
                        "label": vehicle.display_label,
                        "slot_id": vehicle.assigned_slot_id,
                        "entry_ts": vehicle.entry_timestamp,
                        "park_ts": vehicle.park_confirmed_timestamp or "-",
                        "exit_ts": now_hms,
                        "duration_s": round(dur, 1),
                        "mode": "EXIT" if vehicle.parking_verification_state == "DEPARTING" else "SIM",
                        "verification_status": v_status,
                    },
                )
                self.completed_lifecycles = self.completed_lifecycles[:12]
                if self.scenario == SCENARIO_EXIT_CONG:
                    self._exit_gate_cooldown = 1.6
                self.last_event_message = f"{vehicle.display_label} exited — {slot.slot_id} released"
                self._log_event("exit", f"{vehicle.display_label} exited — {slot.slot_id} released")

        if completed_exits:
            # Immediately promote next eligible queued vehicle into freed conflict zone
            self.exit_queue_manager.schedule(self.vehicles, self.planner, now_s=self.metrics.sim_elapsed_s)

        # Keep junction & merge-zone monitoring alive continuously even in webcam-free simulation
        if self.vehicles:
            sim_j_inputs = [
                (
                    vv.vehicle_id,
                    (vv.render_x, vv.render_y),
                    vv.display_angle_deg,
                    0.0 if (vv.state == "parked" or vv.is_waiting) else self.vehicle_speed_px * vv.speed_factor,
                    vv.state == "parked" or vv.is_waiting,
                )
                for vv in self.vehicles.values()
                if vv.state != "parked"
            ]
            _, j_loads = self.junction_monitor.update_traffic(
                sim_j_inputs,
                timestamp=self.metrics.sim_elapsed_s,
                reserved_exit_vehicle_id=self.exit_queue_manager.reserved_vehicle_id,
            )
            self._junction_segment_loads = j_loads
        else:
            self._junction_segment_loads = {}

        self._recompute_traffic_loads()
        cong = int(self.get_congestion_summary()["overall_pct"])
        self.metrics.maybe_sample(
            occupancy_pct=self.occupancy_pct,
            congestion_pct=float(cong),
            total_queue_len=self.entrance_queue_len + self.exit_queue_len + self.waiting_count,
        )

    def reset(self) -> None:
        for slot in self.slots:
            if slot.static_status == "occupied":
                slot.status = "occupied"
                slot.occupancy_source = "static_photo"
                slot.occupancy_origin = "STATIC_PHOTO"
            elif slot.static_status == "unknown":
                slot.status = "unknown"
                slot.occupancy_source = "empty"
                slot.occupancy_origin = "EMPTY"
            else:
                slot.status = "available"
                slot.occupancy_source = "empty"
                slot.occupancy_origin = "EMPTY"
            slot.vehicle_id = None
            slot.cv_status = slot.static_status
            slot.cv_observed_vehicle_id = None
            slot.cv_mismatch_alert = None
        self.parking_verifier.reset()
        self.trajectory_analyzer.reset()
        self.checkpoint_monitor.reset()
        self.junction_monitor.reset()
        self.cv_events.clear()
        self._cv_prev_timestamps.clear()
        self._junction_segment_loads.clear()
        self.vehicles.clear()
        self.registration_order.clear()
        self.entrance_queue.clear()
        self.exit_queue_manager.reset()
        self.marker_registry.clear()
        self.unmatched_cv_slot_ids.clear()
        self._logged_unmatched_slots.clear()
        self.cv_mismatch_alerts.clear()
        self.completed_lifecycles.clear()
        self.planner.clear_blocked_segments()
        self.signal_manager.reset()
        self.metrics = SimulationMetrics()
        self.scenario = SCENARIO_NORMAL
        self.auto_traffic_enabled = False
        self._next_sim_seq = 1
        self._spawn_timer = 0.0
        self._exit_gate_cooldown = 0.0
        self.last_allocation = None
        self._recompute_traffic_loads()
        self.last_event_message = f"Facility reset — {self.available_count}/{self.total_slots} bays available"
        self._log_event("reset", f"Facility reset — {self.available_count}/{self.total_slots} slots ready")

    @property
    def total_slots(self) -> int:
        return len(self.slots)

    @property
    def occupied_count(self) -> int:
        return sum(1 for s in self.slots if s.status == "occupied")

    @property
    def unknown_count(self) -> int:
        return sum(1 for s in self.slots if s.status == "unknown")

    @property
    def reserved_count(self) -> int:
        return sum(1 for s in self.slots if s.status == "reserved")

    @property
    def available_count(self) -> int:
        return sum(1 for s in self.slots if s.status == "available")

    @property
    def occupancy_pct(self) -> float:
        return (self.occupied_count / self.total_slots) * 100.0 if self.total_slots else 0.0

    @property
    def registered_count(self) -> int:
        return len(self.vehicles) + len(self.entrance_queue)

    @property
    def moving_count(self) -> int:
        return sum(1 for v in self.vehicles.values() if v.state in ("moving", "exiting") and not v.is_waiting)

    @property
    def waiting_count(self) -> int:
        return sum(1 for v in self.vehicles.values() if v.state != "parked" and v.is_waiting)

    @property
    def parked_count(self) -> int:
        return sum(1 for v in self.vehicles.values() if v.state == "parked")

    @property
    def entrance_queue_len(self) -> int:
        return len(self.entrance_queue)

    @property
    def exit_queue_len(self) -> int:
        return self.exit_queue_manager.active_count

    @property
    def reroute_count(self) -> int:
        return self.metrics.reroute_count

    def get_ordered_vehicles(self) -> List[Vehicle]:
        return [self.vehicles[vid] for vid in self.registration_order if vid in self.vehicles]

    def get_congestion_summary(self) -> Dict[str, object]:
        return self.planner.get_congestion_summary()
