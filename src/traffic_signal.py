"""
Adaptive Traffic Signal & Centralized Intersection Conflict-Management Module.

Controls 2-axis (North-South vs East-West) traffic signals at key facility
intersections cleanly:
  - Fixed-phase standalone mode (adaptive=False, backward-compatible cycling)
  - Adaptive conflict-driven mode (adaptive=True): signals stay non-blocking
    (both axes GREEN / INACTIVE) whenever traffic flows without conflict
    (single vehicle, non-conflicting lanes, open junctions), and dynamically
    activate only when real intersecting approaches, narrow-passage merges,
    blocked-junction queues, or high local congestion require coordination.
"""

from dataclasses import dataclass
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

SIGNAL_GREEN = "GREEN"
SIGNAL_YELLOW = "YELLOW"
SIGNAL_RED = "RED"
SIGNAL_INACTIVE = "INACTIVE"

# Controlled facility intersections with coordinates (Classic Mode 1 defaults)
CONTROLLED_INTERSECTIONS: Dict[str, Tuple[float, float]] = {
    "W_S": (86.0, 566.0),
    "W_M": (86.0, 366.0),
    "E_S": (766.0, 566.0),
    "E_M": (766.0, 366.0),
}


@dataclass
class IntersectionConflictAssessment:
    """Real-time geometric, topological & ETA conflict report for one intersection."""

    node_id: str
    has_conflict: bool
    reason: str
    approaching_ns: int = 0
    approaching_ew: int = 0
    conflicting_pairs: int = 0
    recommended_axis: str = "NS"
    local_congestion: float = 0.0


@dataclass
class IntersectionSignal:
    """Two-phase (NS vs EW) adaptive/timed traffic signal controller for one intersection."""

    node_id: str
    pos: Tuple[float, float]
    green_sec: float = config.SIGNAL_GREEN_SEC
    yellow_sec: float = config.SIGNAL_YELLOW_SEC
    all_red_sec: float = config.SIGNAL_ALL_RED_SEC
    phase_idx: int = 0  # 0:NS_G, 1:NS_Y, 2:ALL_R1, 3:EW_G, 4:EW_Y, 5:ALL_R2
    timer: float = 0.0
    adaptive_enabled: bool = False
    is_active: bool = True
    conflict_reason: str = ""
    approaching_ns: int = 0
    approaching_ew: int = 0
    conflicting_pairs: int = 0
    priority_axis: Optional[str] = None
    local_congestion: float = 0.0

    def _durations(self) -> Tuple[float, ...]:
        return (
            self.green_sec,
            self.yellow_sec,
            self.all_red_sec,
            self.green_sec,
            self.yellow_sec,
            self.all_red_sec,
        )

    def update(self, dt: float) -> None:
        if dt <= 0:
            return
        if self.adaptive_enabled and not self.is_active:
            self.timer = 0.0
            return
        self.timer += dt
        durs = self._durations()
        while self.timer >= durs[self.phase_idx]:
            self.timer -= durs[self.phase_idx]
            self.phase_idx = (self.phase_idx + 1) % 6

    def force_phase_shift(self) -> None:
        """Manually step phase safely (activates temporarily if needed for operator inspection)."""
        if self.adaptive_enabled and not self.is_active:
            self.is_active = True
            self.conflict_reason = "MANUAL_OVERRIDE"
        self.update(self.green_sec + 0.1)

    @property
    def ns_state(self) -> str:
        if self.adaptive_enabled and not self.is_active:
            return SIGNAL_GREEN
        if self.phase_idx == 0:
            return SIGNAL_GREEN
        if self.phase_idx == 1:
            return SIGNAL_YELLOW
        return SIGNAL_RED

    @property
    def ew_state(self) -> str:
        if self.adaptive_enabled and not self.is_active:
            return SIGNAL_GREEN
        if self.phase_idx == 3:
            return SIGNAL_GREEN
        if self.phase_idx == 4:
            return SIGNAL_YELLOW
        return SIGNAL_RED

    def get_axis_state(self, axis: str) -> str:
        """Return SIGNAL_GREEN / SIGNAL_YELLOW / SIGNAL_RED for 'NS' or 'EW'."""
        return self.ns_state if axis == "NS" else self.ew_state


class TrafficSignalManager:
    """Centralized adaptive & timed controller for facility traffic intersections."""

    def __init__(
        self,
        green_sec: float = config.SIGNAL_GREEN_SEC,
        yellow_sec: float = config.SIGNAL_YELLOW_SEC,
        all_red_sec: float = config.SIGNAL_ALL_RED_SEC,
        intersections: Optional[Dict[str, Tuple[float, float]]] = None,
        initial_phases: Optional[Dict[str, int]] = None,
        adaptive: bool = False,
    ) -> None:
        self.green_sec = float(green_sec)
        self.yellow_sec = float(yellow_sec)
        self.all_red_sec = float(all_red_sec)
        self.adaptive = bool(adaptive)
        self.intersections: Dict[str, Tuple[float, float]] = (
            dict(intersections) if intersections is not None else dict(CONTROLLED_INTERSECTIONS)
        )
        self.initial_phases: Dict[str, int] = (
            dict(initial_phases)
            if initial_phases is not None
            else {"W_S": 0, "W_M": 3, "W_N": 3, "E_S": 3, "E_M": 0, "E_N": 0}
        )
        self.signals: Dict[str, IntersectionSignal] = {}
        self.assessments: Dict[str, IntersectionConflictAssessment] = {}
        self.reset()

    def reset(self) -> None:
        # Adaptive mode starts all junctions INACTIVE (non-blocking GREEN) until a conflict arises
        self.signals = {
            nid: IntersectionSignal(
                node_id=nid,
                pos=pos,
                green_sec=self.green_sec,
                yellow_sec=self.yellow_sec,
                all_red_sec=self.all_red_sec,
                phase_idx=self.initial_phases.get(nid, (idx % 2) * 3),
                timer=0.0,
                adaptive_enabled=self.adaptive,
                is_active=not self.adaptive,
                conflict_reason="CLEAR" if self.adaptive else "TIMED",
            )
            for idx, (nid, pos) in enumerate(self.intersections.items())
        }
        self.assessments = {}

    @property
    def active_signal_count(self) -> int:
        return sum(1 for sig in self.signals.values() if sig.is_active)

    def update(self, dt: float) -> None:
        for sig in self.signals.values():
            sig.update(dt)

    def assess_intersection_conflict(
        self,
        sig: IntersectionSignal,
        vehicles: Iterable[object],
        planner: Optional[object] = None,
        stop_line_outer_px: float = 75.0,
        intersection_radius_px: float = 42.0,
        default_speed_px: float = config.VEHICLE_SPEED_PX_PER_SEC,
    ) -> IntersectionConflictAssessment:
        """
        Evaluate real traffic conflict risk at `sig`:
          - Crossing NS vs EW approaches converging within lookahead horizon
          - Multiple vehicles merging onto the same narrow outgoing segment/edge
          - Occupied intersection box with cross-traffic approach
          - Congested junction with multi-vehicle queueing
        Single flowing vehicles or non-conflicting same-corridor vehicles do NOT trigger red lights.
        """
        ix, iy = sig.pos
        horizon_px = max(float(stop_line_outer_px) * 2.5, 210.0)
        ns_entries: List[Tuple[int, float, float, float, Optional[str], Optional[str], Tuple[float, float]]] = []
        ew_entries: List[Tuple[int, float, float, float, Optional[str], Optional[str], Tuple[float, float]]] = []
        inside_vecs: List[Tuple[int, float, Tuple[float, float]]] = []
        local_cong = 0.0

        # Estimate local congestion around segments incident to sig.node_id
        if planner is not None:
            graph = getattr(planner, "graph", None)
            seg_cong: Dict[str, float] = getattr(planner, "segment_congestion", {})
            if graph is not None and graph.has_node(sig.node_id):
                incident_segs = set()
                for u, v, d in graph.edges(sig.node_id, data=True):
                    if d.get("segment_id"):
                        incident_segs.add(str(d["segment_id"]))
                if hasattr(graph, "in_edges"):
                    for u, v, d in graph.in_edges(sig.node_id, data=True):
                        if d.get("segment_id"):
                            incident_segs.add(str(d["segment_id"]))
                if incident_segs:
                    local_cong = max(float(seg_cong.get(s, 0.0)) for s in incident_segs)

        for veh in vehicles:
            if getattr(veh, "state", "parked") == "parked" or getattr(veh, "exit_holding_in_bay", False):
                continue
            rnodes: List[str] = list(getattr(veh, "route_nodes", []))
            waypoints: List[Tuple[float, float]] = list(getattr(veh, "waypoints", []))
            if not waypoints and len(rnodes) < 2:
                continue

            vid = int(getattr(veh, "vehicle_id"))
            vx = float(getattr(veh, "x"))
            vy = float(getattr(veh, "y"))
            d_inter = math.hypot(ix - vx, iy - vy)
            v_ang = math.radians(float(getattr(veh, "angle_deg", 0.0)))
            vux, vuy = math.cos(v_ang), -math.sin(v_ang)

            if d_inter <= intersection_radius_px:
                inside_vecs.append((vid, v_ang, (vux, vuy)))

            # Check if sig.node_id lies ahead in this vehicle's immediate route horizon
            if sig.node_id not in rnodes[1:4]:
                continue
            if d_inter > horizon_px:
                continue

            # Confirm vehicle is heading toward intersection rather than already past it
            idx_n = rnodes.index(sig.node_id)
            to_x, to_y = ix - vx, iy - vy
            if d_inter > intersection_radius_px and idx_n == 1:
                if (to_x * vux + to_y * vuy) < -0.15 * d_inter:
                    continue

            # Determine movement axis into sig.node_id
            if idx_n >= 1 and planner is not None:
                try:
                    prev_p = getattr(planner, "get_node_pos")(rnodes[idx_n - 1])
                    adx, ady = ix - prev_p[0], iy - prev_p[1]
                except Exception:
                    adx, ady = to_x, to_y
            else:
                adx, ady = to_x, to_y
            axis = "NS" if abs(ady) >= abs(adx) else "EW"

            spd = max(25.0, float(default_speed_px) * max(0.35, float(getattr(veh, "speed_factor", 1.0))))
            eta = d_inter / spd
            exit_prio = 2.6 if getattr(veh, "state", "") == "exiting" else 0.0
            wait_s = float(getattr(veh, "waiting_time_s", 0.0))
            q_pos = int(getattr(veh, "exit_queue_pos", 0))
            q_boost = 1.6 if q_pos == 1 else (0.6 if q_pos == 2 else 0.0)
            score = 1.0 + exit_prio + q_boost + min(3.5, wait_s * 0.45) + (1.6 / max(0.25, eta)) + local_cong * 0.5
            next_node = rnodes[idx_n + 1] if idx_n + 1 < len(rnodes) else None
            prev_node = rnodes[idx_n - 1] if idx_n >= 1 else None

            info = (vid, score, eta, d_inter, prev_node, next_node, (vux, vuy))
            if axis == "NS":
                ns_entries.append(info)
            else:
                ew_entries.append(info)

        has_conflict = False
        reason = "CLEAR"
        conf_pairs = 0

        # 1. Cross-axis conflict: vehicles approaching from both NS and EW
        if ns_entries and ew_entries:
            min_ns_eta = min(e[2] for e in ns_entries)
            min_ew_eta = min(e[2] for e in ew_entries)
            if max(min_ns_eta, min_ew_eta) <= 2.9:
                has_conflict = True
                reason = "CROSS_AXIS_CONFLICT"
                conf_pairs = len(ns_entries) * len(ew_entries)

        # 2. Occupied intersection box while another cross-vector vehicle is approaching
        if not has_conflict and inside_vecs:
            all_app = ns_entries + ew_entries
            for a_vid, _, _, _, _, _, (aux, auy) in all_app:
                for i_vid, _, (iux, iuy) in inside_vecs:
                    if a_vid == i_vid:
                        continue
                    if abs(aux * iux + auy * iuy) < 0.72:
                        has_conflict = True
                        reason = "OCCUPIED_CONFLICT"
                        conf_pairs = max(conf_pairs, 1)
                        break

        # 3. Same-target narrow merge from distinct incoming branches with overlapping ETA
        all_list = ns_entries + ew_entries
        if not has_conflict and len(all_list) >= 2:
            for i in range(len(all_list)):
                for j in range(i + 1, len(all_list)):
                    vi, _, eta_i, _, prev_i, nxt_i, vec_i = all_list[i]
                    vj, _, eta_j, _, prev_j, nxt_j, vec_j = all_list[j]
                    if vi == vj or prev_i is None or prev_j is None or prev_i == prev_j:
                        continue
                    dot_v = vec_i[0] * vec_j[0] + vec_i[1] * vec_j[1]
                    if nxt_i is not None and nxt_i == nxt_j and dot_v < 0.85 and abs(eta_i - eta_j) <= 1.35:
                        has_conflict = True
                        reason = "NARROW_MERGE_CONFLICT"
                        conf_pairs += 1

        # 4. Saturated intersection congestion (>= 2 distinct vehicles converging on cross/merged load)
        if not has_conflict and len(all_list) >= 2 and local_cong >= 0.75:
            distinct_prevs = {e[4] for e in all_list if e[4] is not None}
            if len(distinct_prevs) >= 2 or len(all_list) >= 3:
                has_conflict = True
                reason = "CONGESTED_JUNCTION"
                conf_pairs = max(conf_pairs, len(all_list) - 1)

        ns_score = sum(e[1] for e in ns_entries)
        ew_score = sum(e[1] for e in ew_entries)
        rec_axis = "NS" if ns_score >= ew_score else "EW"

        return IntersectionConflictAssessment(
            node_id=sig.node_id,
            has_conflict=has_conflict,
            reason=reason,
            approaching_ns=len(ns_entries),
            approaching_ew=len(ew_entries),
            conflicting_pairs=conf_pairs,
            recommended_axis=rec_axis,
            local_congestion=round(local_cong, 3),
        )

    def update_adaptive(
        self,
        dt: float,
        vehicles: Iterable[object],
        planner: Optional[object] = None,
        stop_line_outer_px: float = 75.0,
        intersection_radius_px: float = 42.0,
        default_speed_px: float = config.VEHICLE_SPEED_PX_PER_SEC,
        exit_queue_manager: Optional[object] = None,
    ) -> None:
        """
        Continuously assess intersection conflicts and activate signals ONLY when
        real conflicts require phase separation; release signals cleanly when safe.
        """
        if dt <= 0:
            return
        if not self.adaptive:
            self.update(dt)
            return

        veh_list = list(vehicles)
        for nid, sig in self.signals.items():
            assess = self.assess_intersection_conflict(
                sig=sig,
                vehicles=veh_list,
                planner=planner,
                stop_line_outer_px=stop_line_outer_px,
                intersection_radius_px=intersection_radius_px,
                default_speed_px=default_speed_px,
            )
            self.assessments[nid] = assess
            sig.conflict_reason = assess.reason
            sig.approaching_ns = assess.approaching_ns
            sig.approaching_ew = assess.approaching_ew
            sig.conflicting_pairs = assess.conflicting_pairs
            sig.priority_axis = assess.recommended_axis
            sig.local_congestion = assess.local_congestion

            if not assess.has_conflict:
                sig.is_active = False
                sig.timer = 0.0
                continue

            # Genuine conflict exists -> activate signal if currently idle
            if not sig.is_active:
                sig.is_active = True
                sig.phase_idx = 0 if assess.recommended_axis == "NS" else 3
                sig.timer = 0.0
                continue

            # If active green axis has ZERO demand while opposing axis has waiting vehicles,
            # fast-forward cleanly past green into Yellow->All-Red handover
            if sig.phase_idx == 0 and assess.approaching_ns == 0 and assess.approaching_ew > 0:
                sig.phase_idx = 1
                sig.timer = 0.0
            elif sig.phase_idx == 3 and assess.approaching_ew == 0 and assess.approaching_ns > 0:
                sig.phase_idx = 4
                sig.timer = 0.0
            else:
                sig.update(dt)

    def get_signal(self, node_id: str) -> Optional[IntersectionSignal]:
        return self.signals.get(node_id)

    def get_all_signals(self) -> List[IntersectionSignal]:
        return list(self.signals.values())
