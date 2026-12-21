"""
Dedicated Exit Queue Management, Exclusive Conflict-Zone Reservation & Geometry Module.

Coordinates multiple simultaneous vehicle departures without bottlenecks, overlaps,
or symmetric deadlocks by treating the narrow merge/exit zone (E_S -> EXIT) as a
mutually exclusive resource with spaced geometric approach holding positions,
staggered stall pull-outs, starvation-safe scheduling, and leak-free cleanup.
"""

from collections import deque
from dataclasses import dataclass
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cv2
import networkx as nx
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

# Explicit exit lifecycle states
EXIT_REQUESTED = "EXIT_REQUESTED"
EXIT_QUEUED = "EXIT_QUEUED"
EXIT_APPROACHING = "EXIT_APPROACHING"
EXIT_READY = "EXIT_READY"
EXITING = "EXITING"
EXIT_COMPLETED = "EXIT_COMPLETED"


@dataclass
class ExitQueueSlot:
    """Single non-overlapping geometry-derived holding point before the exit conflict zone."""

    index: int                           # 1-based rank (#1 closest to exit conflict zone)
    anchor_pos: Tuple[float, float]      # Road centerline coordinate
    hold_pos: Tuple[float, float]        # Right-hand lane coordinate matching road heading
    heading_deg: float                   # Direction toward exit conflict zone
    node_id: Optional[str]               # Nearest graph node on approach edge
    segment_id: Optional[str]            # Road segment hosting this holding position
    approach_dir: Tuple[float, float]    # Unit vector toward merge node


@dataclass
class ExitQueueEntry:
    """Tracks one departing vehicle inside the exit queue and its reservation status."""

    vehicle_id: int
    display_label: str
    slot_id: str
    queue_position: int
    state: str = EXIT_REQUESTED
    holding_slot: Optional[ExitQueueSlot] = None
    holding_in_bay: bool = True
    has_left_bay: bool = False
    has_zone_reservation: bool = False
    requested_at_s: float = 0.0
    state_entered_s: float = 0.0
    route_replan_count: int = 0
    blocked_wait_s: float = 0.0
    arrival_seq: int = 0
    estimated_exit_distance: float = float("inf")
    estimated_exit_time_s: float = float("inf")
    estimated_exit_cost: float = float("inf")
    route_reachable: bool = True
    conflict_vehicles_on_route: int = 0
    _last_cost_eval_s: float = -999.0
    _last_eval_key: Tuple = ()


def _point_inside_any_slot(
    pt: Tuple[float, float],
    slots: Sequence[object],
    margin_px: float,
) -> bool:
    """Verify a candidate holding position never lies inside or clips any parking stall."""
    px, py = float(pt[0]), float(pt[1])
    for sp in slots:
        poly_raw = getattr(sp, "polygon", None)
        if poly_raw and len(poly_raw) >= 3:
            pts = np.asarray(poly_raw, dtype=np.float32)
            # Slightly expand around centroid for safety margin against bay lines
            c = np.mean(pts, axis=0)
            vecs = pts - c
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms = np.where(norms < 1e-3, 1.0, norms)
            expanded = pts + (vecs / norms) * margin_px
            if cv2.pointPolygonTest(expanded.reshape(-1, 1, 2), (px, py), False) >= 0:
                return True
        else:
            rx, ry, rw, rh = getattr(sp, "rect")
            if (
                rx - margin_px <= px <= rx + rw + margin_px
                and ry - margin_px <= py <= ry + rh + margin_px
            ):
                return True
    return False


class ExitQueueManager:
    """
    Central coordinator for exit queues, approach holding geometry, exclusive
    exit-zone reservation, fair promotion, cancellation, and deadlock recovery.
    """

    def __init__(
        self,
        planner: object,
        slots: Sequence[object],
        vehicle_length_px: float,
        vehicle_width_px: float,
        safe_follow_px: float,
        lane_offset_px: float,
        scheduling_policy: str = "cost",
    ) -> None:
        self.vehicle_length_px = float(vehicle_length_px)
        self.vehicle_width_px = float(vehicle_width_px)
        self.safe_follow_px = float(safe_follow_px)
        self.lane_offset_px = float(lane_offset_px)
        self.scheduling_policy = scheduling_policy if scheduling_policy in ("cost", "fifo") else "cost"
        self._cost_tie_epsilon: float = 18.0
        self._starvation_age_threshold_s: float = 16.0
        self._next_arrival_seq: int = 1
        self._last_blocked_sig: frozenset = frozenset()
        self._last_queue_sig: Tuple[int, ...] = ()

        self.exit_node: str = str(getattr(planner, "exit_node", "EXIT"))
        self.merge_node: str = self.exit_node
        self.exit_pos: Tuple[float, float] = getattr(planner, "get_node_pos")(self.exit_node)
        self.merge_pos: Tuple[float, float] = self.exit_pos

        graph: nx.Graph = getattr(planner, "graph")
        pred_iter = graph.predecessors(self.exit_node) if hasattr(graph, "predecessors") else graph.neighbors(self.exit_node)
        preds = [
            u
            for u in pred_iter
            if u != self.exit_node and str(graph.nodes[u].get("node_type", "")) != "parking_space"
        ]
        if preds:
            self.merge_node = preds[0]
            self.merge_pos = getattr(planner, "get_node_pos")(self.merge_node)

        # Exclusive Exit Conflict Zone spans the merge junction through EXIT
        self.conflict_radius_px: float = max(self.vehicle_length_px * 1.45, 76.0)
        self.slot_spacing_px: float = max(self.safe_follow_px + 12.0, self.vehicle_length_px * 1.62)

        self.queue_slots: List[ExitQueueSlot] = self._compute_queue_geometry(
            graph=graph,
            slots=slots,
            planner=planner,
        )
        self.entries: Dict[int, ExitQueueEntry] = {}
        self.queue_order: List[int] = []
        self.reserved_vehicle_id: Optional[int] = None
        self.completed_count: int = 0

    def _compute_queue_geometry(
        self,
        graph: nx.Graph,
        slots: Sequence[object],
        planner: object,
    ) -> List[ExitQueueSlot]:
        """
        Walk backwards from the exit merge node along traversable road segments to
        construct non-overlapping holding positions clear of all parking bays.
        """
        candidates: List[ExitQueueSlot] = []
        margin = max(8.0, self.vehicle_width_px * 0.40)

        def _is_clear(pos: Tuple[float, float]) -> bool:
            if math.hypot(pos[0] - self.merge_pos[0], pos[1] - self.merge_pos[1]) < self.conflict_radius_px + 12.0:
                return False
            if _point_inside_any_slot(pos, slots, margin_px=margin):
                return False
            for c in candidates:
                if math.hypot(pos[0] - c.anchor_pos[0], pos[1] - c.anchor_pos[1]) < self.slot_spacing_px * 0.88:
                    return False
            return True

        # BFS backward from merge_node along road edges (not bay spurs), alternating
        # primary collector branches so horizontal & vertical approaches stay balanced.
        visited_edges: Set[Tuple[str, str]] = set()
        bfs: deque = deque([(self.merge_node, 0.0)])
        seen_nodes: Set[str] = {self.merge_node, self.exit_node}

        while bfs and len(candidates) < 8:
            curr, dist_from_merge = bfs.popleft()
            curr_pos = planner.get_node_pos(curr)

            incoming: List[Tuple[str, float, Optional[str]]] = []
            prev_iter = graph.predecessors(curr) if hasattr(graph, "predecessors") else graph.neighbors(curr)
            for prev_n in prev_iter:
                if prev_n in seen_nodes or prev_n == curr:
                    continue
                if str(graph.nodes[prev_n].get("node_type", "")) == "parking_space":
                    continue
                edge_data = graph[prev_n][curr]
                seg_id = edge_data.get("segment_id")
                if seg_id is None:
                    continue
                elen = float(edge_data.get("distance", 0.0))
                if elen > 1.0:
                    incoming.append((prev_n, elen, str(seg_id)))

            # Prefer edges with larger distance / open corridor first
            incoming.sort(key=lambda item: -item[1])
            for prev_n, elen, seg_id in incoming:
                ekey = (prev_n, curr)
                if ekey in visited_edges:
                    continue
                visited_edges.add(ekey)
                prev_pos = planner.get_node_pos(prev_n)
                dx = curr_pos[0] - prev_pos[0]
                dy = curr_pos[1] - prev_pos[1]
                norm = math.hypot(dx, dy)
                if norm < 1e-3:
                    continue
                ux, uy = dx / norm, dy / norm
                hdg = math.degrees(math.atan2(-uy, ux))

                # Sample candidate points backward from curr -> prev_n outside conflict radius
                step_d = 18.0
                s = max(0.0, self.conflict_radius_px + 18.0 - dist_from_merge)
                while s <= norm - 8.0 and len(candidates) < 8:
                    # Distance along edge from prev_n toward curr
                    t_back = norm - s
                    ax = prev_pos[0] + ux * t_back
                    ay = prev_pos[1] + uy * t_back
                    # Apply right-hand driving lane shift so queue vehicle aligns cleanly in lane
                    hx = ax - uy * self.lane_offset_px
                    hy = ay + ux * self.lane_offset_px
                    if _is_clear((ax, ay)) and _is_clear((hx, hy)):
                        candidates.append(
                            ExitQueueSlot(
                                index=len(candidates) + 1,
                                anchor_pos=(round(ax, 1), round(ay, 1)),
                                hold_pos=(round(hx, 1), round(hy, 1)),
                                heading_deg=hdg,
                                node_id=prev_n,
                                segment_id=seg_id,
                                approach_dir=(ux, uy),
                            )
                        )
                    s += step_d

                if prev_n not in seen_nodes:
                    seen_nodes.add(prev_n)
                    bfs.append((prev_n, dist_from_merge + norm))

        # Order slots cleanly by increasing distance from merge_pos
        candidates.sort(key=lambda sl: math.hypot(sl.anchor_pos[0] - self.merge_pos[0], sl.anchor_pos[1] - self.merge_pos[1]))
        for idx, sl in enumerate(candidates, start=1):
            sl.index = idx
        return candidates

    def reset(self) -> None:
        self.entries.clear()
        self.queue_order.clear()
        self.reserved_vehicle_id = None
        self.completed_count = 0
        self._next_arrival_seq = 1

    def is_enqueued(self, vehicle_id: int) -> bool:
        return vehicle_id in self.entries

    def get_entry(self, vehicle_id: int) -> Optional[ExitQueueEntry]:
        return self.entries.get(vehicle_id)

    @property
    def active_count(self) -> int:
        return len(self.queue_order)

    def max_road_staging_slots(self) -> int:
        """Maximum concurrent non-reserved exiting vehicles staged on approach lanes."""
        if not self.queue_slots:
            return 2
        return max(2, min(len(self.queue_slots), 3))

    def register_exit(
        self,
        vehicle_id: int,
        display_label: str,
        slot_id: str,
        now_s: float = 0.0,
    ) -> Tuple[bool, ExitQueueEntry]:
        """Idempotently register a vehicle into the exit queue (ranked dynamically in schedule())."""
        if vehicle_id in self.entries:
            return False, self.entries[vehicle_id]
        seq = self._next_arrival_seq
        self._next_arrival_seq += 1
        pos = len(self.queue_order) + 1
        entry = ExitQueueEntry(
            vehicle_id=vehicle_id,
            display_label=display_label,
            slot_id=slot_id,
            queue_position=pos,
            state=EXIT_REQUESTED,
            holding_slot=None,
            holding_in_bay=True,
            has_zone_reservation=False,
            requested_at_s=now_s,
            state_entered_s=now_s,
            arrival_seq=seq,
        )
        self.entries[vehicle_id] = entry
        self.queue_order.append(vehicle_id)
        return True, entry

    def release_vehicle(self, vehicle_id: int, completed: bool = False) -> None:
        """Remove vehicle cleanly from exit queue & release any conflict-zone reservation."""
        entry = self.entries.pop(vehicle_id, None)
        if vehicle_id in self.queue_order:
            self.queue_order.remove(vehicle_id)
        if self.reserved_vehicle_id == vehicle_id:
            self.reserved_vehicle_id = None
        if entry is not None:
            entry.has_zone_reservation = False
            entry.state = EXIT_COMPLETED if completed else EXIT_REQUESTED
            if completed:
                self.completed_count += 1
        self._renumber_positions()

    def _renumber_positions(self) -> None:
        for idx, vid in enumerate(self.queue_order, start=1):
            e = self.entries.get(vid)
            if e is not None:
                e.queue_position = idx

    def is_inside_conflict_zone(self, x: float, y: float) -> bool:
        """Return True if coordinate (x, y) lies inside the exclusive merge/exit box."""
        if math.hypot(x - self.merge_pos[0], y - self.merge_pos[1]) <= self.conflict_radius_px:
            return True
        if math.hypot(x - self.exit_pos[0], y - self.exit_pos[1]) <= max(self.conflict_radius_px * 0.85, 55.0):
            return True
        return False

    def _can_reach_exit(self, vehicle: object, planner: object) -> bool:
        """Verify an unblocked NetworkX exit path exists from vehicle's current/upcoming anchor."""
        route_nodes: List[str] = list(getattr(vehicle, "route_nodes", []))
        slot_id = str(getattr(vehicle, "assigned_slot_id", ""))
        anchors = []
        if len(route_nodes) >= 2:
            anchors.append(route_nodes[1])
            anchors.append(route_nodes[0])
        elif route_nodes:
            anchors.append(route_nodes[0])
        if slot_id:
            anchors.append(slot_id)
        for anchor in anchors:
            try:
                planner.plan_route(anchor, self.exit_node, ignore_congestion=False)
                return True
            except nx.NetworkXNoPath:
                continue
        return False

    def _conflict_zone_physically_clear(
        self,
        vehicles: Dict[int, object],
        exclude_vid: Optional[int] = None,
    ) -> bool:
        """Confirm no OTHER active vehicle is physically lingering inside the conflict box."""
        for vid, v in vehicles.items():
            if vid == exclude_vid or getattr(v, "state", "parked") == "parked":
                continue
            entry = self.entries.get(vid)
            if entry is not None and entry.holding_in_bay:
                continue
            vx = float(getattr(v, "render_x"))
            vy = float(getattr(v, "render_y"))
            cx = float(getattr(v, "x"))
            cy = float(getattr(v, "y"))
            if self.is_inside_conflict_zone(vx, vy) or self.is_inside_conflict_zone(cx, cy):
                return False
        return True

    def _has_upstream_leader_on_corridor(
        self,
        vid: int,
        entry: ExitQueueEntry,
        vehicle: object,
        vehicles: Dict[int, object],
    ) -> bool:
        """
        Return True if an earlier-queued vehicle (#j < #k) is still farther from EXIT along
        the same exit route corridor (so pulling out now would place #k physically ahead of #j
        and create a same-lane head-of-line block).
        """
        v_route: List[str] = list(getattr(vehicle, "route_nodes", []))
        if len(v_route) < 2:
            return False
        access_node = v_route[1]  # Node where this stall pulls onto the road (e.g. U_03 or L_10)
        v_dist_m = math.hypot(
            float(getattr(vehicle, "x")) - self.merge_pos[0],
            float(getattr(vehicle, "y")) - self.merge_pos[1],
        )

        for oid in self.queue_order:
            if oid == vid:
                break  # Only earlier-queued (#j < #k) vehicles matter
            ov = vehicles.get(oid)
            if ov is None or getattr(ov, "state", "parked") == "parked":
                continue
            o_route: List[str] = list(getattr(ov, "route_nodes", []))
            if access_node in o_route:
                o_dist_m = math.hypot(
                    float(getattr(ov, "x")) - self.merge_pos[0],
                    float(getattr(ov, "y")) - self.merge_pos[1],
                )
                # Earlier vehicle #j has not yet passed this stall's access node
                if o_dist_m > max(0.0, v_dist_m - 120.0):
                    return True
        return False

    def _remaining_path_distance(self, vehicle: object, planner: object) -> Optional[float]:
        """Compute exact polyline distance along vehicle's remaining route_nodes to exit."""
        rnodes: List[str] = list(getattr(vehicle, "route_nodes", []))
        if len(rnodes) < 2:
            return None
        try:
            vx = float(getattr(vehicle, "x"))
            vy = float(getattr(vehicle, "y"))
            p1 = planner.get_node_pos(rnodes[1])
            total = math.hypot(vx - p1[0], vy - p1[1])
            prev = p1
            for node_id in rnodes[2:]:
                nxt = planner.get_node_pos(node_id)
                total += math.hypot(nxt[0] - prev[0], nxt[1] - prev[1])
                prev = nxt
            return total
        except Exception:
            return None

    def _find_physical_front_blocker(
        self,
        res_vid: int,
        res_v: object,
        vehicles: Dict[int, object],
        planner: object,
    ) -> Optional[int]:
        """
        Return the frontmost queued road vehicle physically obstructing `res_v` along
        `res_v`'s remaining route to exit, breaking single-lane Head-of-Line deadlocks.
        """
        res_rnodes: List[str] = list(getattr(res_v, "route_nodes", []))
        if len(res_rnodes) < 2:
            return None
        res_edges: Dict[Tuple[str, str], int] = {
            (res_rnodes[i], res_rnodes[i + 1]): i
            for i in range(len(res_rnodes) - 1)
        }
        res_rem = self._remaining_path_distance(res_v, planner)
        if res_rem is None:
            return None

        res_waiting_on_traffic = getattr(res_v, "wait_reason", None) in (
            "VEHICLE_AHEAD",
            "INTERSECTION",
        )

        best_vid: Optional[int] = None
        best_rem: float = float("inf")

        for cand_vid in self.queue_order:
            if cand_vid == res_vid:
                continue
            cand_entry = self.entries.get(cand_vid)
            cand_v = vehicles.get(cand_vid)
            if cand_entry is None or cand_v is None or cand_entry.holding_in_bay:
                continue
            if not self._can_reach_exit(cand_v, planner):
                continue

            cand_rnodes: List[str] = list(getattr(cand_v, "route_nodes", []))
            if len(cand_rnodes) < 2:
                continue
            cand_edge = (cand_rnodes[0], cand_rnodes[1])
            if cand_edge not in res_edges:
                continue

            cand_rem = self._remaining_path_distance(cand_v, planner)
            if cand_rem is None or (cand_rem + 12.0 >= res_rem):
                continue

            cand_near_exit = (
                math.hypot(
                    float(getattr(cand_v, "x")) - self.merge_pos[0],
                    float(getattr(cand_v, "y")) - self.merge_pos[1],
                )
                <= self.conflict_radius_px + 65.0
            )
            if res_waiting_on_traffic or cand_near_exit or cand_entry.state == EXIT_READY:
                if cand_rem < best_rem:
                    best_rem = cand_rem
                    best_vid = cand_vid

        return best_vid

    def _compute_exit_cost(
        self,
        vid: int,
        entry: ExitQueueEntry,
        vehicle: object,
        vehicles: Dict[int, object],
        planner: object,
        now_s: float,
    ) -> Tuple[bool, float, float, float, int]:
        """
        Compute actual shortest valid NetworkX road-network cost from vehicle's
        current position / parking slot to EXIT, incorporating distance, travel time,
        congestion, blockages, active conflicting traffic, and starvation relief.
        """
        if getattr(vehicle, "blocked_no_route", False):
            entry.route_reachable = False
            entry.estimated_exit_distance = float("inf")
            entry.estimated_exit_time_s = float("inf")
            entry.estimated_exit_cost = float("inf")
            entry.conflict_vehicles_on_route = 0
            entry._last_eval_key = ()
            return False, float("inf"), float("inf"), float("inf"), 0

        rnodes: List[str] = list(getattr(vehicle, "route_nodes", []))
        primary_anchor = (
            rnodes[1]
            if (entry.has_left_bay and len(rnodes) >= 2)
            else entry.slot_id
        )
        blocked_sig = frozenset(getattr(planner, "blocked_segments", ()))
        q_sig = tuple(self.queue_order)
        eval_key = (blocked_sig, primary_anchor, entry.holding_in_bay, len(q_sig))
        if (
            entry._last_eval_key == eval_key
            and (float(now_s) - entry._last_cost_eval_s) < 0.25
            and math.isfinite(entry.estimated_exit_distance)
        ):
            return (
                entry.route_reachable,
                entry.estimated_exit_distance,
                entry.estimated_exit_time_s,
                entry.estimated_exit_cost,
                entry.conflict_vehicles_on_route,
            )

        vx = float(getattr(vehicle, "x"))
        vy = float(getattr(vehicle, "y"))
        anchors: List[Tuple[str, float]] = []

        if entry.has_left_bay and len(rnodes) >= 2:
            for cand_n in (rnodes[1], rnodes[0]):
                if getattr(planner, "graph").has_node(cand_n):
                    px, py = getattr(planner, "get_node_pos")(cand_n)
                    anchors.append((cand_n, math.hypot(vx - px, vy - py)))
        elif getattr(planner, "graph").has_node(entry.slot_id):
            px, py = getattr(planner, "get_node_pos")(entry.slot_id)
            anchors.append((entry.slot_id, math.hypot(vx - px, vy - py)))

        best_plan = None
        best_rem = 0.0
        for anchor, rem_d in anchors:
            try:
                plan = planner.plan_route(
                    anchor,
                    self.exit_node,
                    ignore_congestion=True,
                    routing_mode="shortest_distance",
                )
                if float(plan.route_congestion_pct) >= 45.0:
                    chosen_plan = planner.plan_route(
                        anchor,
                        self.exit_node,
                        ignore_congestion=False,
                        routing_mode="congestion_aware",
                    )
                else:
                    chosen_plan = plan
                best_plan = chosen_plan
                best_rem = rem_d
                break
            except nx.NetworkXNoPath:
                continue

        if best_plan is None and entry.has_left_bay and hasattr(planner, "snap_point_to_road"):
            try:
                snap_n, snap_d = planner.snap_point_to_road(
                    (vx, vy), target_node=self.exit_node, prefer_reachable=True
                )
                if not any(a[0] == snap_n for a in anchors):
                    plan = planner.plan_route(
                        snap_n,
                        self.exit_node,
                        ignore_congestion=True,
                        routing_mode="shortest_distance",
                    )
                    best_plan = plan
                    best_rem = float(snap_d)
            except Exception:
                best_plan = None

        if best_plan is None:
            entry.route_reachable = False
            entry.estimated_exit_distance = float("inf")
            entry.estimated_exit_time_s = float("inf")
            entry.estimated_exit_cost = float("inf")
            entry.conflict_vehicles_on_route = 0
            return False, float("inf"), float("inf"), float("inf"), 0

        total_dist = best_rem + float(best_plan.raw_distance)
        v_spd = max(20.0, float(getattr(planner, "vehicle_speed", 140.0)))
        est_time = best_rem / v_spd + float(getattr(best_plan, "estimated_travel_time_s", total_dist / v_spd))
        # Evaluate live congestion directly along the chosen path edges
        seg_cong_map: Dict[str, float] = getattr(planner, "segment_congestion", {})
        route_segs = {s for s in getattr(best_plan, "segment_ids", ()) if s is not None}
        cong_extra = sum(float(seg_cong_map.get(s, 0.0)) for s in route_segs) * 85.0

        # Penalize paths obstructed by active non-exiting vehicles or vehicles physically on the road
        conflict_count = 0
        if route_segs:
            for ovid, ov in vehicles.items():
                if ovid == vid or getattr(ov, "state", "parked") == "parked":
                    continue
                o_entry = self.entries.get(ovid)
                if o_entry is not None and not o_entry.has_left_bay:
                    continue
                o_segs = {s for s in getattr(ov, "segment_ids", ())[:2] if s is not None}
                if o_segs & route_segs:
                    conflict_count += 1

        wait_age_s = max(0.0, float(now_s) - float(entry.requested_at_s))
        age_credit = (
            max(0.0, wait_age_s - self._starvation_age_threshold_s) * 140.0
        )
        eff_cost = max(
            0.0,
            total_dist + 0.45 * cong_extra + 18.0 * est_time + 50.0 * conflict_count - age_credit,
        )

        entry.route_reachable = True
        entry.estimated_exit_distance = round(total_dist, 1)
        entry.estimated_exit_time_s = round(est_time, 2)
        entry.estimated_exit_cost = round(eff_cost, 1)
        entry.conflict_vehicles_on_route = conflict_count
        entry._last_eval_key = eval_key
        entry._last_cost_eval_s = float(now_s)
        return True, total_dist, est_time, eff_cost, conflict_count

    def schedule(
        self,
        vehicles: Dict[int, object],
        planner: object,
        now_s: float = 0.0,
    ) -> Optional[int]:
        """
        Update dynamic road-network exit costs, prioritize reachable lower-cost
        exits safely (preserving arrival order on near-equal ties), grant exclusive
        conflict-zone permission, assign holding slots, and clean up stale entries.
        """
        # 1. Leak protection: remove entries whose vehicle disappeared from manager
        stale = [vid for vid in self.queue_order if vid not in vehicles]
        for vid in stale:
            self.release_vehicle(vid, completed=False)

        if self.reserved_vehicle_id is not None and self.reserved_vehicle_id not in vehicles:
            self.reserved_vehicle_id = None

        # 2. Dynamically evaluate current road-network exit costs for all queued vehicles
        costs: Dict[int, float] = {}
        reach: Dict[int, bool] = {}
        committed_holder: Optional[int] = None

        for vid in list(self.queue_order):
            v = vehicles.get(vid)
            entry = self.entries.get(vid)
            if v is None or entry is None:
                continue
            r_ok, rem_d, _, eff_cost, _ = self._compute_exit_cost(
                vid, entry, v, vehicles, planner, now_s
            )
            reach[vid] = r_ok
            costs[vid] = eff_cost

            if vid == self.reserved_vehicle_id and r_ok:
                in_zone = self.is_inside_conflict_zone(float(getattr(v, "x")), float(getattr(v, "y")))
                near_commit = entry.has_left_bay and (rem_d <= self.conflict_radius_px + 95.0)
                if in_zone or near_commit:
                    committed_holder = vid

        # 3. Re-rank queue dynamically (either cost-aware or optional fifo)
        if self.scheduling_policy == "cost" and len(self.queue_order) > 1:
            # Put committed conflict-zone holder first, then lowest valid cost, unreachable last
            def _base_key(vid: int) -> Tuple[int, int, float, int, int]:
                if vid == committed_holder:
                    return (0, 0, -1.0, 0, vid)
                e = self.entries[vid]
                if not reach.get(vid, False):
                    return (2, 1, float("inf"), e.arrival_seq, vid)
                return (1, 0, costs[vid], e.arrival_seq, vid)

            ordered = sorted(self.queue_order, key=_base_key)
            # Apply clean epsilon tie-breaking by arrival order (requested_at_s, arrival_seq)
            swapped = True
            while swapped:
                swapped = False
                for i in range(len(ordered) - 1):
                    a, b = ordered[i], ordered[i + 1]
                    if a == committed_holder or not reach.get(a, False) or not reach.get(b, False):
                        continue
                    if abs(costs[a] - costs[b]) <= self._cost_tie_epsilon:
                        ea, eb = self.entries[a], self.entries[b]
                        if (ea.requested_at_s, ea.arrival_seq, a) > (eb.requested_at_s, eb.arrival_seq, b):
                            ordered[i], ordered[i + 1] = b, a
                            swapped = True
            self.queue_order = ordered

        self._renumber_positions()

        # 4. Safe handover if holder is blocked/obstructed or a non-committed far holder is
        #    outperformed by a much closer unobstructed candidate (e.g. Car B right by exit)
        if self.reserved_vehicle_id is not None:
            res_v = vehicles.get(self.reserved_vehicle_id)
            res_entry = self.entries.get(self.reserved_vehicle_id)
            if res_v is None or res_entry is None:
                self.reserved_vehicle_id = None
            else:
                in_zone = self.is_inside_conflict_zone(
                    float(getattr(res_v, "x")), float(getattr(res_v, "y"))
                )
                if not in_zone and not reach.get(self.reserved_vehicle_id, False):
                    res_entry.has_zone_reservation = False
                    res_entry.state = EXIT_QUEUED
                    self.reserved_vehicle_id = None
                elif (
                    self.scheduling_policy == "cost"
                    and committed_holder != self.reserved_vehicle_id
                    and self.queue_order
                    and self.queue_order[0] != self.reserved_vehicle_id
                    and reach.get(self.queue_order[0], False)
                    and self._conflict_zone_physically_clear(vehicles, exclude_vid=None)
                ):
                    top_vid = self.queue_order[0]
                    # Only preempt while still waiting in bay OR dramatically closer on cost
                    if (not res_entry.has_left_bay) or (
                        costs.get(self.reserved_vehicle_id, 0.0) - costs.get(top_vid, 0.0) > 65.0
                    ):
                        res_entry.has_zone_reservation = False
                        res_entry.state = EXIT_APPROACHING if res_entry.has_left_bay else EXIT_QUEUED
                        self.reserved_vehicle_id = None
                elif not in_zone and self._conflict_zone_physically_clear(vehicles, exclude_vid=None):
                    front_vid = self._find_physical_front_blocker(
                        self.reserved_vehicle_id, res_v, vehicles, planner
                    )
                    if front_vid is not None and front_vid in self.queue_order:
                        res_entry.has_zone_reservation = False
                        res_entry.state = EXIT_APPROACHING
                        self.reserved_vehicle_id = None
                        self.queue_order.remove(front_vid)
                        self.queue_order.insert(0, front_vid)
                        self._renumber_positions()

        # 5. Grant exclusive conflict-zone reservation to top reachable candidate in priority order
        if self.reserved_vehicle_id is None and self.queue_order:
            if self._conflict_zone_physically_clear(vehicles, exclude_vid=None):
                for vid in list(self.queue_order):
                    v = vehicles.get(vid)
                    entry = self.entries.get(vid)
                    if v is None or entry is None or not reach.get(vid, False):
                        continue
                    self.reserved_vehicle_id = vid
                    entry.has_zone_reservation = True
                    entry.holding_in_bay = False
                    entry.holding_slot = None
                    if entry.state != EXITING:
                        entry.state = EXITING
                        entry.state_entered_s = now_s
                    break

        # 6. Assign non-overlapping holding positions & staggered pull-outs to remaining queue
        road_budget = self.max_road_staging_slots()
        road_used = 0
        slot_cursor = 0

        for vid in self.queue_order:
            entry = self.entries[vid]
            v = vehicles.get(vid)
            if v is None:
                continue

            route_nodes: List[str] = list(getattr(v, "route_nodes", []))
            if route_nodes and route_nodes[0] != entry.slot_id:
                entry.has_left_bay = True
            else:
                try:
                    bay_pos = planner.get_node_pos(entry.slot_id)
                except Exception:
                    bay_pos = None
                if bay_pos is not None:
                    d_bay = math.hypot(
                        float(getattr(v, "x")) - bay_pos[0],
                        float(getattr(v, "y")) - bay_pos[1],
                    )
                    if d_bay > 14.0:
                        entry.has_left_bay = True

            if vid == self.reserved_vehicle_id:
                entry.has_zone_reservation = True
                entry.holding_in_bay = False
                entry.holding_slot = None
                entry.state = EXITING
                continue

            entry.has_zone_reservation = False

            already_on_road = entry.has_left_bay
            blocked_by_upstream = (
                False
                if already_on_road
                else self._has_upstream_leader_on_corridor(vid, entry, v, vehicles)
            )
            bay_near_conflict = (
                not already_on_road
                and math.hypot(
                    float(getattr(v, "x")) - self.merge_pos[0],
                    float(getattr(v, "y")) - self.merge_pos[1],
                )
                <= (self.conflict_radius_px + 95.0)
            )
            direct_to_merge = (
                not already_on_road
                and len(route_nodes) >= 3
                and route_nodes[2] in (self.merge_node, self.exit_node)
            )
            can_enter_road = already_on_road or (
                not blocked_by_upstream
                and not bay_near_conflict
                and not direct_to_merge
                and road_used < road_budget
                and reach.get(vid, self._can_reach_exit(v, planner))
            )
            if can_enter_road:
                road_used += 1
                entry.holding_in_bay = False
                if slot_cursor < len(self.queue_slots):
                    hslot = self.queue_slots[slot_cursor]
                    slot_cursor += 1
                else:
                    hslot = None
                entry.holding_slot = hslot
                dist_m = math.hypot(
                    float(getattr(v, "x")) - self.merge_pos[0],
                    float(getattr(v, "y")) - self.merge_pos[1],
                )
                near_hslot = (
                    hslot is not None
                    and math.hypot(
                        float(getattr(v, "x")) - hslot.anchor_pos[0],
                        float(getattr(v, "y")) - hslot.anchor_pos[1],
                    )
                    <= 22.0
                    and entry.queue_position <= 2
                )
                if dist_m <= self.conflict_radius_px + 50.0 or near_hslot:
                    entry.state = EXIT_READY
                else:
                    entry.state = EXIT_APPROACHING
            else:
                entry.holding_in_bay = True
                entry.holding_slot = None
                entry.state = EXIT_QUEUED

        return self.reserved_vehicle_id

    def should_hold_before_conflict_zone(self, vehicle: object) -> Optional[str]:
        """
        Return wait reason ('EXIT_QUEUE' or 'EXIT_STAGING') if a non-reserved vehicle
        must pause at its holding boundary before entering the exclusive exit zone.
        """
        vid = int(getattr(vehicle, "vehicle_id"))
        entry = self.entries.get(vid)
        if entry is None:
            return None
        if entry.has_zone_reservation or vid == self.reserved_vehicle_id:
            return None
        if entry.holding_in_bay:
            return "EXIT_STAGED"

        # Never stop a car mid-spur inside its own bay; let it finish clearing onto road first
        route_nodes: List[str] = list(getattr(vehicle, "route_nodes", []))
        if len(route_nodes) >= 2 and route_nodes[0] == entry.slot_id:
            return None

        vx = float(getattr(vehicle, "x"))
        vy = float(getattr(vehicle, "y"))
        if self.is_inside_conflict_zone(vx, vy):
            return None  # Already inside edge — let it clear rather than freeze mid-box

        # Hold cleanly at assigned queue slot or at conflict boundary
        if entry.holding_slot is not None:
            hx, hy = entry.holding_slot.anchor_pos
            ux, uy = entry.holding_slot.approach_dir
            # Signed distance remaining along approach toward hold_pos
            rem = (hx - vx) * ux + (hy - vy) * uy
            if -14.0 <= rem <= 10.0 and math.hypot(hx - vx, hy - vy) <= 32.0:
                entry.state = EXIT_READY if entry.holding_slot.index == 1 else EXIT_QUEUED
                return "EXIT_QUEUE"

        # Strict boundary buffer immediately outside the exclusive conflict zone (regardless of node name)
        dist_merge = math.hypot(self.merge_pos[0] - vx, self.merge_pos[1] - vy)
        if dist_merge <= self.conflict_radius_px + 18.0:
            entry.state = EXIT_READY
            return "EXIT_QUEUE"
        return None
