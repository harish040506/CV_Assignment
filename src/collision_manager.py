"""
Collision Avoidance, Traffic Signal Compliance & Queue Management Module.

Evaluates safe vehicle-following spacing, emergency stopping distances,
traffic signal stop lines, intersection occupancy clearance, and deadlock
prevention for all active vehicles in the parking facility.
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
from src.traffic_signal import SIGNAL_GREEN, TrafficSignalManager


def _obb_corners(cx: float, cy: float, angle_deg: float, half_len: float, half_wid: float) -> Tuple[Tuple[float, float], ...]:
    """Return the 4 world-space vertices of a vehicle's oriented bounding box."""
    rad = math.radians(angle_deg)
    ux, uy = math.cos(rad), -math.sin(rad)
    px, py = -uy, ux  # perpendicular right-normal
    return (
        (cx + ux * half_len + px * half_wid, cy + uy * half_len + py * half_wid),
        (cx + ux * half_len - px * half_wid, cy + uy * half_len - py * half_wid),
        (cx - ux * half_len - px * half_wid, cy - uy * half_len - py * half_wid),
        (cx - ux * half_len + px * half_wid, cy - uy * half_len + py * half_wid),
    )


def vehicles_overlap_obb(
    x1: float,
    y1: float,
    angle1_deg: float,
    x2: float,
    y2: float,
    angle2_deg: float,
    margin_px: float = 0.0,
    vehicle_length_px: float = config.VEHICLE_LENGTH_PX,
    vehicle_width_px: float = config.VEHICLE_WIDTH_PX,
) -> bool:
    """Separating Axis Theorem (SAT) overlap test for two 2D vehicle bounding boxes."""
    hl = vehicle_length_px * 0.5 + margin_px * 0.5
    hw = vehicle_width_px * 0.5 + margin_px * 0.5
    box1 = _obb_corners(x1, y1, angle1_deg, hl, hw)
    box2 = _obb_corners(x2, y2, angle2_deg, hl, hw)

    axes: List[Tuple[float, float]] = []
    for ang in (angle1_deg, angle2_deg):
        r = math.radians(ang)
        ux, uy = math.cos(r), -math.sin(r)
        axes.append((ux, uy))
        axes.append((-uy, ux))

    for ax, ay in axes:
        p1 = [v[0] * ax + v[1] * ay for v in box1]
        p2 = [v[0] * ax + v[1] * ay for v in box2]
        if max(p1) <= min(p2) or max(p2) <= min(p1):
            return False
    return True


def _rect_obb_overlap(
    cx1: float,
    cy1: float,
    angle1_deg: float,
    len1: float,
    wid1: float,
    cx2: float,
    cy2: float,
    angle2_deg: float,
    len2: float,
    wid2: float,
) -> bool:
    """SAT overlap test for two differently-sized 2D oriented bounding boxes."""
    box1 = _obb_corners(cx1, cy1, angle1_deg, len1 * 0.5, wid1 * 0.5)
    box2 = _obb_corners(cx2, cy2, angle2_deg, len2 * 0.5, wid2 * 0.5)
    axes: List[Tuple[float, float]] = []
    for ang in (angle1_deg, angle2_deg):
        r = math.radians(ang)
        ux, uy = math.cos(r), -math.sin(r)
        axes.append((ux, uy))
        axes.append((-uy, ux))
    for ax, ay in axes:
        p1 = [v[0] * ax + v[1] * ay for v in box1]
        p2 = [v[0] * ax + v[1] * ay for v in box2]
        if max(p1) <= min(p2) or max(p2) <= min(p1):
            return False
    return True


@dataclass
class MotionDecision:
    """Computed speed multiplier and wait reason for a vehicle on one simulation tick."""

    speed_factor: float          # 0.0 (stopped) .. 1.0 (full speed)
    wait_reason: Optional[str]   # None, "VEHICLE_AHEAD", "SIGNAL", "INTERSECTION", "CONGESTED", "NO_ROUTE"
    blocking_node: Optional[str] = None


class CollisionManager:
    """Enforces vehicle spacing, OBB clearance, signal compliance, and intersection safety."""

    def __init__(
        self,
        safe_follow_px: float = config.SAFE_FOLLOW_DISTANCE_PX,
        emergency_stop_px: float = config.EMERGENCY_STOP_DISTANCE_PX,
        intersection_radius_px: float = 60.0,
        stop_line_outer_px: float = 76.0,
        vehicle_length_px: float = config.VEHICLE_LENGTH_PX,
        vehicle_width_px: float = config.VEHICLE_WIDTH_PX,
        opposing_clear_lat_px: float = 31.0,
        static_obstacles: Optional[List[Tuple[str, float, float, float, float, float]]] = None,
    ) -> None:
        self.safe_follow_px = float(safe_follow_px)
        self.emergency_stop_px = float(emergency_stop_px)
        self.intersection_radius_px = float(intersection_radius_px)
        self.stop_line_outer_px = float(stop_line_outer_px)
        self.vehicle_length_px = float(vehicle_length_px)
        self.vehicle_width_px = float(vehicle_width_px)
        self.opposing_clear_lat_px = float(opposing_clear_lat_px)
        # Physical occupied bay obstacles: (slot_id, cx, cy, angle_deg, len_px, wid_px)
        self.static_obstacles: List[Tuple[str, float, float, float, float, float]] = list(
            static_obstacles or []
        )

    @staticmethod
    def _priority_key(vehicle: object) -> Tuple[int, int, int, int]:
        """Higher tuple has right-of-way when breaking simultaneous intersection/queue ties."""
        state = getattr(vehicle, "state", "moving")
        vid = int(getattr(vehicle, "vehicle_id", 0))
        q_state = getattr(vehicle, "exit_queue_state", None)
        q_pos = int(getattr(vehicle, "exit_queue_pos", 0) or 0)
        override = 1 if float(getattr(vehicle, "deadlock_override_timer", 0.0) or 0.0) > 0.0 else 0
        if q_state == "EXITING":
            rank = 6
        elif q_state == "EXIT_READY":
            rank = 5
        elif state == "exiting":
            rank = 4
        elif state == "moving":
            rank = 2
        else:
            rank = 1
        return (override, rank, -q_pos if q_pos > 0 else 0, -vid)

    def _is_inside_intersection(
        self, x: float, y: float, inter_pos: Tuple[float, float]
    ) -> bool:
        return math.hypot(x - inter_pos[0], y - inter_pos[1]) <= self.intersection_radius_px

    def evaluate_vehicle_motion(
        self,
        vehicle: object,
        all_vehicles: Iterable[object],
        signal_manager: TrafficSignalManager,
        ux: float,
        uy: float,
        blocked_segments: Optional[set] = None,
        lookahead_px: float = 4.0,
        exit_queue_manager: Optional[object] = None,
    ) -> MotionDecision:
        """
        Compute safe speed multiplier (0.0 to 1.0) considering:
          0. Invalid/blocked active segments, no-route holds & exit conflict-zone holding.
          1. Traffic signal state and cross-traffic clearance at upcoming intersections.
          2. Vehicle-following spacing, turning OBB clearance, and head-on narrow-lane yield.
        """
        vx = float(getattr(vehicle, "render_x"))
        vy = float(getattr(vehicle, "render_y"))
        v_id = int(getattr(vehicle, "vehicle_id"))
        v_angle = float(getattr(vehicle, "display_angle_deg", getattr(vehicle, "angle_deg", 0.0)))
        route_nodes: List[str] = list(getattr(vehicle, "route_nodes", []))
        segment_ids: List[Optional[str]] = list(getattr(vehicle, "segment_ids", []))
        waypoints: List[Tuple[float, float]] = list(getattr(vehicle, "waypoints", []))
        rem_on_leg = (
            math.hypot(waypoints[0][0] - float(getattr(vehicle, "x")), waypoints[0][1] - float(getattr(vehicle, "y")))
            if len(waypoints) >= 2
            else float("inf")
        )
        my_prio = self._priority_key(vehicle)

        if getattr(vehicle, "blocked_no_route", False):
            return MotionDecision(0.0, "NO_ROUTE")

        # 0. Prevent entering a newly blocked segment if not yet rerouted
        if blocked_segments and segment_ids and segment_ids[0] in blocked_segments:
            return MotionDecision(0.0, "CONGESTED")

        # 0b. Enforce exclusive Exit Conflict Zone boundary before entering E_S -> EXIT
        if exit_queue_manager is not None:
            hold_reason = exit_queue_manager.should_hold_before_conflict_zone(vehicle)
            if hold_reason is not None:
                return MotionDecision(0.0, hold_reason)

        best_factor = 1.0
        wait_reason: Optional[str] = None
        blocking_node: Optional[str] = None

        # 1. Check Traffic Signal & Intersection Occupancy at immediate next node
        if len(route_nodes) >= 2:
            next_node = route_nodes[1]
            sig = signal_manager.get_signal(next_node)
            if sig is not None:
                ix, iy = sig.pos
                dist_to_inter = math.hypot(ix - float(getattr(vehicle, "x")), iy - float(getattr(vehicle, "y")))
                # Exclusive exit-zone reservation holder gets clearance through merge node signal
                is_exit_holder = (
                    exit_queue_manager is not None
                    and next_node == getattr(exit_queue_manager, "merge_node", "")
                    and v_id == getattr(exit_queue_manager, "reserved_vehicle_id", None)
                )
                # Only obey stop line BEFORE entering the intersection box
                if self.intersection_radius_px < dist_to_inter <= self.stop_line_outer_px:
                    axis = "NS" if abs(uy) >= abs(ux) else "EW"
                    sig_state = sig.get_axis_state(axis)
                    if sig_state != SIGNAL_GREEN and not is_exit_holder:
                        return MotionDecision(0.0, "SIGNAL", blocking_node=next_node)

                    # Even on GREEN, wait if cross-traffic or a turning/rerouting vehicle is clearing the box
                    for other in all_vehicles:
                        o_id = int(getattr(other, "vehicle_id"))
                        if (
                            o_id == v_id
                            or getattr(other, "state", "parked") == "parked"
                            or getattr(other, "exit_holding_in_bay", False)
                        ):
                            continue
                        ox = float(getattr(other, "x"))
                        oy = float(getattr(other, "y"))
                        rx_pos = float(getattr(other, "render_x"))
                        ry_pos = float(getattr(other, "render_y"))
                        in_box = (
                            self._is_inside_intersection(ox, oy, sig.pos)
                            or self._is_inside_intersection(rx_pos, ry_pos, sig.pos)
                        )
                        if in_box:
                            o_rad = math.radians(float(getattr(other, "angle_deg")))
                            oux, ouy = math.cos(o_rad), -math.sin(o_rad)
                            dot_h = ux * oux + uy * ouy
                            if abs(dot_h) < 0.75 or getattr(other, "rerouted_timer", 0.0) > 0.0:
                                return MotionDecision(0.0, "INTERSECTION", blocking_node=next_node)

        # Predicted next-step render position along intended heading
        next_vx = vx + ux * lookahead_px
        next_vy = vy + uy * lookahead_px

        # 1b. Never drive into physical static occupied bay vehicles (e.g. aerial CAR bays)
        my_slot_id = str(getattr(vehicle, "assigned_slot_id", ""))
        for obs_id, ox, oy, o_ang, o_len, o_wid in self.static_obstacles:
            if obs_id == my_slot_id:
                continue
            rx, ry = ox - vx, oy - vy
            dist = math.hypot(rx, ry)
            if dist > max(o_len, self.vehicle_length_px) * 1.4:
                continue
            fwd = rx * ux + ry * uy
            next_dist = math.hypot(ox - next_vx, oy - next_vy)
            if fwd > -2.0 and next_dist < dist + 0.5:
                if _rect_obb_overlap(
                    next_vx,
                    next_vy,
                    v_angle,
                    self.vehicle_length_px,
                    self.vehicle_width_px,
                    ox,
                    oy,
                    o_ang,
                    o_len,
                    o_wid,
                ):
                    return MotionDecision(0.0, "STATIC_OBSTACLE", blocking_node=obs_id)

        # 2. Vehicle-to-vehicle spacing, turning OBB clearance & conflict resolution
        for other in all_vehicles:
            o_id = int(getattr(other, "vehicle_id"))
            if o_id == v_id:
                continue
            o_state = getattr(other, "state", "parked")
            if o_state == "parked" or getattr(other, "exit_holding_in_bay", False):
                # Moving vehicles must never clip across already-parked cars either
                ox = float(getattr(other, "render_x"))
                oy = float(getattr(other, "render_y"))
                o_ang = float(getattr(other, "display_angle_deg", getattr(other, "angle_deg", 0.0)))
                rx, ry = ox - vx, oy - vy
                dist = math.hypot(rx, ry)
                if dist <= self.vehicle_length_px * 1.4:
                    fwd = rx * ux + ry * uy
                    next_dist = math.hypot(ox - next_vx, oy - next_vy)
                    if fwd > -2.0 and next_dist < dist + 0.5 and vehicles_overlap_obb(
                        next_vx,
                        next_vy,
                        v_angle,
                        ox,
                        oy,
                        o_ang,
                        margin_px=1.0,
                        vehicle_length_px=self.vehicle_length_px,
                        vehicle_width_px=self.vehicle_width_px,
                    ):
                        return MotionDecision(0.0, "VEHICLE_AHEAD", blocking_node=blocking_node)
                continue

            ox = float(getattr(other, "render_x"))
            oy = float(getattr(other, "render_y"))
            o_angle = float(getattr(other, "display_angle_deg", getattr(other, "angle_deg", 0.0)))
            rx, ry = ox - vx, oy - vy
            dist = math.hypot(rx, ry)
            if dist > self.safe_follow_px + self.vehicle_length_px * 1.4:
                continue

            fwd = rx * ux + ry * uy
            lat = abs(rx * (-uy) + ry * ux)
            o_move_rad = math.radians(float(getattr(other, "angle_deg")))
            oux, ouy = math.cos(o_move_rad), -math.sin(o_move_rad)
            dot = ux * oux + uy * ouy

            # Separate right-hand opposing lanes pass freely once laterally separated,
            # EXCEPT when the ego vehicle is entering a corner turn or inside the opponent's OBB
            if dot < -0.5 and lat >= self.opposing_clear_lat_px:
                near_turn_corner = (
                    len(waypoints) >= 2
                    and math.hypot(waypoints[0][0] - float(getattr(vehicle, "x")), waypoints[0][1] - float(getattr(vehicle, "y")))
                    <= max(38.0, self.vehicle_length_px * 0.75)
                )
                if not near_turn_corner and not vehicles_overlap_obb(
                    next_vx,
                    next_vy,
                    v_angle,
                    ox,
                    oy,
                    o_angle,
                    margin_px=2.0,
                    vehicle_length_px=self.vehicle_length_px,
                    vehicle_width_px=self.vehicle_width_px,
                ):
                    continue

            # Pre-hold lower-priority vehicle outside shared bay-turn box before entering opposite turn envelope
            if dot < -0.5 and lat < self.opposing_clear_lat_px and fwd > 0.0 and my_prio < self._priority_key(other):
                o_wps_chk: List[Tuple[float, float]] = list(getattr(other, "waypoints", []))
                if len(waypoints) >= 2 and len(o_wps_chk) >= 2:
                    if math.hypot(waypoints[0][0] - o_wps_chk[0][0], waypoints[0][1] - o_wps_chk[0][1]) < 20.0:
                        if rem_on_leg <= self.vehicle_length_px * 1.15:
                            return MotionDecision(0.0, "VEHICLE_AHEAD", blocking_node=blocking_node)

            if dist > self.safe_follow_px + 20.0:
                continue

            # Hard 2D oriented bounding-box lookahead check if advancing moves closer
            next_dist = math.hypot(ox - next_vx, oy - next_vy)
            if fwd > -2.0 and next_dist < dist + 0.5:
                if vehicles_overlap_obb(
                    next_vx,
                    next_vy,
                    v_angle,
                    ox,
                    oy,
                    o_angle,
                    margin_px=2.0,
                    vehicle_length_px=self.vehicle_length_px,
                    vehicle_width_px=self.vehicle_width_px,
                ):
                    return MotionDecision(0.0, "VEHICLE_AHEAD", blocking_node=blocking_node)

            # Corner lookahead: if approaching a sharp turn onto waypoints[1], ensure the post-turn
            # lane-offset footprint does not sweep into a vehicle ahead past the turn junction.
            if len(waypoints) >= 2:
                cx_w, cy_w = float(getattr(vehicle, "x")), float(getattr(vehicle, "y"))
                dist_corner = math.hypot(waypoints[0][0] - cx_w, waypoints[0][1] - cy_w)
                if dist_corner <= max(30.0, self.vehicle_length_px * 0.65) and dist < self.safe_follow_px:
                    ndx = waypoints[1][0] - waypoints[0][0]
                    ndy = waypoints[1][1] - waypoints[0][1]
                    nn = math.hypot(ndx, ndy)
                    if nn > 1e-3:
                        next_ang = math.degrees(math.atan2(-ndy, ndx))
                        if abs(((next_ang - v_angle + 180.0) % 360.0) - 180.0) > 25.0:
                            nux, nuy = ndx / nn, ndy / nn
                            cur_lane_off = (vx - cx_w) * (-uy) + (vy - cy_w) * ux
                            post_x = waypoints[0][0] + (-nuy) * cur_lane_off
                            post_y = waypoints[0][1] + nux * cur_lane_off
                            rel_cx = ox - post_x
                            rel_cy = oy - post_y
                            o_along_next = rel_cx * nux + rel_cy * nuy
                            o_lat_next = abs(rel_cx * (-nuy) + rel_cy * nux)
                            corner_margin = max(14.0, self.vehicle_width_px * 0.55)
                            if (
                                o_along_next >= -8.0
                                and o_lat_next <= self.vehicle_width_px * 1.25
                                and (
                                    vehicles_overlap_obb(
                                        post_x,
                                        post_y,
                                        next_ang,
                                        ox,
                                        oy,
                                        o_angle,
                                        margin_px=corner_margin,
                                        vehicle_length_px=self.vehicle_length_px,
                                        vehicle_width_px=self.vehicle_width_px,
                                    )
                                    or vehicles_overlap_obb(
                                        waypoints[0][0],
                                        waypoints[0][1],
                                        next_ang,
                                        ox,
                                        oy,
                                        o_angle,
                                        margin_px=4.0,
                                        vehicle_length_px=self.vehicle_length_px,
                                        vehicle_width_px=self.vehicle_width_px,
                                    )
                                )
                            ):
                                return MotionDecision(0.0, "VEHICLE_AHEAD", blocking_node=blocking_node)

            # Near-proximity safety envelope during turns/corners (strictly asymmetric priority)
            near_thresh = max(52.0, self.vehicle_length_px * 0.95)
            near_lat = max(32.0, self.vehicle_width_px * 1.05)
            near_fwd = max(42.0, self.vehicle_length_px * 0.78)
            if dist < near_thresh and fwd > 0.0 and lat < near_lat:
                if my_prio < self._priority_key(other) or fwd < near_fwd * 0.72:
                    return MotionDecision(0.0, "VEHICLE_AHEAD", blocking_node=blocking_node)

            if 0.0 < fwd < self.safe_follow_px and lat < self.opposing_clear_lat_px:
                # Narrow-road / bay-spur head-on resolution:
                # Hold lower-priority opposing vehicle outside the shared turn box so higher-priority
                # opposite vehicle has space to reach the junction and turn off cleanly.
                if dot < -0.5 and lat < self.opposing_clear_lat_px:
                    o_wps: List[Tuple[float, float]] = list(getattr(other, "waypoints", []))
                    o_rem = (
                        math.hypot(o_wps[0][0] - float(getattr(other, "x")), o_wps[0][1] - float(getattr(other, "y")))
                        if len(o_wps) >= 2
                        else float("inf")
                    )
                    if my_prio < self._priority_key(other):
                        if rem_on_leg <= self.vehicle_length_px * 1.15 and o_rem <= self.safe_follow_px * 1.35:
                            return MotionDecision(0.0, "VEHICLE_AHEAD", blocking_node=blocking_node)
                        return MotionDecision(0.0, "VEHICLE_AHEAD", blocking_node=blocking_node)
                    if fwd <= self.emergency_stop_px:
                        return MotionDecision(0.0, "VEHICLE_AHEAD", blocking_node=blocking_node)

                # Perpendicular intersection / merge conflict:
                # Yield unconditionally if 'other' is already closer/inside our crossing corridor;
                # only apply priority tie-break when both are outside immediate collision range.
                if -0.5 <= dot <= 0.5:
                    o_fwd = (-rx) * oux + (-ry) * ouy
                    o_lat = abs((-rx) * (-ouy) + (-ry) * oux)
                    if o_fwd < max(28.0, self.vehicle_length_px * 0.52) or fwd <= self.emergency_stop_px:
                        return MotionDecision(0.0, "INTERSECTION", blocking_node=blocking_node)
                    if 0.0 < o_fwd < self.safe_follow_px and o_lat < self.opposing_clear_lat_px:
                        if my_prio > self._priority_key(other) and fwd >= o_fwd - 8.0:
                            continue
                        if my_prio < self._priority_key(other):
                            return MotionDecision(0.0, "INTERSECTION", blocking_node=blocking_node)

                if fwd <= self.emergency_stop_px:
                    return MotionDecision(0.0, "VEHICLE_AHEAD", blocking_node=blocking_node)

                factor = (fwd - self.emergency_stop_px) / max(
                    1.0, self.safe_follow_px - self.emergency_stop_px
                )
                if factor < best_factor:
                    best_factor = max(0.0, min(1.0, factor))
                    wait_reason = "VEHICLE_AHEAD"

        return MotionDecision(best_factor, wait_reason, blocking_node)
