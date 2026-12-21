"""
Vehicle Trajectory & Manoeuvre Analysis Module (Part 7).

Analyzes consecutive spatially mapped ArUco vehicle poses against PathPlanner
routes and allocated bays to detect:
  - Forward vs Reverse movement (comparing heading vs displacement direction)
  - Legitimate bay reverse manoeuvres (without false wrong-way alarms)
  - Wrong-way movement (temporal smoothing)
  - Route deviation (triggering isolated PathPlanner replanning)
  - Unexpected turns, abnormal stopping, post-verification movement & departure
"""

from dataclasses import dataclass, field
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.marker_detector import angular_diff_deg


def _point_to_segment_distance(
    pt: Tuple[float, float],
    a: Tuple[float, float],
    b: Tuple[float, float],
) -> float:
    px, py = pt
    ax, ay = a
    bx, by = b
    vx, vy = bx - ax, by - ay
    denom = vx * vx + vy * vy
    if denom <= 1e-6:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / denom))
    proj_x, proj_y = ax + t * vx, ay + t * vy
    return math.hypot(px - proj_x, py - proj_y)


def point_to_polyline_distance(
    pt: Tuple[float, float],
    poly: Sequence[Tuple[float, float]],
) -> float:
    if not poly:
        return 0.0
    if len(poly) == 1:
        return math.hypot(pt[0] - poly[0][0], pt[1] - poly[0][1])
    return min(
        _point_to_segment_distance(pt, poly[i], poly[i + 1])
        for i in range(len(poly) - 1)
    )


@dataclass
class TrajectoryEvent:
    """Validated trajectory / manoeuvre event observed from CV pose sequence."""

    vehicle_id: int
    marker_id: int
    event_type: str      # "WRONG_WAY", "ROUTE_DEVIATION", "REVERSE_MANOEUVRE", "UNEXPECTED_TURN", "ABNORMAL_STOP", "POST_VERIFY_MOVEMENT", "DEPARTED_BAY"
    facility_pos: Tuple[float, float]
    confidence: float
    details: str
    timestamp: float = 0.0
    source: str = "LIVE_CAMERA"


@dataclass
class VehicleTrajectoryState:
    """Continuous per-vehicle manoeuvre & temporal smoothing state."""

    vehicle_id: int
    marker_id: int
    motion_mode: str = "STATIONARY"          # "FORWARD", "REVERSE", "STATIONARY"
    deviation_px: float = 0.0
    route_deviation_streak: int = 0
    wrong_way_streak: int = 0
    turn_streak: int = 0
    reverse_streak: int = 0
    needs_replan: bool = False
    is_deviated: bool = False
    is_wrong_way: bool = False
    active_warnings: List[str] = field(default_factory=list)
    events: List[TrajectoryEvent] = field(default_factory=list)


class TrajectoryAnalyzer:
    """Analyzes tracked vehicle trajectories & planned routes for traffic events."""

    def __init__(
        self,
        route_deviation_px: float = config.ROUTE_DEVIATION_MAX_PX,
        deviation_confirm_frames: int = config.ROUTE_DEVIATION_CONFIRM_FRAMES,
        wrong_way_dot: float = config.WRONG_WAY_DOT_THRESHOLD,
        wrong_way_confirm_frames: int = config.WRONG_WAY_CONFIRM_FRAMES,
        bay_manoeuvre_radius_px: float = 95.0,
        abnormal_stop_sec: float = config.PROLONGED_JUNCTION_STOP_SEC,
    ) -> None:
        self.route_deviation_px = float(route_deviation_px)
        self.deviation_confirm_frames = max(1, int(deviation_confirm_frames))
        self.wrong_way_dot = float(wrong_way_dot)
        self.wrong_way_confirm_frames = max(1, int(wrong_way_confirm_frames))
        self.bay_manoeuvre_radius_px = float(bay_manoeuvre_radius_px)
        self.abnormal_stop_sec = float(abnormal_stop_sec)
        self._states: Dict[int, VehicleTrajectoryState] = {}
        self._verified_anchors: Dict[int, Tuple[float, float]] = {}

    def reset(self) -> None:
        self._states.clear()
        self._verified_anchors.clear()

    def clear_vehicle(self, vehicle_id: int) -> None:
        self._states.pop(int(vehicle_id), None)
        self._verified_anchors.pop(int(vehicle_id), None)

    def get_state(self, vehicle_id: int) -> Optional[VehicleTrajectoryState]:
        return self._states.get(int(vehicle_id))

    def analyze_vehicle(
        self,
        vehicle_id: int,
        marker_id: int,
        track: object,
        assigned_slot_pos: Optional[Tuple[float, float]],
        planned_route_pts: Sequence[Tuple[float, float]],
        vehicle_state: str,
        parking_verification_state: str,
        timestamp: float = 0.0,
        is_waiting_intentionally: bool = False,
        inside_assigned_slot: bool = False,
    ) -> VehicleTrajectoryState:
        """Evaluate trajectory history, heading vs motion alignment, wrong-way & deviations."""
        st = self._states.get(vehicle_id)
        if st is None:
            st = VehicleTrajectoryState(vehicle_id=vehicle_id, marker_id=marker_id)
            self._states[vehicle_id] = st

        st.events = []
        st.needs_replan = False
        warnings: List[str] = []

        fac_pos: Optional[Tuple[float, float]] = getattr(track, "facility_pos", None)
        fhist: List[Tuple[float, float]] = list(getattr(track, "facility_history", ()))
        t_state = str(getattr(track, "track_state", "TRACKED"))
        pose_ok = bool(getattr(track, "pose_reliable", True))
        if fac_pos is None or t_state in ("LOST_TEMP", "LOST"):
            st.active_warnings = []
            return st

        hdg_aoi: Optional[float] = getattr(track, "marker_heading_aoi_deg", None)
        speed_px = float(getattr(track, "speed_px_per_sec", 0.0))
        is_stat = bool(getattr(track, "is_stationary", False))
        stat_dur = float(getattr(track, "stationary_duration_s", 0.0))
        ang_rate = float(getattr(track, "angular_rate_deg_s", 0.0))
        conf = float(getattr(track, "detection_confidence", 0.8))

        # Smoothed multi-step displacement vector over last few AOI samples
        disp_vec = (0.0, 0.0)
        disp_len = 0.0
        if len(fhist) >= 2:
            p0 = fhist[max(0, len(fhist) - 3)]
            p1 = fhist[-1]
            disp_vec = (p1[0] - p0[0], p1[1] - p0[1])
            disp_len = math.hypot(disp_vec[0], disp_vec[1])

        # Determine Forward / Reverse / Stationary independently from track displacement
        if is_stat or disp_len < 4.0:
            st.motion_mode = "STATIONARY"
        elif hdg_aoi is not None:
            move_ang = math.degrees(math.atan2(-disp_vec[1], disp_vec[0]))
            h_dot = math.cos(math.radians(angular_diff_deg(hdg_aoi, move_ang)))
            st.motion_mode = "REVERSE" if h_dot < -0.35 else "FORWARD"
        else:
            st.motion_mode = str(getattr(track, "motion_mode", "FORWARD"))

        near_own_bay = (
            assigned_slot_pos is not None
            and math.hypot(fac_pos[0] - assigned_slot_pos[0], fac_pos[1] - assigned_slot_pos[1])
            <= self.bay_manoeuvre_radius_px
        )

        # 1. Post-verification movement & bay departure check
        if parking_verification_state == "CV_PARKED_VERIFIED":
            anchor = self._verified_anchors.setdefault(vehicle_id, fac_pos)
            shift_px = math.hypot(fac_pos[0] - anchor[0], fac_pos[1] - anchor[1])
            if shift_px > config.PARKING_POST_VERIFY_MOVE_TOL_PX or (
                not is_stat and disp_len >= 8.0 and not inside_assigned_slot
            ):
                warnings.append("POST_VERIFY_MOVEMENT")
                st.events.append(
                    TrajectoryEvent(
                        vehicle_id=vehicle_id,
                        marker_id=marker_id,
                        event_type="POST_VERIFY_MOVEMENT" if inside_assigned_slot else "DEPARTED_BAY",
                        facility_pos=fac_pos,
                        confidence=conf,
                        details=f"Moved {shift_px:.1f}px after CV_PARKED_VERIFIED",
                        timestamp=timestamp,
                    )
                )
        else:
            self._verified_anchors.pop(vehicle_id, None)

        # 2. Reverse manoeuvre recognition vs Wrong-Way movement (active road travel only)
        if st.motion_mode == "REVERSE" and near_own_bay:
            st.reverse_streak += 1
            if st.reverse_streak >= 2:
                st.events.append(
                    TrajectoryEvent(
                        vehicle_id=vehicle_id,
                        marker_id=marker_id,
                        event_type="REVERSE_MANOEUVRE",
                        facility_pos=fac_pos,
                        confidence=conf,
                        details=f"Controlled reverse manoeuvre near bay (disp={disp_len:.1f}px)",
                        timestamp=timestamp,
                    )
                )
        else:
            st.reverse_streak = 0

        # 3. Route Deviation & Wrong-Way against planned PathPlanner trajectory
        if (
            vehicle_state in ("moving", "exiting")
            and len(planned_route_pts) >= 2
            and not is_stat
            and pose_ok
        ):
            dev = point_to_polyline_distance(fac_pos, planned_route_pts)
            st.deviation_px = round(dev, 1)
            if dev > self.route_deviation_px and not near_own_bay:
                st.route_deviation_streak += 1
                if st.route_deviation_streak >= self.deviation_confirm_frames:
                    st.is_deviated = True
                    st.needs_replan = True
                    warnings.append("ROUTE_DEVIATION")
                    st.events.append(
                        TrajectoryEvent(
                            vehicle_id=vehicle_id,
                            marker_id=marker_id,
                            event_type="ROUTE_DEVIATION",
                            facility_pos=fac_pos,
                            confidence=conf,
                            details=f"Off route by {dev:.1f}px (> {self.route_deviation_px:.0f}px)",
                            timestamp=timestamp,
                        )
                    )
            else:
                st.route_deviation_streak = 0
                st.is_deviated = False

            # Wrong-way movement check relative to active route leg vector
            if disp_len >= 6.0 and not (st.motion_mode == "REVERSE" and near_own_bay):
                # Find closest segment on route and check dot product with route vector
                best_seg_idx = 0
                best_d = float("inf")
                for i in range(len(planned_route_pts) - 1):
                    d_i = _point_to_segment_distance(fac_pos, planned_route_pts[i], planned_route_pts[i + 1])
                    if d_i < best_d:
                        best_d = d_i
                        best_seg_idx = i
                rx = planned_route_pts[best_seg_idx + 1][0] - planned_route_pts[best_seg_idx][0]
                ry = planned_route_pts[best_seg_idx + 1][1] - planned_route_pts[best_seg_idx][1]
                rn = math.hypot(rx, ry)
                if rn > 1e-3:
                    dot = (disp_vec[0] / disp_len) * (rx / rn) + (disp_vec[1] / disp_len) * (ry / rn)
                    if dot < self.wrong_way_dot:
                        st.wrong_way_streak += 1
                        if st.wrong_way_streak >= self.wrong_way_confirm_frames:
                            st.is_wrong_way = True
                            warnings.append("WRONG_WAY")
                            st.events.append(
                                TrajectoryEvent(
                                    vehicle_id=vehicle_id,
                                    marker_id=marker_id,
                                    event_type="WRONG_WAY",
                                    facility_pos=fac_pos,
                                    confidence=conf,
                                    details=f"Moving against planned route direction (dot={dot:.2f})",
                                    timestamp=timestamp,
                                )
                            )
                    else:
                        st.wrong_way_streak = 0
                        st.is_wrong_way = False
            else:
                if not near_own_bay:
                    st.wrong_way_streak = 0
                    st.is_wrong_way = False

            # Unexpected turn mid-straightaway (far from planned vertices)
            nearest_vertex_dist = min(
                math.hypot(fac_pos[0] - wp[0], fac_pos[1] - wp[1])
                for wp in planned_route_pts
            )
            if abs(ang_rate) >= 75.0 and speed_px > 12.0 and nearest_vertex_dist > 36.0 and not near_own_bay:
                st.turn_streak += 1
                if st.turn_streak >= 3:
                    warnings.append("UNEXPECTED_TURN")
                    st.events.append(
                        TrajectoryEvent(
                            vehicle_id=vehicle_id,
                            marker_id=marker_id,
                            event_type="UNEXPECTED_TURN",
                            facility_pos=fac_pos,
                            confidence=conf,
                            details=f"Sharp mid-segment yaw rate {ang_rate:.0f}deg/s",
                            timestamp=timestamp,
                        )
                    )
            else:
                st.turn_streak = 0

        # 4. Abnormal stop on active route outside signal/queue/bay
        if (
            vehicle_state in ("moving", "exiting")
            and is_stat
            and stat_dur >= self.abnormal_stop_sec
            and not is_waiting_intentionally
            and not near_own_bay
        ):
            warnings.append("ABNORMAL_STOP")
            st.events.append(
                TrajectoryEvent(
                    vehicle_id=vehicle_id,
                    marker_id=marker_id,
                    event_type="ABNORMAL_STOP",
                    facility_pos=fac_pos,
                    confidence=conf,
                    details=f"Stopped {stat_dur:.1f}s outside bay/signal",
                    timestamp=timestamp,
                )
            )

        st.active_warnings = warnings
        return st
