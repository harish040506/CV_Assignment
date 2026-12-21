"""
ArUco Checkpoint, Junction & Exit Merge Conflict-Zone Intelligence Module (Parts 5 & 8).

Uses Landmark Markers IDs 44-49 (optional physical markers with facility-mapped
coordinates in CentralMarkerRegistry) paired with continuous vehicle trajectories:
  - ID 44: Entrance Checkpoint (directed inward entry vs reverse-entry detection)
  - ID 45: Exit Checkpoint (directed outward departure verification)
  - ID 46: Central Junction traffic monitoring
  - ID 47: West Junction traffic monitoring
  - ID 48: East Junction traffic monitoring
  - ID 49: Exit Merge Zone advisory monitoring & ExitQueueManager cross-check

Advisory-only safety rule:
  ArUco landmark/checkpoint observations enrich spatial awareness and congestion
  estimates, but NEVER override ExitQueueManager reservations or bypass collision checks.
"""

from dataclasses import dataclass, field
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.vehicle_marker_manager import (
    CentralMarkerRegistry,
    is_valid_vehicle_id,
)

# Explicit dual-layer exit verification states (never merged ambiguously)
STATE_EXIT_REQUESTED = "EXIT_REQUESTED"
STATE_EXIT_QUEUED = "EXIT_QUEUED"
STATE_EXIT_APPROACHING = "EXIT_APPROACHING"
STATE_EXIT_CONFLICT_ZONE_ENTERED = "EXIT_CONFLICT_ZONE_ENTERED"
STATE_SIMULATED_EXIT_COMPLETED = "SIMULATED_EXIT_COMPLETED"
STATE_PHYSICALLY_EXIT_VERIFIED = "PHYSICALLY_EXIT_VERIFIED"


@dataclass
class CheckpointEvent:
    """Directed crossing event at Entrance (44) or Exit (45) checkpoint."""

    checkpoint_id: int
    checkpoint_name: str
    event_type: str        # "ENTRY_CHECKPOINT", "REVERSE_ENTRY", "EXIT_CHECKPOINT", "REVERSE_EXIT"
    vehicle_id: int
    marker_id: int
    direction_dot: float
    prev_pos: Tuple[float, float]
    curr_pos: Tuple[float, float]
    confidence: float
    timestamp: float
    source: str = "LIVE_CAMERA"


@dataclass
class LandmarkObservation:
    """Detected physical status of an optional landmark marker (44-49)."""

    marker_id: int
    landmark_name: str
    category: str
    expected_pos: Optional[Tuple[float, float]]
    observed_cam_pos: Optional[Tuple[float, float]] = None
    observed_aoi_pos: Optional[Tuple[float, float]] = None
    quality: float = 0.0
    detected_in_frame: bool = False


class CheckpointMonitor:
    """
    Validates vehicle crossings across Entrance (ID 44) and Exit (ID 45) checkpoints
    using temporal position history + movement direction, preventing duplicates.
    """

    def __init__(
        self,
        entrance_pos: Tuple[float, float] = config.ENTRANCE_POS,
        entrance_dir: Tuple[float, float] = (1.0, 0.0),
        exit_pos: Tuple[float, float] = config.EXIT_POS,
        exit_dir: Tuple[float, float] = (1.0, 0.0),
        checkpoint_radius_px: float = config.CHECKPOINT_RADIUS_PX,
        min_direction_dot: float = config.CHECKPOINT_MIN_DIRECTION_DOT,
    ) -> None:
        self.entrance_pos = (float(entrance_pos[0]), float(entrance_pos[1]))
        self.entrance_dir = self._unit(entrance_dir)
        self.exit_pos = (float(exit_pos[0]), float(exit_pos[1]))
        self.exit_dir = self._unit(exit_dir)
        self.checkpoint_radius_px = float(checkpoint_radius_px)
        self.min_direction_dot = float(min_direction_dot)

        self._prev_positions: Dict[int, Tuple[float, float]] = {}
        self._entered_vehicles: Set[int] = set()
        self._exited_vehicles: Set[int] = set()
        self.events: List[CheckpointEvent] = []
        self.entrance_cross_count: int = 0
        self.exit_cross_count: int = 0

    @staticmethod
    def _unit(vec: Tuple[float, float]) -> Tuple[float, float]:
        n = math.hypot(float(vec[0]), float(vec[1]))
        if n <= 1e-6:
            return (1.0, 0.0)
        return (float(vec[0]) / n, float(vec[1]) / n)

    def reset(self) -> None:
        self._prev_positions.clear()
        self._entered_vehicles.clear()
        self._exited_vehicles.clear()
        self.events.clear()
        self.entrance_cross_count = 0
        self.exit_cross_count = 0

    def release_vehicle(self, vehicle_id: int) -> None:
        """Allow a re-entering vehicle in a future trip after full exit."""
        vid = int(vehicle_id)
        self._prev_positions.pop(vid, None)
        self._entered_vehicles.discard(vid)
        self._exited_vehicles.discard(vid)

    def evaluate_tracks(
        self,
        observations: Sequence[Tuple[int, int, Tuple[float, float], List[Tuple[float, float]], float]],
        timestamp: float = 0.0,
        entrance_pos_override: Optional[Tuple[float, float]] = None,
        exit_pos_override: Optional[Tuple[float, float]] = None,
        source: str = "LIVE_CAMERA",
    ) -> List[CheckpointEvent]:
        """
        Inspect temporal position transitions for directed Entrance (ID 44) & Exit (ID 45) crossings.

        `observations`: sequence of (vehicle_id, marker_id, curr_pos, history_pts, confidence).
        A marker appearing on only 1 static frame never fires a checkpoint crossing.
        """
        ent_pt = entrance_pos_override or self.entrance_pos
        ext_pt = exit_pos_override or self.exit_pos
        emitted: List[CheckpointEvent] = []

        for vid, mid, curr_pos, hist, conf in observations:
            if not is_valid_vehicle_id(mid):
                continue
            prev_pos = self._prev_positions.get(vid)
            if prev_pos is None and len(hist) >= 2:
                prev_pos = hist[-2]
            self._prev_positions[vid] = curr_pos

            # Require temporal history with net displacement >= 6px
            if prev_pos is None:
                continue
            anchor_prev = hist[max(0, len(hist) - 3)] if len(hist) >= 2 else prev_pos
            dx = curr_pos[0] - anchor_prev[0]
            dy = curr_pos[1] - anchor_prev[1]
            disp = math.hypot(dx, dy)
            if disp < 6.0:
                continue
            ux, uy = dx / disp, dy / disp

            # Check Entrance Gate (ID 44)
            dist_ent = math.hypot(curr_pos[0] - ent_pt[0], curr_pos[1] - ent_pt[1])
            prev_dist_ent = math.hypot(anchor_prev[0] - ent_pt[0], anchor_prev[1] - ent_pt[1])
            if dist_ent <= self.checkpoint_radius_px or prev_dist_ent <= self.checkpoint_radius_px:
                dot_ent = ux * self.entrance_dir[0] + uy * self.entrance_dir[1]
                if vid not in self._entered_vehicles and abs(dot_ent) >= self.min_direction_dot:
                    ev_type = "ENTRY_CHECKPOINT" if dot_ent >= self.min_direction_dot else "REVERSE_ENTRY"
                    if ev_type == "ENTRY_CHECKPOINT":
                        self._entered_vehicles.add(vid)
                        self.entrance_cross_count += 1
                    ev = CheckpointEvent(
                        checkpoint_id=config.LANDMARK_ENTRANCE_ID,
                        checkpoint_name="Entrance Checkpoint",
                        event_type=ev_type,
                        vehicle_id=vid,
                        marker_id=mid,
                        direction_dot=round(dot_ent, 3),
                        prev_pos=anchor_prev,
                        curr_pos=curr_pos,
                        confidence=round(float(conf), 3),
                        timestamp=float(timestamp),
                        source=source,
                    )
                    self.events.append(ev)
                    emitted.append(ev)

            # Check Exit Gate (ID 45)
            dist_ext = math.hypot(curr_pos[0] - ext_pt[0], curr_pos[1] - ext_pt[1])
            prev_dist_ext = math.hypot(anchor_prev[0] - ext_pt[0], anchor_prev[1] - ext_pt[1])
            if dist_ext <= self.checkpoint_radius_px or prev_dist_ext <= self.checkpoint_radius_px:
                dot_ext = ux * self.exit_dir[0] + uy * self.exit_dir[1]
                if vid not in self._exited_vehicles and abs(dot_ext) >= self.min_direction_dot:
                    ev_type = "EXIT_CHECKPOINT" if dot_ext >= self.min_direction_dot else "REVERSE_EXIT"
                    if ev_type == "EXIT_CHECKPOINT":
                        self._exited_vehicles.add(vid)
                        self.exit_cross_count += 1
                    ev = CheckpointEvent(
                        checkpoint_id=config.LANDMARK_EXIT_ID,
                        checkpoint_name="Exit Checkpoint",
                        event_type=ev_type,
                        vehicle_id=vid,
                        marker_id=mid,
                        direction_dot=round(dot_ext, 3),
                        prev_pos=anchor_prev,
                        curr_pos=curr_pos,
                        confidence=round(float(conf), 3),
                        timestamp=float(timestamp),
                        source=source,
                    )
                    self.events.append(ev)
                    emitted.append(ev)

        self.events = self.events[-100:]
        return emitted


@dataclass
class JunctionStatus:
    """Live traffic metrics for a monitored junction or conflict zone (46-49)."""

    landmark_id: int
    name: str
    pos: Tuple[float, float]
    radius_px: float
    enabled: bool = True
    approaching_vids: List[int] = field(default_factory=list)
    inside_vids: List[int] = field(default_factory=list)
    prolonged_stop_vids: List[int] = field(default_factory=list)
    competing_pairs: List[Tuple[int, int]] = field(default_factory=list)
    occupancy_count: int = 0
    avg_speed_px: float = 0.0
    congestion_factor: float = 0.0
    turning_events: int = 0
    linked_segments: List[str] = field(default_factory=list)
    unauthorized_occupants: List[int] = field(default_factory=list)


class JunctionAndConflictMonitor:
    """
    Monitors landmarks 46 (Central), 47 (West), 48 (East), and 49 (Exit Merge Zone)
    for junction congestion, competing vectors, prolonged waits, and merge-zone safety.
    """

    def __init__(
        self,
        registry: Optional[CentralMarkerRegistry] = None,
        segment_geometries: Optional[Dict[str, List[Tuple[Tuple[int, int], Tuple[int, int]]]]] = None,
        prolonged_stop_s: float = config.PROLONGED_JUNCTION_STOP_SEC,
    ) -> None:
        self.registry = registry or CentralMarkerRegistry()
        self.segment_geometries = segment_geometries or {}
        self.prolonged_stop_s = float(prolonged_stop_s)
        self.junctions: Dict[int, JunctionStatus] = {}
        self.landmark_observations: Dict[int, LandmarkObservation] = {}
        self.merge_alerts: List[str] = []
        self._inside_since: Dict[Tuple[int, int], float] = {}  # (junc_id, vid) -> ts
        self._prev_inside: Dict[int, Set[int]] = {}
        self._prev_headings: Dict[Tuple[int, int], float] = {}
        self.rebuild_from_registry()

    def rebuild_from_registry(
        self,
        segment_geometries: Optional[Dict[str, List[Tuple[Tuple[int, int], Tuple[int, int]]]]] = None,
    ) -> None:
        if segment_geometries is not None:
            self.segment_geometries = segment_geometries
        self.junctions.clear()
        for lid in (
            config.LANDMARK_CENTRAL_JUNC_ID,
            config.LANDMARK_WEST_JUNC_ID,
            config.LANDMARK_EAST_JUNC_ID,
            config.LANDMARK_EXIT_MERGE_ID,
        ):
            spec = self.registry.get_spec(lid)
            pos = spec.expected_facility_pos or (0.0, 0.0)
            rad = spec.radius_px or config.JUNCTION_MONITOR_RADIUS_PX
            linked = self._find_nearby_segments(pos, rad + 40.0) if spec.enabled else []
            self.junctions[lid] = JunctionStatus(
                landmark_id=lid,
                name=spec.landmark_name,
                pos=pos,
                radius_px=rad,
                enabled=bool(spec.enabled and spec.expected_facility_pos is not None),
                linked_segments=linked,
            )

    def _find_nearby_segments(self, pt: Tuple[float, float], thresh_px: float) -> List[str]:
        segs: List[str] = []
        px, py = pt
        for sid, lines in self.segment_geometries.items():
            for (x1, y1), (x2, y2) in lines:
                vx, vy = x2 - x1, y2 - y1
                denom = vx * vx + vy * vy
                if denom <= 1e-6:
                    d = math.hypot(px - x1, py - y1)
                else:
                    t = max(0.0, min(1.0, ((px - x1) * vx + (py - y1) * vy) / denom))
                    d = math.hypot(px - (x1 + t * vx), py - (y1 + t * vy))
                if d <= thresh_px:
                    segs.append(sid)
                    break
        return segs

    def reset(self) -> None:
        self._inside_since.clear()
        self._prev_inside.clear()
        self._prev_headings.clear()
        self.merge_alerts.clear()
        self.landmark_observations.clear()
        self.rebuild_from_registry()

    def update_landmark_detections(
        self,
        infra_detections: Dict[int, object],
        spatial_mapper: Optional[object] = None,
    ) -> Dict[int, LandmarkObservation]:
        """Record detected physical AOI reference & landmark markers (never as vehicles)."""
        has_homog = bool(
            spatial_mapper is not None and getattr(spatial_mapper, "has_valid_homography", False)
        )
        obs: Dict[int, LandmarkObservation] = {}
        for mid in list(config.REFERENCE_MARKER_IDS) + list(config.LANDMARK_MARKER_IDS):
            spec = self.registry.get_spec(mid)
            det = infra_detections.get(mid)
            if det is not None:
                c_cam = tuple(float(v) for v in getattr(det, "center"))
                c_aoi = (
                    spatial_mapper.camera_to_facility(c_cam, require_inside=False)  # type: ignore[attr-defined]
                    if has_homog and spatial_mapper is not None
                    else None
                )
                stab = float(getattr(det, "stability", 0.0))
                obs[mid] = LandmarkObservation(
                    marker_id=mid,
                    landmark_name=spec.landmark_name,
                    category=spec.category,
                    expected_pos=spec.expected_facility_pos,
                    observed_cam_pos=c_cam,
                    observed_aoi_pos=c_aoi,
                    quality=round(stab, 3),
                    detected_in_frame=True,
                )
            elif spec.enabled and spec.expected_facility_pos is not None:
                obs[mid] = LandmarkObservation(
                    marker_id=mid,
                    landmark_name=spec.landmark_name,
                    category=spec.category,
                    expected_pos=spec.expected_facility_pos,
                    detected_in_frame=False,
                )
        self.landmark_observations = obs
        return obs

    def update_traffic(
        self,
        vehicle_states: Sequence[Tuple[int, Tuple[float, float], float, float, bool]],
        timestamp: float = 0.0,
        reserved_exit_vehicle_id: Optional[int] = None,
    ) -> Tuple[Dict[int, JunctionStatus], Dict[str, float]]:
        """
        Update junction occupancy, competing trajectories, prolonged waits,
        merge-zone advisory cross-checks, and per-segment congestion loads.

        `vehicle_states`: sequence of (vid, pos_aoi, heading_deg, speed_px, is_stationary).
        """
        self.merge_alerts = []
        extra_segment_loads: Dict[str, float] = {}

        for lid, junc in self.junctions.items():
            if not junc.enabled:
                continue
            jx, jy = junc.pos
            rad = junc.radius_px
            app_rad = rad + 55.0

            inside: List[Tuple[int, Tuple[float, float], float, float, bool]] = []
            approaching: List[int] = []
            prolonged: List[int] = []

            prev_set = self._prev_inside.get(lid, set())
            now_inside_set: Set[int] = set()

            for vid, pos, hdg, spd, is_stat in vehicle_states:
                d = math.hypot(pos[0] - jx, pos[1] - jy)
                if d <= rad:
                    inside.append((vid, pos, hdg, spd, is_stat))
                    now_inside_set.add(vid)
                    key = (lid, vid)
                    if is_stat or spd <= 6.0:
                        since = self._inside_since.setdefault(key, timestamp)
                        if (timestamp - since) >= self.prolonged_stop_s:
                            prolonged.append(vid)
                    else:
                        self._inside_since.pop(key, None)

                    prev_h = self._prev_headings.get(key)
                    if prev_h is not None:
                        dh = abs(((hdg - prev_h + 180.0) % 360.0) - 180.0)
                        if dh >= 35.0:
                            junc.turning_events += 1
                    self._prev_headings[key] = hdg
                else:
                    self._inside_since.pop((lid, vid), None)
                    self._prev_headings.pop((lid, vid), None)
                    if d <= app_rad:
                        ux, uy = (jx - pos[0]) / max(1e-3, d), (jy - pos[1]) / max(1e-3, d)
                        h_rad = math.radians(hdg)
                        if (math.cos(h_rad) * ux + (-math.sin(h_rad)) * uy) >= 0.3:
                            approaching.append(vid)

            self._prev_inside[lid] = now_inside_set
            junc.inside_vids = [item[0] for item in inside]
            junc.approaching_vids = approaching
            junc.prolonged_stop_vids = prolonged
            junc.occupancy_count = len(inside)
            junc.avg_speed_px = (
                sum(item[3] for item in inside) / len(inside) if inside else 0.0
            )

            # Identify competing crossing pairs inside or approaching the junction
            comp_pairs: List[Tuple[int, int]] = []
            for i in range(len(inside)):
                for j in range(i + 1, len(inside)):
                    id1, _, h1, _, _ = inside[i]
                    id2, _, h2, _, _ = inside[j]
                    diff = abs(((h1 - h2 + 180.0) % 360.0) - 180.0)
                    if 35.0 <= diff <= 145.0:
                        comp_pairs.append((id1, id2))
            junc.competing_pairs = comp_pairs

            cong = min(
                1.0,
                0.35 * len(inside) + 0.15 * len(approaching) + 0.25 * len(prolonged) + 0.25 * len(comp_pairs),
            )
            junc.congestion_factor = round(cong, 3)

            if cong > 0.0 and (prolonged or comp_pairs or len(inside) >= 2):
                for seg_id in junc.linked_segments:
                    extra_segment_loads[seg_id] = max(
                        extra_segment_loads.get(seg_id, 0.0), cong * 1.5
                    )

            # Exit Merge Zone (ID 49) cross-check against authoritative ExitQueueManager
            junc.unauthorized_occupants = []
            if lid == config.LANDMARK_EXIT_MERGE_ID:
                for vid in junc.inside_vids:
                    if reserved_exit_vehicle_id is None or vid != reserved_exit_vehicle_id:
                        junc.unauthorized_occupants.append(vid)
                        self.merge_alerts.append(
                            f"MERGE ALERT (ID 49): V{vid:02d} in Exit Merge without reservation "
                            f"(holder={reserved_exit_vehicle_id})"
                        )

        return self.junctions, extra_segment_loads
