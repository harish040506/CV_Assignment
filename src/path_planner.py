"""
Congestion-Aware Graph Path Planning & Multi-Factor Slot Scoring Module.

Models the 2D parking facility road network as a NetworkX graph, computes
shortest paths considering distance, traffic congestion, road capacity,
turning complexity, and road blockages, and provides normalized multi-factor
slot cost evaluation.
"""

from dataclasses import dataclass, field
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

ROUTING_MODE_SHORTEST = "shortest_distance"
ROUTING_MODE_CONGESTION = "congestion_aware"
ROUTING_MODE_SAFEST = "safest"
ALL_ROUTING_MODES: Tuple[str, ...] = (
    ROUTING_MODE_CONGESTION,
    ROUTING_MODE_SHORTEST,
    ROUTING_MODE_SAFEST,
)

# Logical road segments mapped to their visual centerline geometry on the 2D map
ROAD_SEGMENT_GEOMETRY: Dict[str, List[Tuple[Tuple[int, int], Tuple[int, int]]]] = {
    "West-Lower": [((86, 566), (86, 366))],
    "West-Upper": [((86, 366), (86, 166))],
    "North-West": [((86, 166), (380, 166))],
    "North-East": [((380, 166), (766, 166))],
    "Middle-West": [((86, 366), (380, 366))],
    "Middle-East": [((380, 366), (766, 366))],
    "South-Lane": [((86, 566), (766, 566))],
    "East-Upper": [((766, 166), (766, 366))],
    "East-Lower": [((766, 366), (766, 566))],
}

ROAD_SEGMENT_ORDER: List[str] = list(ROAD_SEGMENT_GEOMETRY.keys())
CONTROLLED_NODES: Set[str] = {"W_S", "W_M", "E_S", "E_M"}


@dataclass
class RoutePlan:
    """Result of a NetworkX shortest-path query with validation diagnostics."""

    node_path: List[str]
    waypoints: List[Tuple[float, float]]
    segment_ids: List[Optional[str]]
    raw_distance: float
    weighted_cost: float
    turn_count: int = 0
    estimated_travel_time_s: float = 0.0
    route_congestion_pct: int = 0
    source_node: str = ""
    target_node: str = ""
    edge_count: int = 0
    routing_mode: str = ROUTING_MODE_CONGESTION
    is_valid: bool = True
    validation_errors: List[str] = field(default_factory=list)
    diagnostic_message: str = ""

    @property
    def congestion_penalty(self) -> float:
        if self.routing_mode == ROUTING_MODE_SHORTEST:
            return 0.0
        return max(0.0, self.weighted_cost - self.raw_distance)


@dataclass
class RouteDiagnostic:
    """Snapshot of the most recent route query & validation outcome."""

    source_node: str
    target_node: str
    routing_mode: str
    edge_count: int
    raw_distance: float
    weighted_cost: float
    is_valid: bool
    message: str
    node_path: List[str] = field(default_factory=list)
    blocked_segments: List[str] = field(default_factory=list)


def _segment_intersects_obb(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    cx: float,
    cy: float,
    angle_deg: float,
    length_px: float,
    width_px: float,
    shrink_px: float = 6.0,
) -> bool:
    """Check whether segment (p1->p2) cuts deeply through an oriented obstacle box."""
    hl = max(2.0, 0.5 * float(length_px) - shrink_px)
    hw = max(2.0, 0.5 * float(width_px) - shrink_px)
    rad = math.radians(float(angle_deg))
    ux, uy = math.cos(rad), -math.sin(rad)
    vx, vy = -uy, ux

    def _to_local(pt: Tuple[float, float]) -> Tuple[float, float]:
        rx, ry = pt[0] - cx, pt[1] - cy
        return (rx * ux + ry * uy, rx * vx + ry * vy)

    a = _to_local(p1)
    b = _to_local(p2)
    dx, dy = b[0] - a[0], b[1] - a[1]
    t0, t1 = 0.0, 1.0
    for p, q in [(-dx, a[0] + hl), (dx, hl - a[0]), (-dy, a[1] + hw), (dy, hw - a[1])]:
        if abs(p) <= 1e-9:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


@dataclass
class SlotEvaluation:
    """Normalized 5-factor multi-criteria evaluation for a candidate slot."""

    slot_id: str
    plan: RoutePlan
    distance_px: float
    travel_time_s: float
    congestion_cost: float
    turn_count: int
    accessibility_penalty: float
    combined_score: float


def _count_turns(points: List[Tuple[float, float]]) -> int:
    """Count orthogonal/direction turns (>= 35 deg) along a coordinate path."""
    if len(points) < 3:
        return 0
    turns = 0
    for i in range(len(points) - 2):
        dx1, dy1 = points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1]
        dx2, dy2 = points[i + 2][0] - points[i + 1][0], points[i + 2][1] - points[i + 1][1]
        n1, n2 = math.hypot(dx1, dy1), math.hypot(dx2, dy2)
        if n1 < 1e-3 or n2 < 1e-3:
            continue
        cos_a = max(-1.0, min(1.0, (dx1 * dx2 + dy1 * dy2) / (n1 * n2)))
        if math.degrees(math.acos(cos_a)) >= 35.0:
            turns += 1
    return turns


def _normalize_values(values: List[float]) -> List[float]:
    """Min-max normalize a list of floats to [0.0, 1.0]."""
    if not values:
        return []
    lo, hi = min(values), max(values)
    span = hi - lo
    if span <= 1e-9:
        return [0.0 for _ in values]
    return [(v - lo) / span for v in values]


class PathPlanner:
    """NetworkX road-network planner with dynamic congestion & blockage routing."""

    def __init__(
        self,
        custom_graph: Optional[nx.Graph] = None,
        segment_geometries: Optional[Dict[str, List[Tuple[Tuple[int, int], Tuple[int, int]]]]] = None,
        controlled_nodes: Optional[Set[str]] = None,
        entrance_node: str = "ENTRANCE",
        exit_node: str = "EXIT",
        segment_capacity: float = config.SEGMENT_CAPACITY,
        vehicle_speed: float = config.VEHICLE_SPEED_PX_PER_SEC,
        slot_meta: Optional[Dict[str, Tuple[int, int, float]]] = None,
        blocked_defaults: Optional[Set[str]] = None,
    ) -> None:
        self._is_custom = custom_graph is not None
        self.segment_geometries: Dict[str, List[Tuple[Tuple[int, int], Tuple[int, int]]]] = (
            dict(segment_geometries) if segment_geometries is not None else dict(ROAD_SEGMENT_GEOMETRY)
        )
        self.controlled_nodes: Set[str] = (
            set(controlled_nodes) if controlled_nodes is not None else set(CONTROLLED_NODES)
        )
        self.entrance_node = entrance_node
        self.exit_node = exit_node
        self.segment_capacity = max(0.5, float(segment_capacity))
        self.vehicle_speed = max(1.0, float(vehicle_speed))
        self.slot_meta = slot_meta

        self.segment_loads: Dict[str, float] = {seg: 0.0 for seg in self.segment_geometries}
        self.segment_congestion: Dict[str, float] = {seg: 0.0 for seg in self.segment_geometries}
        self.blocked_segments: Set[str] = set(blocked_defaults or ())
        self.static_obstacles: List[Tuple[str, float, float, float, float, float]] = []
        self.last_route_diagnostics: Optional[RouteDiagnostic] = None

        if custom_graph is not None:
            self.graph: nx.Graph = custom_graph
            self._ensure_graph_geometry()
            # Compute normalization scales matching custom facility size cleanly
            xs = [float(data["pos"][0]) for _, data in self.graph.nodes(data=True) if "pos" in data]
            ys = [float(data["pos"][1]) for _, data in self.graph.nodes(data=True) if "pos" in data]
            span = math.hypot((max(xs) - min(xs)) if xs else 1000.0, (max(ys) - min(ys)) if ys else 600.0)
            self._dist_scale = max(1000.0, span * 1.1)
            self._time_scale = max(12.0, self._dist_scale / max(1.0, self.vehicle_speed) * 1.5)
            self._cong_scale = max(400.0, self._dist_scale * 0.45)
        else:
            self.graph = nx.Graph()
            self._build_facility_graph()
            self._ensure_graph_geometry()
            self._dist_scale = 1000.0
            self._time_scale = 12.0
            self._cong_scale = 400.0

    def _add_node(self, node_id: str, pos: Tuple[float, float], node_type: str = "road") -> None:
        self.graph.add_node(node_id, pos=pos, node_type=node_type)

    def _add_road_edge(self, u: str, v: str, segment_id: Optional[str]) -> None:
        p1 = self.graph.nodes[u]["pos"]
        p2 = self.graph.nodes[v]["pos"]
        dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        self.graph.add_edge(u, v, distance=dist, segment_id=segment_id)

    def _ensure_graph_geometry(self) -> None:
        """Validate node metadata & guarantee positive geometric Euclidean edge distances."""
        for nid, data in self.graph.nodes(data=True):
            if "node_type" not in data:
                if nid == self.entrance_node:
                    data["node_type"] = "entry"
                elif nid == self.exit_node:
                    data["node_type"] = "exit"
                elif (
                    (nid.startswith("P") and nid[1:].isdigit())
                    or (nid.startswith("A") and nid[1:].isdigit())
                    or (self.slot_meta and nid in self.slot_meta)
                ):
                    data["node_type"] = "parking_space"
                elif nid in self.controlled_nodes:
                    data["node_type"] = "intersection"
                else:
                    data["node_type"] = "road"

        for u, v, data in self.graph.edges(data=True):
            p1 = self.graph.nodes[u].get("pos")
            p2 = self.graph.nodes[v].get("pos")
            if p1 is not None and p2 is not None:
                eu = math.hypot(float(p2[0]) - float(p1[0]), float(p2[1]) - float(p1[1]))
                cur = float(data.get("distance", 0.0) or 0.0)
                if cur <= 1e-6:
                    data["distance"] = max(1e-3, eu)

    def _build_facility_graph(self) -> None:
        self._add_node("ENTRANCE", config.ENTRANCE_POS, "entry")
        self._add_node("EXIT", config.EXIT_POS, "exit")

        self._add_node("W_S", (86.0, 566.0), "intersection")
        self._add_node("W_M", (86.0, 366.0), "intersection")
        self._add_node("W_N", (86.0, 166.0), "road")

        self._add_node("E_S", (766.0, 566.0), "intersection")
        self._add_node("E_M", (766.0, 366.0), "intersection")
        self._add_node("E_N", (766.0, 166.0), "road")

        self._add_node("S_MID", (426.0, 566.0), "road")

        slot_x_start = 192.0
        slot_step_x = 94.0
        for idx in range(6):
            bx = slot_x_start + idx * slot_step_x
            n_junc = f"N_{idx + 1}"
            m_junc = f"M_{idx + 1}"
            self._add_node(n_junc, (bx, 166.0), "slot_access")
            self._add_node(m_junc, (bx, 366.0), "slot_access")

            p_north = f"P{idx + 1}"
            p_mid = f"P{idx + 7}"
            self._add_node(p_north, (bx, 266.0), "parking_space")
            self._add_node(p_mid, (bx, 466.0), "parking_space")

            self._add_road_edge(n_junc, p_north, segment_id=None)
            self._add_road_edge(m_junc, p_mid, segment_id=None)

        # Gate aprons stay open so South-Lane detours remain connected
        self._add_road_edge("ENTRANCE", "W_S", segment_id=None)
        self._add_road_edge("E_S", "EXIT", segment_id=None)

        # Perimeter roads
        self._add_road_edge("W_S", "W_M", "West-Lower")
        self._add_road_edge("W_M", "W_N", "West-Upper")
        self._add_road_edge("E_N", "E_M", "East-Upper")
        self._add_road_edge("E_M", "E_S", "East-Lower")

        # South connecting lane
        self._add_road_edge("W_S", "S_MID", "South-Lane")
        self._add_road_edge("S_MID", "E_S", "South-Lane")

        # North Aisle (West & East halves)
        self._add_road_edge("W_N", "N_1", "North-West")
        self._add_road_edge("N_1", "N_2", "North-West")
        self._add_road_edge("N_2", "N_3", "North-West")
        self._add_road_edge("N_3", "N_4", "North-East")
        self._add_road_edge("N_4", "N_5", "North-East")
        self._add_road_edge("N_5", "N_6", "North-East")
        self._add_road_edge("N_6", "E_N", "North-East")

        # Middle Aisle (West & East halves)
        self._add_road_edge("W_M", "M_1", "Middle-West")
        self._add_road_edge("M_1", "M_2", "Middle-West")
        self._add_road_edge("M_2", "M_3", "Middle-West")
        self._add_road_edge("M_3", "M_4", "Middle-East")
        self._add_road_edge("M_4", "M_5", "Middle-East")
        self._add_road_edge("M_5", "M_6", "Middle-East")
        self._add_road_edge("M_6", "E_M", "Middle-East")

    def get_node_pos(self, node_id: str) -> Tuple[float, float]:
        return self.graph.nodes[node_id]["pos"]

    def block_segment(self, segment_id: str) -> None:
        if segment_id in self.segment_geometries:
            self.blocked_segments.add(segment_id)

    def unblock_segment(self, segment_id: str) -> None:
        self.blocked_segments.discard(segment_id)

    def toggle_segment_block(self, segment_id: str) -> bool:
        if segment_id in self.blocked_segments:
            self.blocked_segments.remove(segment_id)
            return False
        if segment_id in self.segment_geometries:
            self.blocked_segments.add(segment_id)
            return True
        return False

    def clear_blocked_segments(self) -> None:
        self.blocked_segments.clear()

    def is_segment_blocked(self, segment_id: str) -> bool:
        return segment_id in self.blocked_segments

    def update_segment_loads(self, segment_loads: Dict[str, float]) -> None:
        for seg_id in self.segment_geometries:
            load = max(0.0, float(segment_loads.get(seg_id, 0.0)))
            self.segment_loads[seg_id] = load
            self.segment_congestion[seg_id] = min(1.0, load / self.segment_capacity)

    def set_static_obstacles(
        self,
        obstacles: Sequence[Tuple[str, float, float, float, float, float]],
    ) -> None:
        """Register oriented physical obstacle boxes (obs_id, cx, cy, angle_deg, len, wid)."""
        self.static_obstacles = list(obstacles)

    def _resolve_routing_mode(
        self,
        ignore_congestion: bool = False,
        routing_mode: Optional[str] = None,
    ) -> str:
        if routing_mode in ALL_ROUTING_MODES:
            return str(routing_mode)
        if ignore_congestion:
            return ROUTING_MODE_SHORTEST
        return ROUTING_MODE_CONGESTION

    def _edge_hits_static_obstacle(
        self,
        u: str,
        v: str,
        allow_endpoints: Set[str],
    ) -> bool:
        if not self.static_obstacles:
            return False
        p1 = self.graph.nodes[u].get("pos")
        p2 = self.graph.nodes[v].get("pos")
        if p1 is None or p2 is None:
            return False
        u_bay = self.graph.nodes[u].get("node_type") == "parking_space"
        v_bay = self.graph.nodes[v].get("node_type") == "parking_space"
        for obs_id, ox, oy, o_ang, o_len, o_wid in self.static_obstacles:
            if obs_id in allow_endpoints and (u == obs_id or v == obs_id):
                continue
            # Bay-access spurs only check non-bay road obstacles
            if (u_bay or v_bay) and (obs_id == u or obs_id == v):
                continue
            if _segment_intersects_obb(p1, p2, ox, oy, o_ang, o_len, o_wid, shrink_px=8.0):
                return True
        return False

    def _active_graph(
        self,
        allow_endpoints: Optional[Set[str]] = None,
        forbid_parking_shortcuts: bool = True,
    ) -> nx.Graph:
        allowed = set(allow_endpoints or ())

        def _edge_ok(u: str, v: str) -> bool:
            seg_id = self.graph[u][v].get("segment_id")
            if seg_id in self.blocked_segments:
                return False
            if forbid_parking_shortcuts:
                if u not in allowed and self.graph.nodes[u].get("node_type") == "parking_space":
                    return False
                if v not in allowed and self.graph.nodes[v].get("node_type") == "parking_space":
                    return False
            if self._edge_hits_static_obstacle(u, v, allowed):
                return False
            return True

        return nx.subgraph_view(self.graph, filter_edge=_edge_ok)

    def _edge_weight_for_mode(
        self,
        u: str,
        v: str,
        attrs: Dict,
        routing_mode: str,
    ) -> float:
        base_dist = float(attrs.get("distance", 0.0) or 0.0)
        if base_dist <= 1e-6:
            p1, p2 = self.graph.nodes[u]["pos"], self.graph.nodes[v]["pos"]
            base_dist = max(1e-3, math.hypot(p2[0] - p1[0], p2[1] - p1[1]))

        if routing_mode == ROUTING_MODE_SHORTEST:
            return base_dist

        seg_id = attrs.get("segment_id")
        congestion = self.segment_congestion.get(seg_id, 0.0) if seg_id is not None else 0.0

        if routing_mode == ROUTING_MODE_SAFEST:
            risk = 0.60 * config.CONGESTION_WEIGHT_ALPHA * congestion
            if u in self.controlled_nodes or v in self.controlled_nodes:
                risk += 0.35
            # Penalize corridors running close to occupied static obstacles
            p1, p2 = self.graph.nodes[u].get("pos"), self.graph.nodes[v].get("pos")
            if p1 is not None and p2 is not None and self.static_obstacles and seg_id is not None:
                mx, my = 0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])
                prox = sum(
                    1
                    for _, ox, oy, _, _, o_wid in self.static_obstacles
                    if math.hypot(mx - ox, my - oy) <= max(70.0, o_wid * 1.8)
                )
                risk += min(0.75, prox * 0.25)
            return base_dist * (1.0 + risk)

        # ROUTING_MODE_CONGESTION (default intelligent mode)
        if seg_id is None:
            return base_dist
        return base_dist * (1.0 + config.CONGESTION_WEIGHT_ALPHA * congestion)

    def _edge_weight(self, u: str, v: str, attrs: Dict) -> float:
        return self._edge_weight_for_mode(u, v, attrs, ROUTING_MODE_CONGESTION)

    def snap_point_to_road(
        self,
        pos: Tuple[float, float],
        target_node: Optional[str] = None,
        prefer_reachable: bool = True,
        allow_parking_nodes: bool = False,
        max_snap_distance_px: Optional[float] = None,
    ) -> Tuple[str, float]:
        """
        Snap an arbitrary 2D facility coordinate to the nearest valid, accessible road node.

        Avoids snapping onto bay interiors (`parking_space`) unless explicitly permitted,
        avoids obstacle-crossing connectors, and ensures reachability to `target_node`
        on the currently unblocked active graph when `prefer_reachable=True`.
        """
        px, py = float(pos[0]), float(pos[1])
        allowed = {target_node} if target_node else set()
        active = self._active_graph(allow_endpoints=allowed, forbid_parking_shortcuts=True)

        candidates: List[Tuple[float, str]] = []
        for nid, data in self.graph.nodes(data=True):
            npos = data.get("pos")
            if npos is None:
                continue
            ntype = str(data.get("node_type", "road"))
            if not allow_parking_nodes and ntype == "parking_space":
                continue
            # Require at least one usable road edge in the active graph
            has_edges = (
                active.degree(nid) > 0
                if not active.is_directed()
                else (active.out_degree(nid) > 0 or active.in_degree(nid) > 0)
            )
            if not has_edges:
                continue
            if prefer_reachable and target_node and target_node in active and nid != target_node:
                if not nx.has_path(active, nid, target_node):
                    continue
            d = math.hypot(float(npos[0]) - px, float(npos[1]) - py)
            if max_snap_distance_px is not None and d > max_snap_distance_px:
                continue
            blocked_connector = False
            for obs_id, ox, oy, o_ang, o_len, o_wid in self.static_obstacles:
                if obs_id == nid:
                    continue
                if _segment_intersects_obb((px, py), npos, ox, oy, o_ang, o_len, o_wid, shrink_px=8.0):
                    blocked_connector = True
                    break
            if blocked_connector:
                continue
            candidates.append((d, nid))

        if not candidates and prefer_reachable:
            # Fallback to nearest connected road node without reachability filter to surface diagnostics cleanly
            return self.snap_point_to_road(
                pos,
                target_node=None,
                prefer_reachable=False,
                allow_parking_nodes=allow_parking_nodes,
                max_snap_distance_px=max_snap_distance_px,
            )
        if not candidates:
            raise ValueError(f"No valid accessible road node near coordinate ({px:.1f}, {py:.1f}).")
        candidates.sort(key=lambda item: (round(item[0], 4), item[1]))
        best_dist, best_nid = candidates[0]
        return best_nid, best_dist

    def validate_route(
        self,
        plan: RoutePlan,
        allow_endpoints: Optional[Set[str]] = None,
    ) -> Tuple[bool, List[str]]:
        """Independently verify connectivity, non-blocked edges, no bay shortcuts, and edge geometry."""
        errors: List[str] = []
        npath = plan.node_path
        if not npath:
            return False, ["Empty node path"]

        allowed = set(allow_endpoints or {npath[0], npath[-1]})
        calc_dist = 0.0
        for idx, nid in enumerate(npath):
            if nid not in self.graph:
                errors.append(f"Unknown graph node '{nid}'")
                continue
            if 0 < idx < len(npath) - 1 and nid not in allowed:
                if self.graph.nodes[nid].get("node_type") == "parking_space":
                    errors.append(f"Invalid bay shortcut through '{nid}'")

        for i in range(len(npath) - 1):
            u, v = npath[i], npath[i + 1]
            if not self.graph.has_edge(u, v):
                errors.append(f"Missing edge {u}->{v}")
                continue
            edata = self.graph[u][v]
            seg_id = edata.get("segment_id")
            if seg_id in self.blocked_segments:
                errors.append(f"Traverses blocked segment '{seg_id}' ({u}->{v})")
            if self._edge_hits_static_obstacle(u, v, allowed):
                errors.append(f"Traverses obstacle on {u}->{v}")
            calc_dist += float(edata.get("distance", 0.0) or 0.0)

        if abs(calc_dist - plan.raw_distance) > 1e-2:
            errors.append(
                f"Distance mismatch: recorded {plan.raw_distance:.2f} vs edge sum {calc_dist:.2f}"
            )
        return (len(errors) == 0), errors

    def plan_point_route(
        self,
        start_pos: Tuple[float, float],
        target: Tuple[float, float] | str,
        ignore_congestion: bool = False,
        routing_mode: Optional[str] = None,
    ) -> RoutePlan:
        """Snap arbitrary start (and optional target coordinates) to accessible road nodes and plan route."""
        if isinstance(target, str):
            target_node = target
        else:
            target_node, _ = self.snap_point_to_road(target, prefer_reachable=False)
        source_node, _ = self.snap_point_to_road(
            start_pos, target_node=target_node, prefer_reachable=True
        )
        return self.plan_route(
            source_node,
            target_node,
            ignore_congestion=ignore_congestion,
            routing_mode=routing_mode,
        )

    def plan_route(
        self,
        source_node: str,
        target_node: str,
        ignore_congestion: bool = False,
        routing_mode: Optional[str] = None,
    ) -> RoutePlan:
        """Compute validated shortest path respecting routing mode, directionality, obstacles & blocks."""
        mode = self._resolve_routing_mode(ignore_congestion=ignore_congestion, routing_mode=routing_mode)
        if source_node not in self.graph or target_node not in self.graph:
            diag = RouteDiagnostic(
                source_node=source_node,
                target_node=target_node,
                routing_mode=mode,
                edge_count=0,
                raw_distance=0.0,
                weighted_cost=0.0,
                is_valid=False,
                message=f"Unknown endpoint(s): {source_node} -> {target_node}",
                blocked_segments=sorted(self.blocked_segments),
            )
            self.last_route_diagnostics = diag
            raise nx.NetworkXNoPath(diag.message)

        allowed = {source_node, target_node}
        active = self._active_graph(allow_endpoints=allowed, forbid_parking_shortcuts=True)

        def _weight_fn(u: str, v: str, attrs: Dict) -> float:
            return self._edge_weight_for_mode(u, v, attrs, mode)

        weight_arg = "distance" if mode == ROUTING_MODE_SHORTEST else _weight_fn
        try:
            node_path: List[str] = nx.shortest_path(
                active, source=source_node, target=target_node, weight=weight_arg
            )
        except nx.NetworkXNoPath as exc:
            diag = RouteDiagnostic(
                source_node=source_node,
                target_node=target_node,
                routing_mode=mode,
                edge_count=0,
                raw_distance=0.0,
                weighted_cost=0.0,
                is_valid=False,
                message=f"No valid path {source_node} -> {target_node} ({mode}); blocked={sorted(self.blocked_segments)}",
                blocked_segments=sorted(self.blocked_segments),
            )
            self.last_route_diagnostics = diag
            raise nx.NetworkXNoPath(diag.message) from exc

        waypoints: List[Tuple[float, float]] = []
        segment_ids: List[Optional[str]] = []
        raw_distance = 0.0
        weighted_cost = 0.0
        seg_congs: List[float] = []
        full_coords: List[Tuple[float, float]] = [self.graph.nodes[node_path[0]]["pos"]]

        est_time_s = 0.0
        for i in range(len(node_path) - 1):
            u, v = node_path[i], node_path[i + 1]
            edge_data = self.graph[u][v]
            pos_v = self.graph.nodes[v]["pos"]
            waypoints.append(pos_v)
            full_coords.append(pos_v)

            seg_id = edge_data.get("segment_id")
            segment_ids.append(seg_id)
            dist = float(edge_data["distance"])
            raw_distance += dist
            weighted_cost += (
                dist
                if mode == ROUTING_MODE_SHORTEST
                else self._edge_weight_for_mode(u, v, edge_data, mode)
            )

            cong = self.segment_congestion.get(seg_id, 0.0) if seg_id is not None else 0.0
            if seg_id is not None:
                seg_congs.append(cong)
            est_time_s += (dist / self.vehicle_speed) * (1.0 + 1.2 * cong)

        turn_count = _count_turns(full_coords)
        signal_count = sum(1 for nid in node_path[1:-1] if nid in self.controlled_nodes)
        cycle_s = 2.0 * (config.SIGNAL_GREEN_SEC + config.SIGNAL_YELLOW_SEC + config.SIGNAL_ALL_RED_SEC)
        non_green_s = max(0.0, cycle_s - config.SIGNAL_GREEN_SEC)
        mean_sig_wait_s = 0.5 * (non_green_s / max(1.0, cycle_s)) * non_green_s
        est_time_s += turn_count * 0.45 + signal_count * mean_sig_wait_s

        avg_cong = sum(seg_congs) / len(seg_congs) if seg_congs else 0.0
        plan = RoutePlan(
            node_path=node_path,
            waypoints=waypoints,
            segment_ids=segment_ids,
            raw_distance=raw_distance,
            weighted_cost=raw_distance if mode == ROUTING_MODE_SHORTEST else weighted_cost,
            turn_count=turn_count,
            estimated_travel_time_s=est_time_s,
            route_congestion_pct=int(round(avg_cong * 100)),
            source_node=source_node,
            target_node=target_node,
            edge_count=max(0, len(node_path) - 1),
            routing_mode=mode,
        )
        is_valid, val_errors = self.validate_route(plan, allow_endpoints=allowed)
        plan.is_valid = is_valid
        plan.validation_errors = val_errors
        plan.diagnostic_message = (
            f"OK ({mode}: {source_node}->{target_node}, {plan.edge_count} edges, {raw_distance:.1f}px)"
            if is_valid
            else "; ".join(val_errors)
        )
        self.last_route_diagnostics = RouteDiagnostic(
            source_node=source_node,
            target_node=target_node,
            routing_mode=mode,
            edge_count=plan.edge_count,
            raw_distance=round(raw_distance, 2),
            weighted_cost=round(plan.weighted_cost, 2),
            is_valid=is_valid,
            message=plan.diagnostic_message,
            node_path=list(node_path),
            blocked_segments=sorted(self.blocked_segments),
        )
        return plan

    def plan_entry_route(
        self,
        slot_id: str,
        ignore_congestion: bool = False,
        routing_mode: Optional[str] = None,
    ) -> RoutePlan:
        return self.plan_route(
            self.entrance_node,
            slot_id,
            ignore_congestion=ignore_congestion,
            routing_mode=routing_mode,
        )

    def plan_exit_route(
        self,
        slot_id: str,
        ignore_congestion: bool = False,
        routing_mode: Optional[str] = None,
    ) -> RoutePlan:
        return self.plan_route(
            slot_id,
            self.exit_node,
            ignore_congestion=ignore_congestion,
            routing_mode=routing_mode,
        )

    def evaluate_slots_multifactor(
        self,
        available_slot_ids: List[str],
        occupied_slot_ids: Optional[Set[str]] = None,
        weights: Optional[Dict[str, float]] = None,
        vehicle_priority: float = 1.0,
        routing_mode: Optional[str] = None,
    ) -> List[SlotEvaluation]:
        """
        Evaluate every reachable available slot using normalized 5-factor cost:
          C(s) = w1*D(s) + w2*T(s) + w3*G(s) + w4*R(s) + w5*A(s)
        """
        if not available_slot_ids:
            raise ValueError("Cannot select a slot when no slots are available.")

        mode = routing_mode or ROUTING_MODE_CONGESTION
        w = weights or config.ALLOCATION_WEIGHTS
        occ_set = occupied_slot_ids or set()
        raw_plans: List[Tuple[str, RoutePlan, float]] = []

        # Map occupied row/col positions for generic adjacency evaluation
        occ_rc: Set[Tuple[int, int]] = set()
        if self.slot_meta:
            for oid in occ_set:
                if oid in self.slot_meta:
                    r, c, _ = self.slot_meta[oid]
                    occ_rc.add((r, c))

        for slot_id in available_slot_ids:
            try:
                plan = self.plan_entry_route(slot_id, routing_mode=mode)
            except nx.NetworkXNoPath:
                continue

            prio_scale = 1.0 / max(0.5, float(vehicle_priority))
            if self.slot_meta and slot_id in self.slot_meta:
                row_i, col_i, _ = self.slot_meta[slot_id]
                adj_occ = int((row_i, col_i - 1) in occ_rc) + int((row_i, col_i + 1) in occ_rc)
                # Edge/island bay turns & aisle proximity
                row_pen = 0.25 if row_i in (0, 3) else 0.0
                access_pen = (adj_occ * 0.6 + row_pen) * prio_scale
            else:
                slot_num = int(slot_id[1:]) if slot_id.startswith("P") and slot_id[1:].isdigit() else 1
                col_idx = (slot_num - 1) % 6
                row_base = 1 if slot_num <= 6 else 7
                adj_occ = 0
                for delta in (-1, 1):
                    ncol = col_idx + delta
                    if 0 <= ncol < 6 and f"P{row_base + ncol}" in occ_set:
                        adj_occ += 1
                access_pen = (adj_occ * 0.6 + (0.4 if slot_num <= 6 else 0.0)) * prio_scale
            raw_plans.append((slot_id, plan, access_pen))

        if not raw_plans:
            raise nx.NetworkXNoPath("No available parking slots are reachable due to road blockages.")

        # If explicitly in pure shortest_distance mode, rank strictly by geometric path length
        if mode == ROUTING_MODE_SHORTEST:
            raw_plans.sort(
                key=lambda item: (
                    round(item[1].raw_distance, 3),
                    int(item[0][1:]) if item[0][1:].isdigit() else 999,
                    item[0],
                )
            )
            return [
                SlotEvaluation(
                    slot_id=slot_id,
                    plan=plan,
                    distance_px=plan.raw_distance,
                    travel_time_s=plan.estimated_travel_time_s,
                    congestion_cost=0.0,
                    turn_count=plan.turn_count,
                    accessibility_penalty=0.0,
                    combined_score=round(plan.raw_distance, 3),
                )
                for slot_id, plan, _ in raw_plans
            ]

        # Normalize against fixed facility scales so heavy congestion outweighs small distance diffs
        evaluations: List[SlotEvaluation] = []
        for slot_id, plan, acc_pen in raw_plans:
            d_norm = plan.raw_distance / self._dist_scale
            t_norm = plan.estimated_travel_time_s / self._time_scale
            g_norm = plan.congestion_penalty / self._cong_scale
            r_norm = float(plan.turn_count) / 5.0
            a_norm = acc_pen / 2.0

            score = (
                w.get("distance", 0.25) * d_norm
                + w.get("travel_time", 0.20) * t_norm
                + w.get("congestion", 0.30) * g_norm
                + w.get("turns", 0.15) * r_norm
                + w.get("accessibility", 0.10) * a_norm
            )
            evaluations.append(
                SlotEvaluation(
                    slot_id=slot_id,
                    plan=plan,
                    distance_px=plan.raw_distance,
                    travel_time_s=plan.estimated_travel_time_s,
                    congestion_cost=plan.congestion_penalty,
                    turn_count=plan.turn_count,
                    accessibility_penalty=acc_pen,
                    combined_score=round(score, 4),
                )
            )

        evaluations.sort(
            key=lambda e: (
                e.combined_score,
                round(e.plan.weighted_cost, 3),
                round(e.distance_px, 3),
                int(e.slot_id[1:]) if e.slot_id[1:].isdigit() else 999,
                e.slot_id,
            )
        )
        return evaluations

    def select_best_slot_with_details(
        self, available_slot_ids: List[str]
    ) -> Tuple[str, RoutePlan, List[Tuple[str, RoutePlan]]]:
        evals = self.evaluate_slots_multifactor(available_slot_ids)
        ranked = [(e.slot_id, e.plan) for e in evals]
        return evals[0].slot_id, evals[0].plan, ranked

    def select_best_slot(self, available_slot_ids: List[str]) -> Tuple[str, RoutePlan]:
        best_slot, best_plan, _ = self.select_best_slot_with_details(available_slot_ids)
        return best_slot, best_plan

    def select_nearest_baseline_slot(
        self, available_slot_ids: List[str]
    ) -> Tuple[str, RoutePlan]:
        """Baseline allocator: nearest valid shortest-distance road route."""
        candidates: List[Tuple[Tuple[float, int, str], str, RoutePlan]] = []
        for slot_id in available_slot_ids:
            try:
                plan = self.plan_entry_route(
                    slot_id, ignore_congestion=True, routing_mode=ROUTING_MODE_SHORTEST
                )
            except nx.NetworkXNoPath:
                continue
            slot_num = int(slot_id[1:]) if slot_id[1:].isdigit() else 999
            candidates.append(((round(plan.raw_distance, 3), slot_num, slot_id), slot_id, plan))
        if not candidates:
            raise nx.NetworkXNoPath("No available slots reachable.")
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1], candidates[0][2]

    def get_congestion_summary(self) -> Dict[str, object]:
        if not self.segment_congestion:
            return {
                "overall_pct": 0,
                "level": "LOW",
                "busiest_segment": None,
                "busiest_pct": 0,
            }

        busiest_seg = max(self.segment_congestion, key=lambda s: self.segment_congestion[s])
        max_cong = self.segment_congestion[busiest_seg]
        total_load = sum(self.segment_loads.values())

        load_denom = 7.0 if not self._is_custom else max(7.0, len(self.segment_geometries) * 1.4)
        overall_ratio = min(1.0, 0.40 * max_cong + 0.60 * min(1.0, total_load / load_denom))
        overall_pct = int(round(overall_ratio * 100))
        busiest_pct = int(round(max_cong * 100))

        if overall_pct >= 70:
            level = "HIGH"
        elif overall_pct >= 40:
            level = "MODERATE"
        else:
            level = "LOW"

        return {
            "overall_pct": overall_pct,
            "level": level,
            "busiest_segment": busiest_seg if max_cong > 0 else None,
            "busiest_pct": busiest_pct,
        }
