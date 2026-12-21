"""
Structured Aerial Facility Spatial Data Manager.

Handles serialization, validation, and loading of extracted AOI configuration,
parking-space polygons, road-network nodes/segments, manual verification
metadata, and manual ground truth for evaluation. Also converts extracted
facility JSON into a NetworkX PathPlanner graph and ParkingSlot list.
"""

from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import networkx as nx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


@dataclass
class ParkingSpaceRecord:
    """Structured schema for a single parking space in extracted AOI coordinates."""

    space_id: str
    row: int
    col: int
    polygon: List[List[float]]           # 4 corners [[x, y], ...] inside AOI pixels
    centroid: Tuple[float, float]
    orientation_deg: float
    width_px: float
    height_px: float
    static_occupancy: str                # "AVAILABLE", "OCCUPIED", or "UNKNOWN"
    access_node_id: str
    detection_source: str = "cv_detected"  # "cv_detected", "manual_added", "user_verified", "inferred_row_geometry"
    confidence: float = 1.0
    detection_method: str = "cv_detected"
    is_inferred: bool = False


@dataclass
class RoadNodeRecord:
    """Structured node in the extracted AOI road network."""

    node_id: str
    pos: Tuple[float, float]
    node_type: str  # "entry", "exit", "intersection", "turn", "slot_access"


@dataclass
class RoadSegmentRecord:
    """Structured traversable edge in the extracted AOI road network."""

    segment_id: Optional[str]
    u: str
    v: str
    points: List[List[float]]
    length_px: float
    direction: str = "both"          # "both" or "oneway" (u -> v)
    capacity: float = config.AERIAL_SEGMENT_CAPACITY
    travel_cost: float = 0.0
    blocked: bool = False
    congestion: float = 0.0


def save_parking_layout(
    spaces: List[ParkingSpaceRecord], path: Path = config.PARKING_LAYOUT_FILE
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "space_count": len(spaces),
        "spaces": [asdict(s) for s in spaces],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_parking_layout(path: Path = config.PARKING_LAYOUT_FILE) -> List[ParkingSpaceRecord]:
    if not path.exists():
        raise FileNotFoundError(f"Missing parking layout JSON: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    spaces: List[ParkingSpaceRecord] = []
    for item in data.get("spaces", []):
        spaces.append(
            ParkingSpaceRecord(
                space_id=str(item["space_id"]),
                row=int(item["row"]),
                col=int(item["col"]),
                polygon=[[float(p[0]), float(p[1])] for p in item["polygon"]],
                centroid=(float(item["centroid"][0]), float(item["centroid"][1])),
                orientation_deg=float(item.get("orientation_deg", 90.0)),
                width_px=float(item.get("width_px", 72.0)),
                height_px=float(item.get("height_px", 150.0)),
                static_occupancy=str(item.get("static_occupancy", "UNKNOWN")),
                access_node_id=str(item["access_node_id"]),
                detection_source=str(item.get("detection_source", "cv_detected")),
                confidence=float(item.get("confidence", 1.0)),
                detection_method=str(item.get("detection_method", item.get("detection_source", "cv_detected"))),
                is_inferred=bool(item.get("is_inferred", False)),
            )
        )
    if not spaces:
        raise ValueError(f"Invalid parking layout ({path}): contains 0 spaces.")
    return spaces


def save_road_network(
    nodes: List[RoadNodeRecord],
    segments: List[RoadSegmentRecord],
    entry_node: str = "ENTRANCE",
    exit_node: str = "EXIT",
    controlled_nodes: Optional[List[str]] = None,
    path: Path = config.ROAD_NETWORK_FILE,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "entry_node": entry_node,
        "exit_node": exit_node,
        "controlled_nodes": list(controlled_nodes or ["W_N", "W_S", "E_N", "E_S"]),
        "nodes": [asdict(n) for n in nodes],
        "segments": [asdict(s) for s in segments],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_road_network(
    path: Path = config.ROAD_NETWORK_FILE,
) -> Tuple[List[RoadNodeRecord], List[RoadSegmentRecord], str, str, List[str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing road network JSON: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    nodes = [
        RoadNodeRecord(
            node_id=str(n["node_id"]),
            pos=(float(n["pos"][0]), float(n["pos"][1])),
            node_type=str(n.get("node_type", "turn")),
        )
        for n in data.get("nodes", [])
    ]
    segments = [
        RoadSegmentRecord(
            segment_id=n.get("segment_id"),
            u=str(n["u"]),
            v=str(n["v"]),
            points=[[float(p[0]), float(p[1])] for p in n.get("points", [])],
            length_px=float(n.get("length_px", 0.0)),
            direction=str(n.get("direction", "both")),
            capacity=float(n.get("capacity", config.AERIAL_SEGMENT_CAPACITY)),
            travel_cost=float(n.get("travel_cost", 0.0)),
            blocked=bool(n.get("blocked", False)),
            congestion=float(n.get("congestion", 0.0)),
        )
        for n in data.get("segments", [])
    ]
    if not nodes or not segments:
        raise ValueError(f"Invalid road network ({path}): missing nodes or segments.")
    return (
        nodes,
        segments,
        str(data.get("entry_node", "ENTRANCE")),
        str(data.get("exit_node", "EXIT")),
        [str(x) for x in data.get("controlled_nodes", ["W_N", "W_S", "E_N", "E_S"])],
    )


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file for cache/change validation."""
    if not path.exists() or not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_facility_metadata(path: Path = config.FACILITY_META_FILE) -> Optional[Dict[str, object]]:
    """Load persisted facility metadata JSON if valid, else return None."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def save_facility_metadata(
    aoi_dimensions: Tuple[int, int],
    spaces: List[ParkingSpaceRecord],
    segments: List[RoadSegmentRecord],
    entry_node: str = "ENTRANCE",
    exit_node: str = "EXIT",
    controlled_nodes: Optional[List[str]] = None,
    validated_by_user: bool = False,
    path: Path = config.FACILITY_META_FILE,
    source_image_path: Path = config.AERIAL_ORIGINAL_FILE,
    source_image_sha256: Optional[str] = None,
    source_image_dimensions: Optional[Tuple[int, int]] = None,
    workflow_used: str = "",
    markers_digitally_embedded: Optional[bool] = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    logical_segs = sorted({s.segment_id for s in segments if s.segment_id})
    src_hash = source_image_sha256 if source_image_sha256 is not None else compute_file_sha256(source_image_path)
    src_size = int(source_image_path.stat().st_size) if source_image_path.exists() else 0
    src_dims = source_image_dimensions
    if src_dims is None and source_image_path.exists():
        img = cv2.imread(str(source_image_path))
        if img is not None:
            src_dims = (int(img.shape[1]), int(img.shape[0]))
    payload = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "source_aerial_image": str(source_image_path),
        "source_image_sha256": src_hash,
        "source_image_size_bytes": src_size,
        "source_image_dimensions": [int(src_dims[0]), int(src_dims[1])] if src_dims else None,
        "workflow_used": workflow_used,
        "markers_digitally_embedded": markers_digitally_embedded,
        "aoi_image": str(config.AERIAL_AOI_FILE),
        "aoi_dimensions": [int(aoi_dimensions[0]), int(aoi_dimensions[1])],
        "space_count": len(spaces),
        "logical_road_segments": logical_segs,
        "road_segment_count": len(logical_segs),
        "entry_node": entry_node,
        "exit_node": exit_node,
        "controlled_nodes": list(controlled_nodes or ["W_N", "W_S", "E_N", "E_S"]),
        "validated_by_user": bool(validated_by_user),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def build_networkx_from_facility(
    spaces: List[ParkingSpaceRecord],
    nodes: List[RoadNodeRecord],
    segments: List[RoadSegmentRecord],
) -> Tuple[nx.DiGraph, Dict[str, List[Tuple[Tuple[int, int], Tuple[int, int]]]], Set[str], Dict[str, Tuple[int, int, float]], Dict[str, Tuple[float, float]]]:
    """
    Construct a directed NetworkX road-network graph from extracted facility data,
    adding traversable access spurs into each parking space centroid and preserving
    direction restrictions and segment blockages.
    """
    graph = nx.DiGraph()
    seg_geometries: Dict[str, List[Tuple[Tuple[int, int], Tuple[int, int]]]] = {}
    blocked_defaults: Set[str] = set()

    for n in nodes:
        graph.add_node(n.node_id, pos=n.pos, node_type=n.node_type)

    node_lookup = {n.node_id: n.pos for n in nodes}

    for seg in segments:
        if seg.u not in node_lookup or seg.v not in node_lookup:
            continue
        p1 = node_lookup[seg.u]
        p2 = node_lookup[seg.v]
        dist = seg.length_px if seg.length_px > 0 else math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        graph.add_edge(
            seg.u,
            seg.v,
            distance=dist,
            segment_id=seg.segment_id,
            capacity=seg.capacity,
            direction=seg.direction,
        )
        if seg.direction != "oneway":
            graph.add_edge(
                seg.v,
                seg.u,
                distance=dist,
                segment_id=seg.segment_id,
                capacity=seg.capacity,
                direction="both",
            )
        if seg.segment_id:
            line = (
                (int(round(p1[0])), int(round(p1[1]))),
                (int(round(p2[0])), int(round(p2[1]))),
            )
            seg_geometries.setdefault(seg.segment_id, []).append(line)
            if seg.blocked:
                blocked_defaults.add(seg.segment_id)

    slot_meta: Dict[str, Tuple[int, int, float]] = {}
    for sp in spaces:
        graph.add_node(sp.space_id, pos=sp.centroid, node_type="parking_space")
        if sp.access_node_id in node_lookup:
            ap = node_lookup[sp.access_node_id]
            sdist = math.hypot(sp.centroid[0] - ap[0], sp.centroid[1] - ap[1])
            graph.add_edge(sp.access_node_id, sp.space_id, distance=sdist, segment_id=None)
            graph.add_edge(sp.space_id, sp.access_node_id, distance=sdist, segment_id=None)
        slot_meta[sp.space_id] = (sp.row, sp.col, sp.orientation_deg)

    return graph, seg_geometries, blocked_defaults, slot_meta, node_lookup
