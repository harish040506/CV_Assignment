"""
Centralized Marker Role Management Module (Vehicles, Facility References & Landmarks).

Guarantees strict, validated separation within DICT_4X4_50 (0-49):
  - Category 1 (Vehicle Identification Markers): range [0..39]
    Saved in assets/markers/vehicles/ (legacy assets/markers/).
  - Category 2 (Facility AOI Reference Markers): config.REFERENCE_MARKER_IDS (40, 41, 42, 43)
    Saved in assets/markers/facility/, defining AOI corners (TL, TR, BR, BL).
  - Category 3 (Facility Landmark Markers): config.LANDMARK_MARKER_IDS (44..49)
    Saved in assets/markers/landmarks/, optional physical traffic checkpoints/junctions:
      44: Entrance checkpoint
      45: Exit checkpoint
      46: Central junction
      47: West junction
      48: East junction
      49: Exit merge zone
"""

from dataclasses import asdict, dataclass
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.marker_generator import create_marker_image, generate_markers

DEFAULT_LANDMARK_DEFINITIONS: Dict[int, Dict[str, object]] = {
    config.LANDMARK_ENTRANCE_ID: {
        "role": "entrance_checkpoint",
        "name": "Entrance Checkpoint",
        "recommended_size_cm": 5.0,
        "radius_px": config.CHECKPOINT_RADIUS_PX,
        "detection_requirements": "Visible facing approaching vehicles at entry gate (+X inward)",
    },
    config.LANDMARK_EXIT_ID: {
        "role": "exit_checkpoint",
        "name": "Exit Checkpoint",
        "recommended_size_cm": 5.0,
        "radius_px": config.CHECKPOINT_RADIUS_PX,
        "detection_requirements": "Visible at exit gate verifying outward departure crossing",
    },
    config.LANDMARK_CENTRAL_JUNC_ID: {
        "role": "central_junction",
        "name": "Central Junction",
        "recommended_size_cm": 5.0,
        "radius_px": config.JUNCTION_MONITOR_RADIUS_PX,
        "detection_requirements": "Optional corridor midpoint traffic monitoring anchor",
    },
    config.LANDMARK_WEST_JUNC_ID: {
        "role": "west_junction",
        "name": "West Junction",
        "recommended_size_cm": 5.0,
        "radius_px": config.JUNCTION_MONITOR_RADIUS_PX,
        "detection_requirements": "Optional West corridor junction monitor (W_S/W_N)",
    },
    config.LANDMARK_EAST_JUNC_ID: {
        "role": "east_junction",
        "name": "East Junction",
        "recommended_size_cm": 5.0,
        "radius_px": config.JUNCTION_MONITOR_RADIUS_PX,
        "detection_requirements": "Optional East corridor junction monitor (E_S/E_N)",
    },
    config.LANDMARK_EXIT_MERGE_ID: {
        "role": "exit_merge_zone",
        "name": "Exit Merge Zone",
        "recommended_size_cm": 5.0,
        "radius_px": config.JUNCTION_MONITOR_RADIUS_PX,
        "detection_requirements": "Optional Exit conflict-zone spatial monitor (advisory only)",
    },
}


@dataclass
class MarkerRoleSpec:
    """Single source-of-truth specification for an allocated DICT_4X4_50 marker ID."""

    marker_id: int
    category: str                  # "VEHICLE", "REFERENCE", "LANDMARK"
    role: str
    landmark_name: str
    expected_facility_pos: Optional[Tuple[float, float]] = None
    radius_px: float = 0.0
    detection_requirements: str = ""
    enabled: bool = True
    recommended_size_cm: float = config.PHYSICAL_MARKER_SIZE_M * 100.0


def validate_marker_roles(
    facility_ids: Iterable[int] = config.REFERENCE_MARKER_IDS,
    vehicle_ids: Iterable[int] = (),
    landmark_ids: Iterable[int] = config.LANDMARK_MARKER_IDS,
) -> Tuple[bool, str]:
    """Validate uniqueness, dictionary bounds (0-49), and zero role overlap across all 3 categories."""
    fac_list = [int(i) for i in facility_ids]
    veh_list = [int(i) for i in vehicle_ids]
    lnd_list = [int(i) for i in landmark_ids]

    if len(fac_list) != 4:
        return False, f"Exactly 4 facility reference markers required, got {len(fac_list)}."
    if len(set(fac_list)) != 4:
        return False, f"Facility reference marker IDs must be unique: {fac_list}."
    for fid in fac_list:
        if not (0 <= fid < 50):
            return False, f"Facility marker ID {fid} out of DICT_4X4_50 bounds (0-49)."

    if len(set(lnd_list)) != len(lnd_list):
        return False, f"Duplicate landmark marker IDs detected: {lnd_list}."
    fac_set = set(fac_list)
    lnd_set = set(lnd_list)
    for lid in lnd_list:
        if not (0 <= lid < 50):
            return False, f"Landmark marker ID {lid} out of DICT_4X4_50 bounds (0-49)."
        if lid in fac_set:
            return False, f"Marker ID collision: ID {lid} overlaps facility AOI references."

    if len(set(veh_list)) != len(veh_list):
        return False, "Duplicate vehicle marker IDs detected."
    for vid in veh_list:
        if not (0 <= vid < 50):
            return False, f"Vehicle marker ID {vid} out of DICT_4X4_50 bounds (0-49)."
        if vid in fac_set or vid in lnd_set:
            return False, f"Marker ID collision: ID {vid} reserved for facility/landmark role."
        if not (config.VEHICLE_MARKER_ID_MIN <= vid <= config.VEHICLE_MARKER_ID_MAX):
            return False, (
                f"Vehicle marker ID {vid} exceeds configured vehicle range "
                f"[{config.VEHICLE_MARKER_ID_MIN}..{config.VEHICLE_MARKER_ID_MAX}]."
            )
    return True, "Marker role configuration valid."


def is_facility_reference_id(marker_id: int) -> bool:
    return int(marker_id) in set(config.REFERENCE_MARKER_IDS)


def is_landmark_marker_id(marker_id: int) -> bool:
    return int(marker_id) in set(config.LANDMARK_MARKER_IDS)


def is_infrastructure_marker_id(marker_id: int) -> bool:
    mid = int(marker_id)
    return is_facility_reference_id(mid) or is_landmark_marker_id(mid)


def is_valid_vehicle_id(marker_id: int) -> bool:
    mid = int(marker_id)
    return (
        not is_infrastructure_marker_id(mid)
        and config.VEHICLE_MARKER_ID_MIN <= mid <= config.VEHICLE_MARKER_ID_MAX
    )


def get_marker_id_for_vehicle(vehicle_id: int) -> Optional[int]:
    """Return the unique ArUco marker ID bound to a live vehicle ID (1:1 in [0..39])."""
    vid = int(vehicle_id)
    return vid if is_valid_vehicle_id(vid) else None


def get_vehicle_id_for_marker(marker_id: int) -> Optional[int]:
    """Return the unique registered vehicle ID bound to an ArUco marker ID."""
    mid = int(marker_id)
    return mid if is_valid_vehicle_id(mid) else None


class VehicleMarkerRegistry:
    """Explicit bi-directional mapping between unique vehicle IDs and ArUco marker IDs."""

    def __init__(self) -> None:
        self._vehicle_to_marker: Dict[int, int] = {}
        self._marker_to_vehicle: Dict[int, int] = {}

    def bind(self, vehicle_id: int, marker_id: Optional[int] = None) -> Tuple[int, int]:
        vid = int(vehicle_id)
        mid = vid if marker_id is None else int(marker_id)
        if not is_valid_vehicle_id(mid):
            raise ValueError(f"Marker ID {mid} is reserved or outside valid vehicle range [0..39].")
        if vid in self._vehicle_to_marker and self._vehicle_to_marker[vid] != mid:
            raise ValueError(f"Vehicle V{vid:02d} already bound to marker {self._vehicle_to_marker[vid]:02d}.")
        if mid in self._marker_to_vehicle and self._marker_to_vehicle[mid] != vid:
            raise ValueError(f"Marker {mid:02d} already bound to vehicle V{self._marker_to_vehicle[mid]:02d}.")
        self._vehicle_to_marker[vid] = mid
        self._marker_to_vehicle[mid] = vid
        return vid, mid

    def unbind_vehicle(self, vehicle_id: int) -> None:
        mid = self._vehicle_to_marker.pop(int(vehicle_id), None)
        if mid is not None:
            self._marker_to_vehicle.pop(mid, None)

    def marker_for_vehicle(self, vehicle_id: int) -> Optional[int]:
        return self._vehicle_to_marker.get(int(vehicle_id))

    def vehicle_for_marker(self, marker_id: int) -> Optional[int]:
        return self._marker_to_vehicle.get(int(marker_id))

    def clear(self) -> None:
        self._vehicle_to_marker.clear()
        self._marker_to_vehicle.clear()


class CentralMarkerRegistry(VehicleMarkerRegistry):
    """
    Single source of truth for all DICT_4X4_50 markers (0-39 vehicles, 40-43 refs, 44-49 landmarks).
    Backward compatible with VehicleMarkerRegistry while adding landmark configuration & validation.
    """

    def __init__(self, auto_validate: bool = True) -> None:
        super().__init__()
        if auto_validate:
            ok, msg = validate_marker_roles(
                config.REFERENCE_MARKER_IDS, (), config.LANDMARK_MARKER_IDS
            )
            if not ok:
                raise ValueError(msg)

        self.specs: Dict[int, MarkerRoleSpec] = {}
        ref_roles = ("TL", "TR", "BR", "BL")
        for role, rid in zip(ref_roles, config.REFERENCE_MARKER_IDS):
            self.specs[rid] = MarkerRoleSpec(
                marker_id=rid,
                category="REFERENCE",
                role=f"aoi_corner_{role.lower()}",
                landmark_name=f"AOI Corner {role}",
                expected_facility_pos=None,
                radius_px=0.0,
                detection_requirements="4 corner markers required for automatic camera-to-AOI homography",
                enabled=True,
            )

        for lid, info in DEFAULT_LANDMARK_DEFINITIONS.items():
            self.specs[lid] = MarkerRoleSpec(
                marker_id=lid,
                category="LANDMARK",
                role=str(info["role"]),
                landmark_name=str(info["name"]),
                expected_facility_pos=None,
                radius_px=float(info["radius_px"]),  # type: ignore[arg-type]
                detection_requirements=str(info["detection_requirements"]),
                enabled=False,
                recommended_size_cm=float(info["recommended_size_cm"]),  # type: ignore[arg-type]
            )

    def get_category(self, marker_id: int) -> str:
        mid = int(marker_id)
        if is_facility_reference_id(mid):
            return "REFERENCE"
        if is_landmark_marker_id(mid):
            return "LANDMARK"
        if is_valid_vehicle_id(mid):
            return "VEHICLE"
        return "UNKNOWN"

    def get_spec(self, marker_id: int) -> MarkerRoleSpec:
        mid = int(marker_id)
        if mid in self.specs:
            return self.specs[mid]
        if is_valid_vehicle_id(mid):
            return MarkerRoleSpec(
                marker_id=mid,
                category="VEHICLE",
                role="vehicle_id",
                landmark_name=f"Vehicle V{mid:02d}",
                detection_requirements=f"Printable ID {mid:02d} mounted cleanly on vehicle roof",
                enabled=True,
            )
        raise ValueError(f"Marker ID {mid} is outside DICT_4X4_50 valid range (0-49).")

    def set_reference_corners(self, ref_corners: Sequence[Tuple[float, float]]) -> None:
        for rid, pt in zip(config.REFERENCE_MARKER_IDS, ref_corners[:4]):
            self.specs[rid].expected_facility_pos = (float(pt[0]), float(pt[1]))

    def set_landmark(
        self,
        marker_id: int,
        expected_pos: Optional[Tuple[float, float]],
        enabled: Optional[bool] = None,
        radius_px: Optional[float] = None,
    ) -> MarkerRoleSpec:
        mid = int(marker_id)
        if not is_landmark_marker_id(mid):
            raise ValueError(f"Marker ID {mid} is not a reserved landmark ID {config.LANDMARK_MARKER_IDS}.")
        spec = self.specs[mid]
        spec.expected_facility_pos = (
            (float(expected_pos[0]), float(expected_pos[1])) if expected_pos is not None else None
        )
        if enabled is not None:
            spec.enabled = bool(enabled)
        else:
            spec.enabled = expected_pos is not None
        if radius_px is not None:
            spec.radius_px = float(radius_px)
        return spec

    def configure_from_facility(
        self,
        node_positions: Dict[str, Tuple[float, float]],
        entrance_pos: Tuple[float, float],
        exit_pos: Tuple[float, float],
        merge_pos: Optional[Tuple[float, float]] = None,
        ref_corners: Optional[Sequence[Tuple[float, float]]] = None,
        save_path: Optional[Path] = None,
    ) -> Dict[int, MarkerRoleSpec]:
        """Auto-map optional landmark IDs 44-49 from real Mode 1 or Mode 2 facility geometry."""
        if ref_corners:
            self.set_reference_corners(ref_corners)

        self.set_landmark(config.LANDMARK_ENTRANCE_ID, entrance_pos, enabled=True)
        self.set_landmark(config.LANDMARK_EXIT_ID, exit_pos, enabled=True)

        # Central junction: S_MID, M_3/M_4 midpoint, or midpoint of AOI corridor nodes
        central_pt: Optional[Tuple[float, float]] = None
        if "S_MID" in node_positions:
            central_pt = node_positions["S_MID"]
        elif "M_3" in node_positions and "M_4" in node_positions:
            p3, p4 = node_positions["M_3"], node_positions["M_4"]
            central_pt = (0.5 * (p3[0] + p4[0]), 0.5 * (p3[1] + p4[1]))
        elif "L_05" in node_positions and "U_05" in node_positions:
            pl, pu = node_positions["L_05"], node_positions["U_05"]
            central_pt = (0.5 * (pl[0] + pu[0]), 0.5 * (pl[1] + pu[1]))
        elif len(node_positions) >= 4:
            xs = [p[0] for p in node_positions.values()]
            ys = [p[1] for p in node_positions.values()]
            central_pt = (0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)))
        self.set_landmark(config.LANDMARK_CENTRAL_JUNC_ID, central_pt, enabled=central_pt is not None)

        west_pt = node_positions.get("W_S") or node_positions.get("W_M") or node_positions.get("W_N")
        self.set_landmark(config.LANDMARK_WEST_JUNC_ID, west_pt, enabled=west_pt is not None)

        east_pt = node_positions.get("E_S") or node_positions.get("E_M") or node_positions.get("E_N")
        self.set_landmark(config.LANDMARK_EAST_JUNC_ID, east_pt, enabled=east_pt is not None)

        merge_pt = merge_pos or node_positions.get("E_S") or exit_pos
        self.set_landmark(config.LANDMARK_EXIT_MERGE_ID, merge_pt, enabled=merge_pt is not None)

        if save_path is not None:
            self.save_landmarks_config(save_path)
        return self.get_landmarks()

    def get_landmarks(self, enabled_only: bool = False) -> Dict[int, MarkerRoleSpec]:
        return {
            mid: spec
            for mid, spec in sorted(self.specs.items())
            if spec.category == "LANDMARK" and (not enabled_only or spec.enabled)
        }

    def save_landmarks_config(self, path: Path = config.LANDMARKS_CONFIG_FILE) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dictionary": "DICT_4X4_50",
            "vehicle_id_range": [config.VEHICLE_MARKER_ID_MIN, config.VEHICLE_MARKER_ID_MAX],
            "reference_ids": list(config.REFERENCE_MARKER_IDS),
            "landmarks": {
                str(mid): asdict(spec)
                for mid, spec in sorted(self.specs.items())
                if spec.category == "LANDMARK"
            },
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def load_landmarks_config(self, path: Path = config.LANDMARKS_CONFIG_FILE) -> bool:
        if not path.exists():
            return False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            lnd_map = data.get("landmarks", {})
            for k, item in lnd_map.items():
                mid = int(k)
                if not is_landmark_marker_id(mid):
                    continue
                pos = item.get("expected_facility_pos")
                self.set_landmark(
                    mid,
                    (float(pos[0]), float(pos[1])) if pos else None,
                    enabled=bool(item.get("enabled", pos is not None)),
                    radius_px=float(item.get("radius_px", self.specs[mid].radius_px)),
                )
            return True
        except Exception:
            return False


def generate_facility_reference_markers(
    ref_ids: Tuple[int, int, int, int] = config.REFERENCE_MARKER_IDS,
    output_dir: Path = config.FACILITY_MARKERS_DIR,
    size_px: int = config.MARKER_SIZE_PX,
) -> List[Path]:
    """Generate standalone printable PNG images for the 4 AOI corner markers (TL, TR, BR, BL)."""
    ok, msg = validate_marker_roles(facility_ids=ref_ids)
    if not ok:
        raise ValueError(msg)

    output_dir.mkdir(parents=True, exist_ok=True)
    aruco_dict = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICT_NAME)
    roles = ("TL", "TR", "BR", "BL")
    saved: List[Path] = []

    for role, mid in zip(roles, ref_ids):
        img = create_marker_image(mid, aruco_dict, size_px=size_px, border_px=config.MARKER_BORDER_PX)
        # Relabel footer clearly as Facility Ref (without colliding with vehicle wording)
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = bgr.shape[:2]
        cv2.rectangle(bgr, (0, h - 42), (w, h), (255, 255, 255), -1)
        txt = f"AOI Corner {role} | ID:{mid:02d}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.putText(
            bgr,
            txt,
            ((w - tw) // 2, h - (42 - th) // 2 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (20, 40, 120),
            2,
            cv2.LINE_AA,
        )
        out_path = output_dir / f"facility_ref_{role}_{mid:02d}.png"
        if not cv2.imwrite(str(out_path), bgr):
            raise OSError(f"Failed to write facility reference marker to {out_path}")
        saved.append(out_path)
    return saved


def generate_landmark_markers(
    landmark_ids: Iterable[int] = config.LANDMARK_MARKER_IDS,
    output_dir: Path = config.LANDMARK_MARKERS_DIR,
    size_px: int = config.MARKER_SIZE_PX,
    overwrite: bool = False,
) -> List[Path]:
    """Generate printable PNG files for optional traffic landmark markers (IDs 44-49)."""
    id_list = [int(i) for i in landmark_ids]
    ok, msg = validate_marker_roles(config.REFERENCE_MARKER_IDS, (), id_list)
    if not ok:
        raise ValueError(msg)

    output_dir.mkdir(parents=True, exist_ok=True)
    aruco_dict = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICT_NAME)
    saved: List[Path] = []
    for mid in id_list:
        info = DEFAULT_LANDMARK_DEFINITIONS.get(mid, {"role": f"landmark_{mid}", "name": f"Landmark {mid}"})
        role_slug = str(info["role"])
        out_path = output_dir / f"landmark_{mid:02d}_{role_slug}.png"
        if out_path.exists() and not overwrite:
            saved.append(out_path)
            continue
        img = create_marker_image(mid, aruco_dict, size_px=size_px, border_px=config.MARKER_BORDER_PX)
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = bgr.shape[:2]
        cv2.rectangle(bgr, (0, h - 42), (w, h), (255, 255, 255), -1)
        txt = f"{info['name']} | ID:{mid:02d}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
        cv2.putText(
            bgr,
            txt,
            (max(4, (w - tw) // 2), h - (42 - th) // 2 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (18, 92, 52),
            2,
            cv2.LINE_AA,
        )
        if not cv2.imwrite(str(out_path), bgr):
            raise OSError(f"Failed to write landmark marker to {out_path}")
        saved.append(out_path)
    return saved


def generate_vehicle_markers(
    marker_ids: Optional[Iterable[int]] = None,
    vehicles_dir: Path = config.VEHICLE_MARKERS_DIR,
    legacy_dir: Optional[Path] = config.MARKERS_DIR,
    size_px: int = config.MARKER_SIZE_PX,
) -> List[Path]:
    """
    Generate unique vehicle identification markers into assets/markers/vehicles/
    while preserving legacy assets/markers/vehicle_XX.png compatibility.
    Defaults to config.DEFAULT_NUM_MARKERS IDs (0-34), reserving 35-39 for expansion.
    """
    id_list = list(range(config.DEFAULT_NUM_MARKERS)) if marker_ids is None else [int(i) for i in marker_ids]
    ok, msg = validate_marker_roles(config.REFERENCE_MARKER_IDS, id_list, config.LANDMARK_MARKER_IDS)
    if not ok:
        raise ValueError(msg)

    vehicles_dir.mkdir(parents=True, exist_ok=True)
    generated = generate_markers(id_list, output_dir=vehicles_dir, size_px=size_px)
    if legacy_dir is not None and legacy_dir != vehicles_dir:
        legacy_dir.mkdir(parents=True, exist_ok=True)
        for src in generated:
            shutil.copy2(src, legacy_dir / src.name)
    return generated


def list_marker_inventory() -> Dict[str, List[str]]:
    fac = sorted(p.name for p in config.FACILITY_MARKERS_DIR.glob("*.png")) if config.FACILITY_MARKERS_DIR.exists() else []
    lnd = sorted(p.name for p in config.LANDMARK_MARKERS_DIR.glob("*.png")) if config.LANDMARK_MARKERS_DIR.exists() else []
    veh = sorted(p.name for p in config.VEHICLE_MARKERS_DIR.glob("*.png")) if config.VEHICLE_MARKERS_DIR.exists() else []
    leg = sorted(p.name for p in config.MARKERS_DIR.glob("vehicle_*.png")) if config.MARKERS_DIR.exists() else []
    return {"facility": fac, "landmarks": lnd, "vehicles": veh, "legacy_markers": leg}
