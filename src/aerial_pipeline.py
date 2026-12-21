"""
Automated Aerial Digital Twin Pipeline & Interactive Workflow Orchestrator.

Supports:
  - Per-launch Aerial Photo Selection:
      1. Reuse previously loaded aerial photo (or inspect/re-run AOI)
      2. Enter a new image file path
      3. Browse and upload via native OS file dialog
      4. Cancel back to main menu
  - Archiving previous facility configurations before switching photos (zero silent reuse)
  - Workflow A vs Workflow B ArUco AOI Localization:
      * Workflow A: Direct DICT_4X4_50 detection of physical markers (40-43) in original image
      * Workflow B: Interactive 4-corner facility boundary selector + digital embedding onto a
        processed copy + OpenCV ArUco detection on that copy + interior AOI extraction
  - Visible 6-stage Computer Vision pipeline viewer + Accept vs Annotation Editor review
  - NetworkX road graph construction, vehicle tracking (IDs 0-39), webcam/video/offline
    source resolution, and Digital Twin simulator launch
"""

from dataclasses import dataclass, field
from datetime import datetime
import json
import shutil
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import networkx as nx
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.aerial_facility_simulator import run_aerial_simulation
from src.aerial_image_manager import (
    AerialImageInfo,
    archive_facility_configuration,
    browse_aerial_image_dialog,
    clear_derived_facility_files,
    get_aerial_image_info,
    import_aerial_image,
    show_aerial_preview,
    validate_aerial_image,
)
from src.aoi_detector import (
    AOIExtractionResult,
    _order_quad_points,
    default_aoi_quad_for_image,
    detect_reference_markers,
    extract_aoi_workflow_a,
    extract_aoi_workflow_b,
    interactive_quad_selector,
    show_cv_pipeline_stages,
)
from src.facility_annotator import FacilityAnnotator
from src.facility_data_manager import (
    ParkingSpaceRecord,
    RoadNodeRecord,
    RoadSegmentRecord,
    build_networkx_from_facility,
    compute_file_sha256,
    load_facility_metadata,
    load_parking_layout,
    load_road_network,
    save_facility_metadata,
    save_parking_layout,
    save_road_network,
)
from src.marker_detector import open_webcam
from src.parking_manager import ParkingManager
from src.parking_space_detector import detect_parking_infrastructure
from src.vehicle_marker_manager import (
    generate_facility_reference_markers,
    generate_vehicle_markers,
    validate_marker_roles,
)


@dataclass
class AerialPipelineResult:
    """Structured summary of the automated aerial pipeline execution."""

    reused_cache: bool
    source_changed: bool
    regenerated_stages: List[str] = field(default_factory=list)
    source_sha256: str = ""
    aoi_dimensions: Tuple[int, int] = (0, 0)
    space_count: int = 0
    road_segment_count: int = 0
    static_occupied_count: int = 0
    static_available_count: int = 0
    validated_by_user: bool = False
    low_confidence_warning: Optional[str] = None
    preserved_backup_dir: Optional[Path] = None
    graph_nodes: int = 0
    graph_edges: int = 0
    workflow_used: str = ""
    markers_digitally_embedded: bool = True
    detected_ref_count: int = 4
    user_cancelled: bool = False


@dataclass
class VideoSourceResolution:
    """Resolved input source for simulation/CV modes."""

    use_webcam: bool
    video_path: Optional[Path]
    proceed: bool
    mode_label: str
    notice: Optional[str] = None


def _expected_facility_marker_paths(
    facility_dir: Path,
    ref_ids: Tuple[int, int, int, int] = config.REFERENCE_MARKER_IDS,
) -> List[Path]:
    roles = ("TL", "TR", "BR", "BL")
    return [facility_dir / f"facility_ref_{role}_{int(mid):02d}.png" for role, mid in zip(roles, ref_ids)]


def _archive_manual_annotations(
    layout_file: Path,
    road_file: Path,
    meta_file: Path,
) -> Optional[Path]:
    """Preserve prior manually verified annotations before overwriting on source image change."""
    existing = [p for p in (layout_file, road_file, meta_file) if p.exists()]
    if not existing:
        return None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = meta_file.parent / "preserved_annotations" / f"backup_{stamp}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for src in existing:
        shutil.copy2(src, backup_dir / src.name)
    return backup_dir


def _assess_detection_confidence(
    spaces: List[ParkingSpaceRecord],
    nodes: List[RoadNodeRecord],
    segments: List[RoadSegmentRecord],
    hough_line_count: int,
) -> Tuple[bool, str]:
    """Evaluate structural quality of automatic CV bay and road extraction."""
    if not spaces:
        return False, "Low detection confidence: 0 parking spaces detected inside AOI."
    if len(spaces) < 6:
        return False, f"Low detection confidence: only {len(spaces)} parking spaces detected (< 6)."
    if len(segments) < 2:
        return False, f"Low detection confidence: only {len(segments)} road links constructed."
    if hough_line_count < 8:
        return False, f"Low detection confidence: sparse bay paint lines ({hough_line_count} Hough lines)."
    node_ids = {n.node_id for n in nodes}
    unlinked = [s.space_id for s in spaces if s.access_node_id not in node_ids]
    if unlinked:
        return False, f"Low detection confidence: {len(unlinked)} bays lack valid road access nodes."
    return True, "High confidence"


def _validate_facility_graph(
    spaces: List[ParkingSpaceRecord],
    nodes: List[RoadNodeRecord],
    segments: List[RoadSegmentRecord],
    entry_node: str,
    exit_node: str,
    aoi_dimensions: Tuple[int, int],
) -> Tuple[nx.DiGraph, int, int]:
    """Verify extracted spaces & NetworkX road graph form a connected traversable facility."""
    if not spaces:
        raise ValueError("Invalid facility layout: no parking spaces available.")
    if not nodes or not segments:
        raise ValueError("Invalid facility layout: road network nodes or segments missing.")

    aw, ah = aoi_dimensions
    if aw <= 0 or ah <= 0:
        raise ValueError(f"Invalid AOI dimensions: {aoi_dimensions}")

    for sp in spaces:
        cx, cy = sp.centroid
        if not (-20.0 <= cx <= aw + 20.0 and -20.0 <= cy <= ah + 20.0):
            raise ValueError(
                f"Space {sp.space_id} centroid {sp.centroid} falls outside AOI ({aw}x{ah})."
            )

    graph, _, _, _, _ = build_networkx_from_facility(spaces, nodes, segments)
    if entry_node not in graph or exit_node not in graph:
        raise ValueError(f"Road graph missing entry ({entry_node}) or exit ({exit_node}) node.")
    if not nx.has_path(graph, entry_node, exit_node):
        raise ValueError("Invalid facility road network: no traversable path from ENTRANCE to EXIT.")

    reachable_bays = sum(1 for sp in spaces if sp.space_id in graph and nx.has_path(graph, entry_node, sp.space_id))
    if reachable_bays == 0:
        raise ValueError("Invalid facility road network: 0 parking spaces reachable from ENTRANCE.")

    return graph, graph.number_of_nodes(), graph.number_of_edges()


def _render_infrastructure_overlay(
    aoi_bgr: np.ndarray,
    spaces: List[ParkingSpaceRecord],
    nodes: List[RoadNodeRecord],
    segments: List[RoadSegmentRecord],
) -> np.ndarray:
    """Render detected parking bays, bay IDs, and road links onto an AOI copy."""
    vis = aoi_bgr.copy()
    for sp in spaces:
        pts = np.round(np.array(sp.polygon)).astype(np.int32)
        col = (60, 75, 240) if sp.static_occupancy.upper() == "OCCUPIED" else (40, 210, 110)
        cv2.polylines(vis, [pts], True, col, 2, cv2.LINE_AA)
        cv2.circle(vis, (int(sp.centroid[0]), int(sp.centroid[1])), 3, col, -1)
        cv2.putText(
            vis,
            sp.space_id,
            (int(sp.centroid[0]) - 14, int(sp.centroid[1]) - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    node_map = {n.node_id: n.pos for n in nodes}
    for seg in segments:
        if seg.u in node_map and seg.v in node_map:
            p1, p2 = node_map[seg.u], node_map[seg.v]
            cv2.line(vis, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (255, 195, 50), 2)
    return vis


def probe_webcam(camera_index: int = config.CAMERA_INDEX) -> Tuple[bool, str]:
    """Attempt to open and read one frame from the configured webcam cleanly."""
    cap = None
    try:
        cap = open_webcam(camera_index=camera_index)
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            return False, f"Webcam {camera_index} opened but returned an empty frame."
        return True, f"Webcam {camera_index} ready ({frame.shape[1]}x{frame.shape[0]})."
    except Exception as exc:
        return False, str(exc)
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


def resolve_video_source(
    camera_index: int = config.CAMERA_INDEX,
    video_path: Optional[Path] = None,
    no_webcam: bool = False,
    allow_prompt: bool = True,
    probe_fn: Optional[Callable[[int], Tuple[bool, str]]] = None,
    input_fn: Callable[[str], str] = input,
) -> VideoSourceResolution:
    """Resolve camera, test-video file, or offline simulation fallback gracefully."""
    if video_path is not None:
        vpath = Path(video_path)
        if not vpath.exists():
            raise FileNotFoundError(f"Video file not found: {vpath}")
        cap = cv2.VideoCapture(str(vpath))
        opened = bool(cap.isOpened())
        cap.release()
        if not opened:
            raise RuntimeError(f"Unable to open video file: {vpath}")
        return VideoSourceResolution(
            use_webcam=True,
            video_path=vpath,
            proceed=True,
            mode_label=f"Video Stream ({vpath.name})",
        )

    if no_webcam:
        return VideoSourceResolution(
            use_webcam=False,
            video_path=None,
            proceed=True,
            mode_label="Offline Simulation Mode",
            notice="Running without webcam (--no-webcam selected).",
        )

    prober = probe_fn if probe_fn is not None else probe_webcam
    ok, msg = prober(camera_index)
    if ok:
        return VideoSourceResolution(
            use_webcam=True,
            video_path=None,
            proceed=True,
            mode_label=f"Live Webcam (index {camera_index})",
            notice=msg,
        )

    print(f"  [WARN] Webcam unavailable: {msg}")
    if not allow_prompt:
        print("  -> Switching automatically to Offline Simulation Mode.")
        return VideoSourceResolution(
            use_webcam=False,
            video_path=None,
            proceed=True,
            mode_label="Offline Simulation Mode (Auto Fallback)",
            notice=msg,
        )

    try:
        ans = input_fn("  Webcam unavailable. Continue in Offline Simulation Mode? [Y/n]: ").strip().lower()
    except EOFError:
        ans = "y"
    if ans in ("", "y", "yes"):
        return VideoSourceResolution(
            use_webcam=False,
            video_path=None,
            proceed=True,
            mode_label="Offline Simulation Mode",
            notice=msg,
        )
    return VideoSourceResolution(
        use_webcam=False,
        video_path=None,
        proceed=False,
        mode_label="Cancelled",
        notice="User declined offline fallback while webcam is unavailable.",
    )


def select_aerial_image_interactive(
    input_fn: Callable[[str], str] = input,
    preview_gui: bool = True,
    original_file: Optional[Path] = None,
    source_meta_file: Optional[Path] = None,
    aruco_file: Optional[Path] = None,
    aoi_file: Optional[Path] = None,
    aoi_config_file: Optional[Path] = None,
    layout_file: Optional[Path] = None,
    road_file: Optional[Path] = None,
    facility_meta_file: Optional[Path] = None,
    archive_root: Optional[Path] = None,
    browse_fn: Optional[Callable[[], Optional[Path]]] = None,
) -> Tuple[str, Optional[AerialImageInfo]]:
    """
    Present the 4-option Aerial Photograph Selection interface every time Option 2
    is selected, ensuring new images are validated, previewed, archived, and
    never accidentally reuse stale facility JSONs.

    Returns: (action, AerialImageInfo_or_None) where action is one of:
      'use_cached', 'reselect_aoi', 'new_image', 'cancel'
    """
    original_file = Path(original_file or config.AERIAL_ORIGINAL_FILE)
    source_meta_file = Path(source_meta_file or config.AERIAL_SOURCE_META_FILE)
    aruco_file = Path(aruco_file or config.AERIAL_ARUCO_FILE)
    aoi_file = Path(aoi_file or config.AERIAL_AOI_FILE)
    aoi_config_file = Path(aoi_config_file or config.AOI_CONFIG_FILE)
    layout_file = Path(layout_file or config.PARKING_LAYOUT_FILE)
    road_file = Path(road_file or config.ROAD_NETWORK_FILE)
    facility_meta_file = Path(facility_meta_file or config.FACILITY_META_FILE)

    while True:
        print("\n" + "-" * 64)
        print("  AERIAL PHOTOGRAPH SELECTION")
        print("-" * 64)
        print("  1. Use the previously loaded photograph")
        print("  2. Select a new aerial photograph")
        print("  3. Browse and upload an aerial photograph from the computer")
        print("  4. Cancel and return to the main menu")
        print("-" * 64)

        try:
            choice = input_fn("Select aerial image option (1-4): ").strip()
        except (EOFError, KeyboardInterrupt):
            return "cancel", None

        if choice == "4":
            return "cancel", None

        if choice == "1":
            info = get_aerial_image_info(original_path=original_file, meta_path=source_meta_file)
            if not info.is_valid:
                print(f"  [WARN] No valid previously loaded photograph ({info.message}). Please select option 2 or 3.")
                continue
            print(
                f"  Active photograph: {info.path.name} ({info.width}x{info.height} px, "
                f"AR={info.aspect_ratio}, sharpness={info.sharpness_laplacian_var})"
            )
            cur_hash = compute_file_sha256(original_file)
            meta = load_facility_metadata(facility_meta_file)
            has_cache = bool(
                meta
                and meta.get("source_image_sha256") == cur_hash
                and aoi_file.exists()
                and layout_file.exists()
                and road_file.exists()
                and aoi_config_file.exists()
            )
            if has_cache:
                print(
                    f"  Saved layout ready: {meta.get('space_count', '?')} bays | "
                    f"Workflow: {meta.get('workflow_used', 'Previous CV extraction')}"
                )
                try:
                    act = input_fn(
                        "  Press [Enter] to continue with saved layout, or [R] to re-select AOI & re-run CV stages: "
                    ).strip().lower()
                except (EOFError, KeyboardInterrupt):
                    return "cancel", None
                if act == "r":
                    return "reselect_aoi", info
                return "use_cached", info
            return "reselect_aoi", info

        if choice in ("2", "3"):
            chosen_path: Optional[Path] = None
            if choice == "3":
                picker = browse_fn if browse_fn is not None else browse_aerial_image_dialog
                chosen_path = picker()
                if chosen_path is None:
                    raw = input_fn("  No file chosen via dialog. Enter image path (or Enter to go back): ").strip()
                    if not raw:
                        continue
                    chosen_path = Path(raw.strip('"').strip("'"))
            else:
                raw = input_fn("  Enter full path to aerial photograph: ").strip()
                if not raw:
                    continue
                chosen_path = Path(raw.strip('"').strip("'"))

            ok, img, msg = validate_aerial_image(chosen_path)
            if not ok or img is None:
                print(f"  [INVALID IMAGE] {msg}")
                continue

            h, w = img.shape[:2]
            sharp = float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            print(f"  [VALIDATED] {chosen_path.name}")
            print(f"    Dimensions : {w} x {h} px (Aspect Ratio: {w / max(1.0, float(h)):.2f})")
            print(f"    Sharpness  : Laplacian var = {sharp:.1f}")
            print("    Suitability: Passes resolution (>= 640x420) and contrast checks for bay/road CV.")

            if preview_gui:
                confirmed = show_aerial_preview(
                    img,
                    info_lines=[
                        f"Selected: {chosen_path.name} | Resolution: {w}x{h} px (Sharpness={sharp:.1f})",
                        "Validated suitable for parking CV | [ENTER/SPACE] Confirm New Photo | [Q] Cancel",
                    ],
                )
                if not confirmed:
                    print("  Image selection cancelled by user; previous photograph kept untouched.")
                    continue

            # Preserve previous facility configuration cleanly before overwriting with new image
            snap_dir = archive_facility_configuration(
                archive_root=archive_root,
                files_to_save=(
                    original_file,
                    aruco_file,
                    aoi_file,
                    source_meta_file,
                    aoi_config_file,
                    layout_file,
                    road_file,
                    facility_meta_file,
                ),
            )
            if snap_dir is not None:
                print(f"  [ARCHIVED] Previous facility configuration preserved at: {snap_dir}")

            # Ensure zero stale AOI, ArUco, layout, or road reuse from the previous image
            clear_derived_facility_files(
                derived_files=(
                    aruco_file,
                    aoi_file,
                    aoi_config_file,
                    layout_file,
                    road_file,
                    facility_meta_file,
                )
            )

            info = import_aerial_image(
                chosen_path,
                source_name=f"User-selected ({chosen_path.name})",
                license_name="User-provided",
                dest_path=original_file,
                meta_path=source_meta_file,
            )
            print(f"  [IMPORTED] Ready as new active photo ({info.width}x{info.height} px).")
            return "new_image", info

        print("  Invalid selection. Please enter 1, 2, 3, or 4.")


def prepare_aerial_facility(
    original_file: Optional[Path] = None,
    aruco_file: Optional[Path] = None,
    aoi_file: Optional[Path] = None,
    aoi_config_file: Optional[Path] = None,
    layout_file: Optional[Path] = None,
    road_file: Optional[Path] = None,
    meta_file: Optional[Path] = None,
    facility_markers_dir: Optional[Path] = None,
    vehicle_markers_dir: Optional[Path] = None,
    legacy_markers_dir: Optional[Path] = None,
    ref_ids: Tuple[int, int, int, int] = config.REFERENCE_MARKER_IDS,
    force_reprocess: bool = False,
    interactive_low_conf: bool = True,
    interactive_workflow: bool = False,
    is_new_image: bool = False,
    force_aoi_reselect: bool = False,
    aoi_corners: Optional[Sequence[Tuple[float, float]]] = None,
    show_cv_stages: bool = False,
    input_fn: Callable[[str], str] = input,
) -> AerialPipelineResult:
    """
    Execute stages [1/8]..[6/8] for Aerial Digital Twin — Automatic Mode.

    Supports both:
      - Workflow A: Direct physical ArUco reference marker detection (40-43) in original image
      - Workflow B: Interactive 4-corner selection + digital marker embedding on a copy +
                    OpenCV ArUco detection on that copy + interior AOI extraction
    """
    original_file = Path(original_file or config.AERIAL_ORIGINAL_FILE)
    aruco_file = Path(aruco_file or config.AERIAL_ARUCO_FILE)
    aoi_file = Path(aoi_file or config.AERIAL_AOI_FILE)
    aoi_config_file = Path(aoi_config_file or config.AOI_CONFIG_FILE)
    layout_file = Path(layout_file or config.PARKING_LAYOUT_FILE)
    road_file = Path(road_file or config.ROAD_NETWORK_FILE)
    meta_file = Path(meta_file or config.FACILITY_META_FILE)
    facility_markers_dir = Path(facility_markers_dir or config.FACILITY_MARKERS_DIR)
    vehicle_markers_dir = Path(vehicle_markers_dir or config.VEHICLE_MARKERS_DIR)
    legacy_markers_dir = Path(legacy_markers_dir) if legacy_markers_dir is not None else config.MARKERS_DIR

    regenerated: List[str] = []
    preserved_backup_dir: Optional[Path] = None
    low_conf_warn: Optional[str] = None

    # [1/8] Load configured aerial photograph
    print("[1/8] Loading aerial photograph...")
    if not original_file.exists():
        raise FileNotFoundError(
            f"Aerial photograph not found at {original_file}. Please select a valid facility image."
        )
    src_sha256 = compute_file_sha256(original_file)
    print(f"      Loaded {original_file.name} (SHA-256: {src_sha256[:12]}...)")

    # [2/8] Validate facility image & compare against cached metadata
    print("[2/8] Validating facility image...")
    ok_img, orig_img, img_msg = validate_aerial_image(original_file)
    if not ok_img or orig_img is None:
        raise ValueError(f"Invalid facility image: {img_msg}")
    orig_h, orig_w = orig_img.shape[:2]

    meta = load_facility_metadata(meta_file)
    cached_sha = str(meta.get("source_image_sha256", "")) if meta else ""
    validated_by_user = bool(meta.get("validated_by_user", False)) if meta else False
    source_changed = bool(is_new_image or (cached_sha and cached_sha != src_sha256))

    if source_changed:
        print("      Source aerial photograph is new/changed — full regeneration active.")
        if validated_by_user and not is_new_image:
            preserved_backup_dir = _archive_manual_annotations(layout_file, road_file, meta_file)
            if preserved_backup_dir is not None:
                print(f"      Preserved previous manual annotations -> {preserved_backup_dir}")
        validated_by_user = False
    else:
        print(f"      {img_msg}")

    # [3/8] Ensure/detect facility reference ArUco markers (IDs 40-43)
    print("[3/8] Detecting facility reference markers...")
    ref_paths = _expected_facility_marker_paths(facility_markers_dir, ref_ids)
    if force_reprocess or force_aoi_reselect or any(not p.exists() for p in ref_paths):
        generate_facility_reference_markers(ref_ids=ref_ids, output_dir=facility_markers_dir)
        regenerated.append("facility_markers")

    # Determine whether cached AOI & layout can be cleanly reused
    need_aoi_extract = (
        force_reprocess
        or source_changed
        or force_aoi_reselect
        or aoi_corners is not None
        or not aoi_file.exists()
        or not aoi_config_file.exists()
        or not aruco_file.exists()
    )
    if not need_aoi_extract:
        try:
            aoi_cfg = json_read_safe(aoi_config_file)
            if not aoi_cfg or list(aoi_cfg.get("original_dimensions", [])) != [orig_w, orig_h]:
                need_aoi_extract = True
        except Exception:
            need_aoi_extract = True

    aoi_res: Optional[AOIExtractionResult] = None
    workflow_used = str(meta.get("workflow_used", "")) if meta and not source_changed else ""
    markers_embedded: bool = bool(meta.get("markers_digitally_embedded", True)) if meta and not source_changed else True
    selected_boundary: List[Tuple[float, float]] = []
    aruco_img_vis: Optional[np.ndarray] = None
    detection_vis: Optional[np.ndarray] = None
    detected_ref_count = 4

    if need_aoi_extract:
        # ALWAYS inspect untouched original photo first -> distinguishes Workflow A vs Workflow B!
        det_map_orig, det_orig_ids, miss_orig_ids, orig_det_vis = detect_reference_markers(
            orig_img,
            ref_ids=ref_ids,
            workflow_banner="Workflow A Check (Original Image)",
        )
        if len(det_orig_ids) == 4:
            print(
                f"      [WORKFLOW A] Detected 4/4 physical ArUco markers {det_orig_ids} directly in original photograph."
            )
            aoi_res = extract_aoi_workflow_a(
                orig_img,
                aruco_image_path=aruco_file,
                out_aoi_path=aoi_file,
                out_config_path=aoi_config_file,
                ref_ids=ref_ids,
            )
            regenerated.append("workflow_a_physical_aoi")
        else:
            if len(det_orig_ids) > 0:
                print(
                    f"      [WARN] Incomplete physical markers in original photograph: "
                    f"detected {len(det_orig_ids)}/4 (found={det_orig_ids}, missing={miss_orig_ids})."
                )
                if interactive_workflow:
                    if show_cv_stages:
                        show_aerial_preview(
                            orig_det_vis,
                            title="Incomplete Physical Reference Markers Detected",
                            info_lines=[
                                f"Detected {len(det_orig_ids)}/4 physical markers: found={det_orig_ids}, missing={miss_orig_ids}",
                                "Press [ENTER] to choose next action in terminal, or [Q] to abort",
                            ],
                        )
                    choice_inc = input_fn(
                        "      [1] Continue with Workflow B (manual region + embed 4 digital markers) or [2] Abort: "
                    ).strip()
                    if choice_inc != "1":
                        raise RuntimeError(
                            f"Aborted due to incomplete physical markers ({len(det_orig_ids)}/4: missing {miss_orig_ids})."
                        )
                else:
                    raise RuntimeError(
                        f"Incomplete physical reference markers in photograph: "
                        f"detected {len(det_orig_ids)}/4 (found={det_orig_ids}, missing={miss_orig_ids})."
                    )
            else:
                print(
                    "      [WORKFLOW B] Original photograph contains 0 physical reference markers (40-43)."
                )

            if aoi_corners is not None:
                boundary_quad = _order_quad_points(aoi_corners)
            elif interactive_workflow:
                print("      Opening interactive parking facility corner selector...")
                boundary_quad = interactive_quad_selector(orig_img)
                if boundary_quad is None:
                    return AerialPipelineResult(
                        reused_cache=False,
                        source_changed=source_changed,
                        source_sha256=src_sha256,
                        user_cancelled=True,
                    )
            else:
                boundary_quad = default_aoi_quad_for_image(orig_w, orig_h)

            print("      Generating/embedding 4 ArUco markers onto processed copy & detecting IDs 40-43...")
            aoi_res = extract_aoi_workflow_b(
                orig_img,
                boundary_quad,
                aruco_image_path=aruco_file,
                out_aoi_path=aoi_file,
                out_config_path=aoi_config_file,
                facility_markers_dir=facility_markers_dir,
                ref_ids=ref_ids,
            )
            regenerated.extend(["aruco_embedded_image", "aoi_extraction"])

        if not aoi_res.success:
            raise RuntimeError(
                f"AOI extraction failed (detected {len(aoi_res.detected_marker_ids)}/4; "
                f"missing={aoi_res.missing_marker_ids}): {aoi_res.message}"
            )
        workflow_used = aoi_res.workflow_used
        markers_embedded = aoi_res.markers_digitally_embedded
        selected_boundary = list(aoi_res.selected_boundary_corners)
        detection_vis = aoi_res.detection_vis
        aruco_img_vis = cv2.imread(str(aruco_file))
        detected_ref_count = len(aoi_res.detected_marker_ids)
        print(f"      {workflow_used} | Verified {detected_ref_count}/4 markers {aoi_res.detected_marker_ids}.")
    else:
        aruco_img_vis = cv2.imread(str(aruco_file))
        aoi_cfg = json_read_safe(aoi_config_file) or {}
        if not workflow_used:
            workflow_used = str(
                aoi_cfg.get("workflow_used", "Workflow B: Digitally Embedded ArUco Markers (Processed Copy)")
            )
        markers_embedded = bool(aoi_cfg.get("markers_digitally_embedded", True))
        selected_boundary = [tuple(float(v) for v in p) for p in aoi_cfg.get("selected_boundary_corners", [])]
        _, det_cached_ids, _, detection_vis = detect_reference_markers(
            aruco_img_vis if aruco_img_vis is not None else orig_img,
            ref_ids=ref_ids,
            workflow_banner=workflow_used,
        )
        detected_ref_count = len(det_cached_ids)
        print(f"      Reusing reference markers ({detected_ref_count}/4) | {workflow_used}.")

    # [4/8] Extract & load rectangular parking facility AOI
    print("[4/8] Extracting parking facility...")
    aoi_img = cv2.imread(str(aoi_file))
    if aoi_img is None:
        raise RuntimeError(f"Extracted AOI image unreadable: {aoi_file}")
    aoi_h, aoi_w = aoi_img.shape[:2]
    print(f"      AOI ready: {aoi_w}x{aoi_h} px ({aoi_res.extraction_mode if aoi_res else 'cached'})")

    # [5/8] Detect parking spaces, roads & static occupancy (or load validated cache)
    print("[5/8] Detecting parking spaces and roads...")
    spaces: List[ParkingSpaceRecord] = []
    nodes: List[RoadNodeRecord] = []
    segments: List[RoadSegmentRecord] = []
    entry_node = "ENTRANCE"
    exit_node = "EXIT"
    controlled_nodes = ["W_N", "W_S", "E_N", "E_S"]

    can_reuse_layout = (
        not force_reprocess
        and not source_changed
        and not force_aoi_reselect
        and aoi_corners is None
        and layout_file.exists()
        and road_file.exists()
    )
    if can_reuse_layout:
        try:
            spaces = load_parking_layout(layout_file)
            nodes, segments, entry_node, exit_node, controlled_nodes = load_road_network(road_file)
            _validate_facility_graph(spaces, nodes, segments, entry_node, exit_node, (aoi_w, aoi_h))
            label = "manually verified " if validated_by_user else "saved "
            print(f"      Loaded {label}configuration ({len(spaces)} bays, {len(segments)} road links).")
        except Exception as exc:
            print(f"      Saved facility layout invalid ({exc}) — rerunning CV detection.")
            can_reuse_layout = False

    if not can_reuse_layout:
        det = detect_parking_infrastructure(aoi_img, save_json=False)
        conf_ok, conf_msg = _assess_detection_confidence(det.spaces, det.nodes, det.segments, det.hough_line_count)
        spaces = det.spaces
        nodes = det.nodes
        segments = det.segments
        entry_node = det.entry_node
        exit_node = det.exit_node
        controlled_nodes = det.controlled_nodes

        if not conf_ok:
            low_conf_warn = conf_msg
            print(f"      [WARN] {conf_msg}")

        infra_overlay = _render_infrastructure_overlay(aoi_img, spaces, nodes, segments)

        # Make all 6 CV pipeline stages visible cleanly & offer Accept vs Edit choice
        review_action = "accept"
        if show_cv_stages and aoi_img is not None and aruco_img_vis is not None and detection_vis is not None:
            review_action = show_cv_pipeline_stages(
                orig_img,
                selected_boundary,
                aruco_img_vis,
                detection_vis,
                aoi_img,
                infra_overlay,
                workflow_used=workflow_used,
                detected_count=detected_ref_count,
                space_count=len(spaces),
                offer_review_controls=True,
            )
            if review_action == "cancel":
                return AerialPipelineResult(
                    reused_cache=False,
                    source_changed=source_changed,
                    source_sha256=src_sha256,
                    user_cancelled=True,
                )
        elif interactive_workflow:
            print("\n      Parking Space Review:")
            print("        1. Accept automatically detected parking spaces")
            print("        2. Open the annotation editor to correct them")
            rev_in = input_fn("      Choose review action (1-2, Enter=1): ").strip()
            review_action = "edit" if rev_in == "2" else "accept"
        elif not conf_ok and interactive_low_conf:
            review_action = "edit"

        if review_action == "edit":
            print("      Opening Facility Annotator to review/correct parking bays & roads...")
            if spaces and segments:
                save_parking_layout(spaces, path=layout_file)
                save_road_network(
                    nodes,
                    segments,
                    entry_node=entry_node,
                    exit_node=exit_node,
                    controlled_nodes=controlled_nodes,
                    path=road_file,
                )
            annotator = FacilityAnnotator(aoi_img)
            annotator.run_interactive()
            if layout_file.exists() and road_file.exists():
                spaces = load_parking_layout(layout_file)
                nodes, segments, entry_node, exit_node, controlled_nodes = load_road_network(road_file)
                validated_by_user = True
            else:
                spaces = annotator.spaces
                nodes = annotator.nodes
                segments = annotator.segments
                entry_node = annotator.entry_node
                exit_node = annotator.exit_node
                controlled_nodes = annotator.controlled_nodes

        regenerated.append("infrastructure_detection")
        print(f"      Detected {len(spaces)} parking bays & {len(segments)} road links inside AOI.")
    elif show_cv_stages and aruco_img_vis is not None and detection_vis is not None:
        infra_overlay = _render_infrastructure_overlay(aoi_img, spaces, nodes, segments)
        show_cv_pipeline_stages(
            orig_img,
            selected_boundary,
            aruco_img_vis,
            detection_vis,
            aoi_img,
            infra_overlay,
            workflow_used=workflow_used,
            detected_count=detected_ref_count,
            space_count=len(spaces),
            offer_review_controls=False,
        )

    # [6/8] Construct & validate NetworkX road network and persist metadata fingerprint
    print("[6/8] Constructing road network...")
    _, g_nodes, g_edges = _validate_facility_graph(
        spaces, nodes, segments, entry_node, exit_node, (aoi_w, aoi_h)
    )
    if not can_reuse_layout:
        save_parking_layout(spaces, path=layout_file)
        save_road_network(
            nodes,
            segments,
            entry_node=entry_node,
            exit_node=exit_node,
            controlled_nodes=controlled_nodes,
            path=road_file,
        )
    if not can_reuse_layout or cached_sha != src_sha256:
        save_facility_metadata(
            (aoi_w, aoi_h),
            spaces,
            segments,
            entry_node=entry_node,
            exit_node=exit_node,
            controlled_nodes=controlled_nodes,
            validated_by_user=validated_by_user,
            path=meta_file,
            source_image_path=original_file,
            source_image_sha256=src_sha256,
            source_image_dimensions=(orig_w, orig_h),
            workflow_used=workflow_used,
            markers_digitally_embedded=markers_embedded,
        )

    manager = ParkingManager.from_aerial_facility(
        allocation_mode="intelligent",
        layout_path=layout_file,
        road_path=road_file,
    )
    if len(manager.slots) != len(spaces):
        raise ValueError("ParkingManager slot count mismatch after loading aerial facility.")
    logical_seg_count = len({s.segment_id for s in segments if s.segment_id}) or len(segments)
    static_occ = sum(1 for s in spaces if s.static_occupancy.upper() == "OCCUPIED")
    static_avail = len(spaces) - static_occ
    print(
        f"      Road graph ready ({g_nodes} nodes, {g_edges} edges, {logical_seg_count} road segments | "
        f"Static aerial bays: {static_avail} available, {static_occ} occupied)."
    )

    veh_ids = list(range(config.DEFAULT_NUM_MARKERS))
    ok_roles, role_msg = validate_marker_roles(ref_ids, veh_ids)
    if not ok_roles:
        raise ValueError(role_msg)
    if any(not (vehicle_markers_dir / f"vehicle_{vid:02d}.png").exists() for vid in veh_ids):
        generate_vehicle_markers(veh_ids, vehicles_dir=vehicle_markers_dir, legacy_dir=legacy_markers_dir)
        regenerated.append("vehicle_markers")

    return AerialPipelineResult(
        reused_cache=bool(can_reuse_layout and not need_aoi_extract),
        source_changed=source_changed,
        regenerated_stages=regenerated,
        source_sha256=src_sha256,
        aoi_dimensions=(aoi_w, aoi_h),
        space_count=len(spaces),
        road_segment_count=logical_seg_count,
        static_occupied_count=static_occ,
        static_available_count=static_avail,
        validated_by_user=validated_by_user,
        low_confidence_warning=low_conf_warn,
        preserved_backup_dir=preserved_backup_dir,
        graph_nodes=g_nodes,
        graph_edges=g_edges,
        workflow_used=workflow_used,
        markers_digitally_embedded=markers_embedded,
        detected_ref_count=detected_ref_count,
    )


def json_read_safe(path: Path) -> Optional[Dict[str, object]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None


def launch_aerial_digital_twin_auto(
    camera_index: int = config.CAMERA_INDEX,
    video_path: Optional[Path] = None,
    no_webcam: bool = False,
    allow_prompt: bool = True,
    force_reprocess: bool = False,
    launch_simulator: bool = True,
    interactive_workflow: bool = False,
    input_fn: Callable[[str], str] = input,
) -> Tuple[AerialPipelineResult, VideoSourceResolution]:
    """
    Run the complete Mode 2 workflow:
      - When interactive_workflow=True: prompts aerial photo choice (1..4), supports
        Workflow A/B + interactive quad selection, displays 6 CV stages, offers Accept/Edit
      - Initializes vehicle markers/tracking & webcam/video/offline input
      - Launches Aerial Digital Twin simulator
    """
    is_new_image = False
    force_aoi = force_reprocess
    show_cv_stages = interactive_workflow

    if interactive_workflow:
        action, _ = select_aerial_image_interactive(
            input_fn=input_fn,
            preview_gui=True,
        )
        if action == "cancel":
            print("  Returning to main menu.")
            return (
                AerialPipelineResult(reused_cache=False, source_changed=False, user_cancelled=True),
                VideoSourceResolution(False, None, False, "Cancelled"),
            )
        is_new_image = (action == "new_image")
        force_aoi = (action in ("new_image", "reselect_aoi"))

    result = prepare_aerial_facility(
        force_reprocess=force_reprocess,
        interactive_low_conf=allow_prompt,
        interactive_workflow=interactive_workflow,
        is_new_image=is_new_image,
        force_aoi_reselect=force_aoi,
        show_cv_stages=show_cv_stages,
        input_fn=input_fn,
    )
    if result.user_cancelled:
        print("  Aerial pipeline cancelled before launch.")
        return result, VideoSourceResolution(False, None, False, "Cancelled")

    print("[7/8] Initializing vehicle tracking...")
    video_res = resolve_video_source(
        camera_index=camera_index,
        video_path=video_path,
        no_webcam=no_webcam,
        allow_prompt=allow_prompt,
        input_fn=input_fn,
    )
    if not video_res.proceed:
        print("      Launch cancelled by user.")
        return result, video_res
    print(f"      Input source: {video_res.mode_label} (Facility ref IDs 40-43 excluded from vehicles).")

    print("[8/8] Launching aerial digital twin...")
    if launch_simulator:
        run_aerial_simulation(
            camera_index=camera_index,
            use_webcam=video_res.use_webcam,
            video_path=video_res.video_path,
        )
    return result, video_res
