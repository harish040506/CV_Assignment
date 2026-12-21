"""
Unified Computer Vision Monitoring Interface (CLI & Simulator Side Viewer).

Provides clean, uncluttered selectable full-resolution inspection tabs plus
a compact overview dashboard demonstrating EVERY CV technique in the pipeline:
  [0] Overview Grid (AOI Markers, Extraction, Bays+Roads, Webcam+Tracks+Flow+MOG2)
  [1] Original Aerial Photograph & 4 AOI Reference Markers (IDs 40-43)
  [2] Extracted Parking AOI & Boundary Verification
  [3] Parking Space & Road CV Detection (Top-Hat, Canny, Hough, Polygons)
  [4] Live Camera / Test Video (ArUco, 3D Axes, Kalman Tracks, LK Optical Flow, MOG2)
  [5] Occupancy Classification (Static Aerial Photo vs Live Cam ROI vs Unknown)
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.aoi_detector import detect_and_extract_aoi
from src.facility_data_manager import load_parking_layout, load_road_network
from src.marker_detector import PREPROCESS_MODES, PreprocessConfig, VehicleMarkerDetector, open_webcam
from src.motion_analyzer import MotionAnalyzer
from src.parking_space_detector import detect_parking_infrastructure
from src.pose_estimator import PoseEstimator
from src.spatial_mapper import SpatialMapper
from src.vehicle_tracker import VehicleTracker


def _fit_panel(img: np.ndarray, pw: int, ph: int, title: str, subtitle: str = "") -> np.ndarray:
    canvas = np.full((ph, pw, 3), (15, 22, 36), dtype=np.uint8)
    if img is not None and img.size > 0:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
        ih, iw = bgr.shape[:2]
        top_pad = 28
        avail_h = ph - top_pad - 6
        scale = min((pw - 8) / max(1.0, float(iw)), avail_h / max(1.0, float(ih)))
        nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        ox = (pw - nw) // 2
        oy = top_pad + (avail_h - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized

    cv2.rectangle(canvas, (0, 0), (pw, 26), (12, 18, 30), -1)
    cv2.putText(canvas, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (56, 189, 248), 1, cv2.LINE_AA)
    if subtitle:
        cv2.putText(canvas, subtitle, (pw - 175, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 215, 230), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 0), (pw - 1, ph - 1), (38, 52, 77), 1)
    return canvas


def build_aerial_infrastructure_stages() -> Dict[str, np.ndarray]:
    """Build labeled OpenCV visualizations of all aerial CV stages from disk artifacts."""
    stages: Dict[str, np.ndarray] = {}

    orig = cv2.imread(str(config.AERIAL_ORIGINAL_FILE))
    if orig is not None:
        stages["aerial_original"] = orig

    aruco_img = cv2.imread(str(config.AERIAL_ARUCO_FILE))
    if aruco_img is not None:
        aoi_res = detect_and_extract_aoi(aruco_image=aruco_img, aruco_image_path=config.AERIAL_ARUCO_FILE)
        if aoi_res.annotated_preview is not None:
            stages["aoi_markers"] = aoi_res.annotated_preview
        else:
            stages["aoi_markers"] = aruco_img

    aoi_img = cv2.imread(str(config.AERIAL_AOI_FILE))
    if aoi_img is not None:
        stages["aoi_extracted"] = aoi_img
        det_res = detect_parking_infrastructure(aoi_img, save_json=False)
        stages["tophat_binary"] = det_res.stage_frames["tophat_binary"]
        stages["canny_edges"] = det_res.stage_frames["canny_edges"]
        stages["hough_lines"] = det_res.stage_frames["hough_lines"]
        stages["cv_detected"] = det_res.stage_frames["detected_overlay"]

        # Annotated confirmed ground-truth / operational overlay
        corr = aoi_img.copy()
        if config.PARKING_LAYOUT_FILE.exists() and config.ROAD_NETWORK_FILE.exists():
            spaces = load_parking_layout()
            nodes, segments, _, _, _ = load_road_network()
            n_map = {n.node_id: n.pos for n in nodes}
            for sp in spaces:
                pts = np.round(np.array(sp.polygon)).astype(np.int32)
                st = sp.static_occupancy.upper()
                col = (60, 75, 240) if st == "OCCUPIED" else ((140, 155, 175) if st == "UNKNOWN" else (40, 210, 110))
                cv2.polylines(corr, [pts], True, col, 2, cv2.LINE_AA)
                cv2.putText(corr, sp.space_id, (int(sp.centroid[0]) - 14, int(sp.centroid[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)
            for seg in segments:
                if seg.u in n_map and seg.v in n_map:
                    p1, p2 = n_map[seg.u], n_map[seg.v]
                    scol = (40, 40, 240) if seg.blocked else (255, 195, 50)
                    cv2.line(corr, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), scol, 2)
        stages["annotated_layout"] = corr

    return stages


def _build_telemetry_panel(telemetry: Optional[Dict[str, object]]) -> np.ndarray:
    """Render full live CV tracking, spatial calibration, parking verification & lifecycle dashboard."""
    pw, ph = 1260, 580
    panel = np.full((ph, pw, 3), (14, 20, 34), dtype=np.uint8)
    t = telemetry or {}

    cam_conn = bool(t.get("webcam_attached")) and bool(t.get("cam_active"))
    has_homog = bool(t.get("has_homography"))
    tracks = t.get("tracks") or {}
    vehicles = t.get("vehicles") or []
    alerts = t.get("alerts") or []
    lifecycles = t.get("lifecycles") or []

    # Top status badge strip
    badges = [
        ("CAMERA CONNECTED" if cam_conn else "CAMERA DISCONNECTED", (34, 197, 94) if cam_conn else (80, 90, 235)),
        ("CALIBRATION VALID" if has_homog else "AUTO-CAL SCANNING", (34, 197, 94) if has_homog else (20, 175, 245)),
        ("TRACKING ACTIVE" if tracks else "TRACKING IDLE", (248, 189, 56) if tracks else (140, 155, 175)),
    ]
    if any(getattr(v, "parking_verification_state", "") == "PARKING_MISMATCH" for v in vehicles) or alerts:
        badges.append(("PARKING MISMATCH", (70, 70, 240)))
    elif any(getattr(v, "parking_verification_state", "") == "CV_PARKED_VERIFIED" for v in vehicles):
        badges.append(("PARKING VERIFIED", (34, 197, 94)))
    elif any(getattr(v, "parking_verification_state", "") in ("PARKING_PENDING", "ENTERING_SLOT") for v in vehicles):
        badges.append(("PARKING PENDING", (20, 175, 245)))
    if any(getattr(v, "parking_verification_state", "") == "DEPARTING" for v in vehicles) or lifecycles:
        badges.append(("VEHICLE EXIT CONFIRMED", (248, 189, 56)))

    bx = 16
    for txt, bgr_col in badges:
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        bw = tw + 18
        cv2.rectangle(panel, (bx, 12), (bx + bw, 38), (24, 34, 54), -1)
        cv2.rectangle(panel, (bx, 12), (bx + bw, 38), bgr_col, 1)
        cv2.putText(panel, txt, (bx + 9, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, bgr_col, 1, cv2.LINE_AA)
        bx += bw + 10

    # Spatial Mapping Card
    cv2.rectangle(panel, (16, 48), (pw - 16, 108), (20, 30, 48), -1)
    cv2.rectangle(panel, (16, 48), (pw - 16, 108), (50, 70, 100), 1)
    cam_res = t.get("cam_res")
    aoi_dims = t.get("aoi_dims")
    err = t.get("reproj_err_px", float("inf"))
    err_s = f"{err:.2f}px" if isinstance(err, (int, float)) and np.isfinite(err) else "N/A"
    cv2.putText(
        panel,
        f"SPATIAL MAPPING: Homog={'VALID' if has_homog else 'INVALID'} | CamRes={cam_res} | AOI={aoi_dims} | ReprojErr={err_s} | {str(t.get('cal_msg', ''))[:42]}",
        (28, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (240, 245, 250),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"3D Calibration: {'LOADED' if t.get('has_3d_cal') else 'NOT LOADED'} | Alerts: {alerts[0][:65] if alerts else 'None'}",
        (28, 96),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (80, 90, 240) if alerts else (160, 180, 200),
        1,
        cv2.LINE_AA,
    )

    # Vehicle Tracking & Verification Table
    cv2.rectangle(panel, (16, 118), (pw - 16, 388), (20, 30, 48), -1)
    cv2.rectangle(panel, (16, 118), (pw - 16, 388), (50, 70, 100), 1)
    cv2.putText(
        panel,
        "LIVE VEHICLE TRACKING & PARKING VERIFICATION (Veh/ArUco | State | CamXY | AOI XY | Head/Spd/Stab | Slot Obs/Asg | Verification & Checks)",
        (26, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (56, 189, 248),
        1,
        cv2.LINE_AA,
    )
    y = 166
    shown = 0
    for v in vehicles[:7]:
        cam_c = f"({v.cv_cam_center[0]:.0f},{v.cv_cam_center[1]:.0f})" if v.cv_cam_center else "--"
        aoi_c = f"({v.cv_aoi_center[0]:.0f},{v.cv_aoi_center[1]:.0f})" if v.cv_aoi_center else "--"
        hdg = f"{v.cv_heading_deg:+.0f}d" if v.cv_heading_deg is not None else "--"
        line = (
            f"{v.display_label}(A{v.aruco_marker_id:02d}) | {v.cv_track_state[:9]:9s} | {cam_c:11s} | {aoi_c:11s} | "
            f"H:{hdg} V:{v.cv_speed_px:.0f}px/s C:{int(v.cv_confidence*100)}% | "
            f"Asg:{v.assigned_slot_id} Obs:{v.observed_slot_id or '--'} | {v.parking_manoeuvre_stage[:14]} "
            f"[Pos:{'OK' if v.cv_pos_valid else 'NO'} Ori:{'OK' if v.cv_angle_valid else 'NO'} Cnt:{int(v.cv_footprint_containment*100)}%]"
        )
        col = (70, 80, 240) if v.parking_verification_state in ("PARKING_MISMATCH", "PARKING_REJECTED") else ((60, 210, 120) if v.parking_verification_state == "CV_PARKED_VERIFIED" else (235, 242, 250))
        cv2.putText(panel, line[:132], (26, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        y += 28
        shown += 1
    if shown == 0:
        for mid, tr in list(tracks.items())[:7]:
            cam_c = f"({tr.current_center[0]:.0f},{tr.current_center[1]:.0f})"
            aoi_c = f"({tr.facility_pos[0]:.0f},{tr.facility_pos[1]:.0f})" if tr.facility_pos else "--"
            line = f"Marker {mid:02d} | {tr.track_state:9s} | Cam:{cam_c:11s} | AOI:{aoi_c:11s} | H:{tr.marker_heading_cam_deg:+.0f}d | {tr.speed_px_per_sec:.0f}px/s | St:{tr.is_stationary}"
            cv2.putText(panel, line, (26, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (220, 230, 240), 1, cv2.LINE_AA)
            y += 28

    # Lifecycle History Card
    cv2.rectangle(panel, (16, 398), (pw - 16, ph - 12), (20, 30, 48), -1)
    cv2.rectangle(panel, (16, 398), (pw - 16, ph - 12), (50, 70, 100), 1)
    cv2.putText(panel, "VEHICLE LIFECYCLE HISTORY (Entry | Slot | Park Confirmed | Exit | Duration)", (26, 422), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (56, 189, 248), 1, cv2.LINE_AA)
    ly = 448
    for rec in lifecycles[:4]:
        ltxt = f"{rec.get('label')} -> {rec.get('slot_id')} | In:{rec.get('entry_ts')} | Park:{rec.get('park_ts')} | Out:{rec.get('exit_ts')} | Dur:{rec.get('duration_s')}s ({rec.get('mode')})"
        cv2.putText(panel, ltxt, (26, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (225, 235, 245), 1, cv2.LINE_AA)
        ly += 26
    return panel


def render_cv_monitor_tab(
    tab_idx: int,
    aerial_stages: Dict[str, np.ndarray],
    live_frame: Optional[np.ndarray] = None,
    live_comp: Optional[np.ndarray] = None,
    live_flow: Optional[np.ndarray] = None,
    live_fg: Optional[np.ndarray] = None,
    occ_summary_text: str = "",
    telemetry: Optional[Dict[str, object]] = None,
) -> np.ndarray:
    """
    Render one clean non-cluttered CV Monitor frame (1260x660) for tab 0..6.
    """
    w, h = 1260, 660
    placeholder = np.full((360, 640, 3), (19, 28, 46), dtype=np.uint8)
    cv2.putText(placeholder, "Source Unavailable (Offline / Test Mode)", (70, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (148, 163, 184), 2)

    cam_orig = live_frame if live_frame is not None else placeholder
    cam_comp = live_comp if live_comp is not None else cam_orig
    cam_flow = live_flow if live_flow is not None else placeholder
    cam_fg = live_fg if live_fg is not None else placeholder

    if tab_idx == 1:
        top = np.hstack([
            _fit_panel(aerial_stages.get("aerial_original", placeholder), 630, 580, "1A. Original Aerial Photograph (Preserved)", "Unmodified Input"),
            _fit_panel(aerial_stages.get("aoi_markers", placeholder), 630, 580, "1B. 4 Reference Markers (IDs 40-43) & AOI Quad", "DICT_4X4_50"),
        ])
    elif tab_idx == 2:
        top = np.hstack([
            _fit_panel(aerial_stages.get("aoi_markers", placeholder), 630, 580, "2A. Full Scene with Detected AOI Boundary", "Corners + IDs"),
            _fit_panel(aerial_stages.get("aoi_extracted", placeholder), 630, 580, "2B. Extracted Parking Facility AOI", "Only AOI Analyzed"),
        ])
    elif tab_idx == 3:
        r1 = np.hstack([
            _fit_panel(aerial_stages.get("tophat_binary", placeholder), 420, 290, "3A. Top-Hat White Stripe Mask", "CLAHE + Morph"),
            _fit_panel(aerial_stages.get("hough_lines", placeholder), 420, 290, "3B. Hough Transform Divider Segments", "cv2.HoughLinesP"),
            _fit_panel(aerial_stages.get("canny_edges", placeholder), 420, 290, "3C. Canny Edge Map", "Interior Features"),
        ])
        r2 = np.hstack([
            _fit_panel(aerial_stages.get("cv_detected", placeholder), 630, 290, "3D. Automated CV Parking + Road Detection", "Raw CV Output"),
            _fit_panel(aerial_stages.get("annotated_layout", placeholder), 630, 290, "3E. Verified Annotated Layout & Road Graph", "Saved JSON"),
        ])
        top = np.vstack([r1, r2])
    elif tab_idx == 4:
        r1 = np.hstack([
            _fit_panel(cam_orig, 630, 290, "4A. Live Webcam / Video Feed", "Raw Acquisition"),
            _fit_panel(cam_comp, 630, 290, "4B. ArUco IDs, 3D Axes & Kalman Tracks", "Identity + Tracking"),
        ])
        r2 = np.hstack([
            _fit_panel(cam_flow, 630, 290, "4C. Lucas-Kanade Optical Flow Vectors", "Motion Estimation (Not ID)"),
            _fit_panel(cam_fg, 630, 290, "4D. MOG2 Background Subtraction Mask", "Foreground Blobs"),
        ])
        top = np.vstack([r1, r2])
    elif tab_idx == 5:
        top = np.hstack([
            _fit_panel(aerial_stages.get("annotated_layout", placeholder), 630, 580, "5A. Static Aerial Photo Occupancy (AVAILABLE/OCCUPIED)", occ_summary_text),
            _fit_panel(cam_comp, 630, 580, "5B. Live Camera Marker & ROI Occupancy Stream", "Temporal Confirmation"),
        ])
    elif tab_idx == 6:
        top = _build_telemetry_panel(telemetry)
    else:
        # Tab 0: Clean 2x3 Executive Overview Grid
        r1 = np.hstack([
            _fit_panel(aerial_stages.get("aoi_markers", placeholder), 420, 290, "1. AOI Reference Markers (40-43)", "Quad Detection"),
            _fit_panel(aerial_stages.get("aoi_extracted", placeholder), 420, 290, "2. Extracted Aerial AOI", "Facility Crop"),
            _fit_panel(aerial_stages.get("hough_lines", placeholder), 420, 290, "3. CV Stall & Stripe Detection", "Hough + CLAHE"),
        ])
        r2 = np.hstack([
            _fit_panel(aerial_stages.get("annotated_layout", placeholder), 420, 290, "4. Annotated Bays & NetworkX Roads", "Spatial Graph"),
            _fit_panel(cam_comp, 420, 290, "5. Vehicle ArUco + 3D Pose + Tracks", "Live Identification"),
            _fit_panel(cam_flow, 420, 290, "6. Optical Flow + MOG2 Regions", "Motion Analysis"),
        ])
        top = np.vstack([r1, r2])

    footer = np.full((80, w, 3), (12, 18, 30), dtype=np.uint8)
    cv2.putText(
        footer,
        "CV MONITOR VIEWS: [0] Overview [1] Ref Markers [2] AOI [3] Bays CV [4] Tracks/Flow [5] Occupancy [6] Live Telemetry [Q] Close",
        (18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 230, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        footer,
        "Note: Optical flow estimates frame motion (not vehicle ID). Digitally embedded AOI markers are separate from physical camera calibration.",
        (18, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (160, 180, 200),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([top, footer])


def run_cv_monitor_demo(camera_index: int = config.CAMERA_INDEX) -> None:
    """Launch standalone multi-tab Computer Vision Monitoring Interface."""
    stages = build_aerial_infrastructure_stages()
    detector = VehicleMarkerDetector(preprocess_config=PreprocessConfig(mode=config.PREPROCESS_DEFAULT_MODE))
    pose_est = PoseEstimator(auto_load=True)
    spatial = SpatialMapper(auto_load=True)
    motion = MotionAnalyzer()
    tracker = VehicleTracker()

    cap = None
    try:
        cap = open_webcam(camera_index=camera_index)
    except RuntimeError as exc:
        print(f"[CV MONITOR] Webcam unavailable ({exc}); running in Aerial + Offline CV preview mode.")

    tab = 0
    prev_t = cv2.getTickCount()
    freq = cv2.getTickFrequency()
    win = "Computer Vision Monitoring Interface (Tabs 0-5, [Q] Quit)"

    try:
        while True:
            live_frame = live_comp = live_flow = live_fg = None
            if cap is not None:
                ret, frame = cap.read()
                if ret and frame is not None:
                    now = cv2.getTickCount()
                    dt = max(1e-3, (now - prev_t) / freq)
                    prev_t = now
                    det_res = detector.detect_detailed(frame)
                    poses = pose_est.estimate_poses(det_res.detections)
                    m_res = motion.analyze(frame, det_res.detections)
                    tracker.update(det_res.detections, dt=dt, spatial_mapper=spatial)
                    vis = pose_est.draw_poses(det_res.annotated_frame, poses, det_res.detections)
                    vis = tracker.draw_tracks(vis)
                    live_frame = frame
                    live_comp = vis
                    live_flow = m_res.flow_vis
                    live_fg = m_res.foreground_mask

            canvas = render_cv_monitor_tab(tab, stages, live_frame, live_comp, live_flow, live_fg)
            cv2.imshow(win, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                break
            elif ord("0") <= key <= ord("6"):
                tab = key - ord("0")
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_cv_monitor_demo()
