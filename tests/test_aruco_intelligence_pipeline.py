"""
Comprehensive Unit, Integration, and Visual Demonstration Suite for the
ArUco-Based Vehicle Intelligence, Parking Verification & Traffic Monitoring Upgrade.

Covers Part 13 (all unit & integration test groups) and Part 14 (10 reproducible visual
demonstrations saved under evaluation_results/demos_aruco/).
"""

from collections import deque
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.aerial_facility_simulator import AerialParkingSimulator
from src.marker_detector import MarkerDetection, VehicleMarkerDetector, angular_diff_deg
from src.occupancy_detector import (
    ParkingManoeuvreVerifier,
    VERIF_CV_PARKED_VERIFIED,
    VERIF_PARKING_REJECTED,
)
from src.parking_manager import ParkingManager, ParkingSlot
from src.pose_estimator import PoseEstimator
from src.spatial_mapper import SpatialMapper
from src.traffic_monitor import (
    CheckpointMonitor,
    JunctionAndConflictMonitor,
    STATE_PHYSICALLY_EXIT_VERIFIED,
)
from src.trajectory_analyzer import TrajectoryAnalyzer
from src.vehicle_marker_manager import (
    CentralMarkerRegistry,
    get_marker_id_for_vehicle,
    get_vehicle_id_for_marker,
    is_facility_reference_id,
    is_infrastructure_marker_id,
    is_landmark_marker_id,
    is_valid_vehicle_id,
    validate_marker_roles,
)
from src.vehicle_tracker import TrackedVehicle, VehicleTracker


def _make_marker_det(
    marker_id: int,
    center: Tuple[float, float],
    heading_deg: float = 0.0,
    size_px: float = 64.0,
    stability: float = 0.95,
    consecutive_frames: int = 3,
) -> MarkerDetection:
    """Construct a geometrically consistent rotated ArUco quad detection."""
    cx, cy = float(center[0]), float(center[1])
    hs = float(size_px) * 0.5
    rad = math.radians(heading_deg)
    # Forward (bot_mid -> top_mid) = (cos, -sin); Right = (sin, cos)
    fx, fy = math.cos(rad), -math.sin(rad)
    rx, ry = math.sin(rad), math.cos(rad)
    c0 = [cx + hs * fx - hs * rx, cy + hs * fy - hs * ry]  # TL
    c1 = [cx + hs * fx + hs * rx, cy + hs * fy + hs * ry]  # TR
    c2 = [cx - hs * fx + hs * rx, cy - hs * fy + hs * ry]  # BR
    c3 = [cx - hs * fx - hs * rx, cy - hs * fy - hs * ry]  # BL
    corners = np.asarray([c0, c1, c2, c3], dtype=np.float32)
    return MarkerDetection(
        marker_id=int(marker_id),
        corners=corners,
        center=(cx, cy),
        consecutive_frames=int(consecutive_frames),
        stability=float(stability),
        angle_deg=float(heading_deg),
        heading_valid=True,
    )


def _make_track(
    vid: int,
    facility_pos: Tuple[float, float],
    facility_history: Optional[Sequence[Tuple[float, float]]] = None,
    heading_aoi_deg: Optional[float] = 0.0,
    speed_px: float = 0.0,
    is_stationary: bool = True,
    stationary_duration_s: float = 0.0,
    confidence: float = 0.95,
    pose_reliable: bool = True,
    timestamp: float = 1.0,
    track_state: str = "TRACKED",
) -> TrackedVehicle:
    hist_pts = list(facility_history) if facility_history is not None else [facility_pos]
    prev_pt = hist_pts[-2] if len(hist_pts) >= 2 else facility_pos
    return TrackedVehicle(
        marker_id=int(vid),
        vehicle_id=int(vid),
        current_center=facility_pos,
        previous_center=prev_pt,
        facility_pos=facility_pos,
        history=deque(hist_pts, maxlen=config.TRACKER_HISTORY_LEN),
        facility_history=deque(hist_pts, maxlen=config.TRACKER_HISTORY_LEN),
        direction_deg=heading_aoi_deg,
        speed_px_per_sec=float(speed_px),
        speed_m_per_sec=None,
        is_stationary=bool(is_stationary),
        status="STATIONARY" if is_stationary else "ACTIVE",
        region="FACILITY",
        track_state=track_state,
        marker_heading_cam_deg=float(heading_aoi_deg or 0.0),
        marker_heading_aoi_deg=heading_aoi_deg,
        heading_valid=heading_aoi_deg is not None,
        detection_confidence=float(confidence),
        last_seen_timestamp=float(timestamp),
        pose_reliable=bool(pose_reliable),
        stationary_duration_s=float(stationary_duration_s),
    )


def _stamp_marker_onto_canvas(
    canvas: np.ndarray,
    marker_id: int,
    center: Tuple[float, float],
    size_px: int = 84,
) -> None:
    """Stamp an ArUco marker image cleanly onto a BGR canvas inside a white quiet zone."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    m_img = cv2.aruco.generateImageMarker(aruco_dict, int(marker_id), int(size_px))
    m_bgr = cv2.cvtColor(m_img, cv2.COLOR_GRAY2BGR) if m_img.ndim == 2 else m_img
    pad = max(8, size_px // 8)
    full_sz = size_px + 2 * pad
    patch = np.full((full_sz, full_sz, 3), 245, dtype=np.uint8)
    patch[pad : pad + size_px, pad : pad + size_px] = m_bgr
    x0 = int(round(center[0] - full_sz / 2.0))
    y0 = int(round(center[1] - full_sz / 2.0))
    h, w = canvas.shape[:2]
    if x0 < 0 or y0 < 0 or x0 + full_sz > w or y0 + full_sz > h:
        return
    canvas[y0 : y0 + full_sz, x0 : x0 + full_sz] = patch


def _save_annotated_surface(screen: pygame.Surface, title: str, subtitle: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = pygame.surfarray.array3d(screen)
    bgr = cv2.cvtColor(np.transpose(raw, (1, 0, 2)), cv2.COLOR_RGB2BGR)
    bar_h = 54
    banner = np.full((bar_h, bgr.shape[1], 3), (18, 26, 38), dtype=np.uint8)
    cv2.putText(banner, title, (16, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (90, 220, 255), 2, cv2.LINE_AA)
    cv2.putText(banner, subtitle, (16, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (215, 226, 238), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), np.vstack([banner, bgr]))


class TestArucoIntelligencePipeline(unittest.TestCase):
    """Part 13: Complete unit & integration verification of ArUco intelligence."""

    def test_01_marker_registry_roles_collisions_and_facility_config(self) -> None:
        reg = CentralMarkerRegistry()
        for vid in (0, 5, 11, 39):
            self.assertTrue(is_valid_vehicle_id(vid))
            self.assertFalse(is_infrastructure_marker_id(vid))
            self.assertEqual(reg.get_category(vid), "VEHICLE")
            self.assertEqual(get_marker_id_for_vehicle(vid), vid)
            self.assertEqual(get_vehicle_id_for_marker(vid), vid)

        for ref_id in config.REFERENCE_MARKER_IDS:
            self.assertTrue(is_facility_reference_id(ref_id))
            self.assertTrue(is_infrastructure_marker_id(ref_id))
            self.assertFalse(is_valid_vehicle_id(ref_id))
            self.assertEqual(reg.get_category(ref_id), "REFERENCE")
            self.assertIsNone(get_vehicle_id_for_marker(ref_id))

        for lid in config.LANDMARK_MARKER_IDS:
            self.assertTrue(is_landmark_marker_id(lid))
            self.assertTrue(is_infrastructure_marker_id(lid))
            self.assertFalse(is_valid_vehicle_id(lid))
            self.assertEqual(reg.get_category(lid), "LANDMARK")
            self.assertIsNone(get_vehicle_id_for_marker(lid))

        # Collision / duplicate validation must fail explicitly
        ok_col, _ = validate_marker_roles([40, 41, 42, 43], [0, 1, 40], [44, 45, 46, 47, 48, 49])
        self.assertFalse(ok_col)
        ok_dup, _ = validate_marker_roles([40, 41, 42, 43], [0, 1, 1], [44, 45, 46, 47, 48, 49])
        self.assertFalse(ok_dup)
        ok_lnd_col, _ = validate_marker_roles([40, 41, 42, 43], [0, 1], [44, 45, 46, 47, 48, 43])
        self.assertFalse(ok_lnd_col)

        # Configure from facility coordinates and verify JSON round-trip
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "landmarks.json"
            reg.configure_from_facility(
                node_positions={
                    "S_MID": (400, 300),
                    "W_M": (120, 300),
                    "E_M": (680, 300),
                },
                entrance_pos=(90, 560),
                exit_pos=(710, 560),
                merge_pos=(620, 560),
                save_path=cfg_path,
            )
            self.assertTrue(cfg_path.exists())

            reg2 = CentralMarkerRegistry()
            self.assertTrue(reg2.load_landmarks_config(cfg_path))
            ent = reg2.get_spec(config.LANDMARK_ENTRANCE_ID)
            mrg = reg2.get_spec(config.LANDMARK_EXIT_MERGE_ID)
            self.assertEqual(ent.expected_facility_pos, (90.0, 560.0))
            self.assertEqual(mrg.expected_facility_pos, (620.0, 560.0))
            self.assertEqual(len(reg2.get_landmarks(enabled_only=True)), 6)

    def test_02_pose_estimation_offset_wraparound_and_uncertainty(self) -> None:
        pe_90 = PoseEstimator(auto_load=False, mounting_offset_deg=90.0, smoothing_alpha=0.5)

        # Verify mounting offset: marker pointing 0 deg with +90 offset -> vehicle heading = 90 deg
        d0 = _make_marker_det(2, (320.0, 240.0), heading_deg=0.0, size_px=64.0)
        obs = pe_90.estimate_vehicle_observations([d0], timestamp=1.0)
        self.assertIn(2, obs)
        o2 = obs[2]
        self.assertTrue(o2.is_reliable)
        self.assertAlmostEqual(o2.raw_marker_heading_cam_deg, 0.0, delta=1.5)
        self.assertAlmostEqual(o2.vehicle_heading_cam_deg, 90.0, delta=1.5)

        # Angle wraparound stability: +179 deg -> -179 deg (2 deg apart, NOT 180 deg flip!)
        pe_wrap = PoseEstimator(auto_load=False, mounting_offset_deg=0.0, smoothing_alpha=0.5)
        o_a = pe_wrap.estimate_vehicle_observations(
            [_make_marker_det(3, (300, 200), heading_deg=179.0)], timestamp=1.0
        )[3]
        o_b = pe_wrap.estimate_vehicle_observations(
            [_make_marker_det(3, (300, 200), heading_deg=-179.0)], timestamp=1.1
        )[3]
        self.assertTrue(o_a.is_reliable and o_b.is_reliable)
        self.assertLessEqual(abs(angular_diff_deg(o_b.vehicle_heading_cam_deg, 180.0)), 3.0)

        # Too-small / skewed quads must be flagged as unreliable with explicit reason
        tiny = _make_marker_det(4, (100, 100), heading_deg=0.0, size_px=8.0)
        skew_corners = np.asarray([[200, 200], [320, 200], [320, 222], [200, 222]], dtype=np.float32)
        skew = MarkerDetection(
            marker_id=5,
            corners=skew_corners,
            center=(230.0, 205.0),
            consecutive_frames=3,
            stability=0.8,
            angle_deg=0.0,
            heading_valid=True,
        )
        unc = pe_wrap.estimate_vehicle_observations([tiny, skew], timestamp=1.2)
        self.assertFalse(unc[4].is_reliable)
        self.assertIn("tiny quad area", unc[4].uncertainty_reason)
        self.assertFalse(unc[5].is_reliable)
        self.assertIn("perspective skew", unc[5].uncertainty_reason)

        # Sudden heading spike -> flagged unreliable
        pe_spike = PoseEstimator(auto_load=False, mounting_offset_deg=0.0, smoothing_alpha=0.5)
        pe_spike.estimate_vehicle_observations(
            [_make_marker_det(6, (300, 200), heading_deg=0.0, size_px=60.0)], timestamp=1.0
        )
        spike_det = _make_marker_det(6, (302, 200), heading_deg=150.0, size_px=60.0, stability=0.25)
        o_spike = pe_spike.estimate_vehicle_observations([spike_det], timestamp=1.05)[6]
        self.assertFalse(o_spike.is_reliable)
        self.assertIn("Sudden heading jump", o_spike.uncertainty_reason)

        # VehicleTracker: IDs 40-49 separated into infrastructure_detections & temp loss recovers same track
        tracker = VehicleTracker(pose_estimator=PoseEstimator(auto_load=False))
        d_veh = _make_marker_det(7, (250, 250), heading_deg=45.0, size_px=64.0)
        d_ref = _make_marker_det(40, (40, 40), heading_deg=0.0, size_px=64.0)
        d_lmk = _make_marker_det(44, (80, 500), heading_deg=0.0, size_px=64.0)
        tr = tracker.update([d_veh, d_ref, d_lmk], dt=0.05)
        self.assertIn(7, tr)
        self.assertNotIn(40, tr)
        self.assertNotIn(44, tr)
        self.assertIn(40, tracker.infrastructure_detections)
        self.assertIn(44, tracker.infrastructure_detections)
        self.assertEqual(tr[7].vehicle_id, 7)

        # Temporary occlusion for 1 frame then reacquisition -> recovered seamlessly
        tr_lost = tracker.update([], dt=0.05)
        self.assertEqual(tr_lost[7].track_state, "LOST_TEMP")
        tr_rec = tracker.update([_make_marker_det(7, (265, 250), heading_deg=45.0, size_px=64.0)], dt=0.05)
        self.assertEqual(tr_rec[7].track_state, "RECOVERED")
        self.assertGreaterEqual(tr_rec[7].recovery_events, 1)
        self.assertEqual(tr_rec[7].total_frames_seen, 2)

    def test_03_spatial_mapping_valid_invalid_invalidation_and_fallback(self) -> None:
        sm = SpatialMapper(
            auto_load=False,
            target_corners=[(0.0, 0.0), (800.0, 0.0), (800.0, 600.0), (0.0, 600.0)],
            target_bounds=(0.0, 0.0, 800.0, 600.0),
            target_space="aerial_aoi",
            expected_aoi_dims=(800, 600),
            expected_camera_res=(640, 480),
        )
        cam_pts = [(40.0, 30.0), (600.0, 30.0), (600.0, 450.0), (40.0, 450.0)]
        val = sm.estimate_from_points(cam_pts, camera_resolution=(640, 480), aoi_dimensions=(800, 600))
        self.assertTrue(val.is_valid)
        self.assertTrue(sm.has_valid_homography)
        mapped = sm.camera_to_facility((320.0, 240.0))
        self.assertIsNotNone(mapped)
        self.assertAlmostEqual(mapped[0], 400.0, delta=6.0)
        self.assertAlmostEqual(mapped[1], 300.0, delta=6.0)

        # Invalidate cleanly when camera resolution or AOI changes
        self.assertFalse(sm.validate_context(camera_resolution=(1280, 720), aoi_dimensions=(800, 600)))
        self.assertFalse(sm.has_valid_homography)
        self.assertIsNone(sm.camera_to_facility((320.0, 240.0)))

        # Uncalibrated fallback: VehicleTracker & PoseEstimator work in camera coords without fabricating AOI coords
        pe = PoseEstimator(auto_load=False)
        tracker = VehicleTracker(pose_estimator=pe)
        tr = tracker.update([_make_marker_det(1, (320, 240), heading_deg=15.0)], dt=0.05, spatial_mapper=sm)
        self.assertIn(1, tr)
        self.assertIsNone(tr[1].facility_pos)
        self.assertIsNotNone(tr[1].marker_heading_cam_deg)

        # Auto-retry succeeds once reference markers appear cleanly
        ref_dets = [
            _make_marker_det(40, (40.0, 30.0)),
            _make_marker_det(41, (1240.0, 30.0)),
            _make_marker_det(42, (1240.0, 690.0)),
            _make_marker_det(43, (40.0, 690.0)),
        ]
        val2 = sm.estimate_from_reference_markers(ref_dets, camera_resolution=(1280, 720))
        self.assertIsNotNone(val2)
        self.assertTrue(val2.is_valid)
        tr2 = tracker.update([_make_marker_det(1, (640.0, 360.0), heading_deg=0.0)], dt=0.05, spatial_mapper=sm)
        self.assertIsNotNone(tr2[1].facility_pos)

    def test_04_multi_condition_parking_verification_and_rejections(self) -> None:
        s1 = ParkingSlot(
            slot_id="P1",
            row=1,
            rect=(200, 100, 56, 94),
            entry_aisle_y=210.0,
            park_pos=(228.0, 147.0),
            orientation_deg=-90.0,
            polygon=[[200, 100], [256, 100], [256, 194], [200, 194]],
        )
        s2 = ParkingSlot(
            slot_id="P2",
            row=1,
            rect=(256, 100, 56, 94),
            entry_aisle_y=210.0,
            park_pos=(284.0, 147.0),
            orientation_deg=-90.0,
            polygon=[[256, 100], [312, 100], [312, 194], [256, 194]],
        )
        slots = [s1, s2]

        ver = ParkingManoeuvreVerifier(min_stationary_sec=0.25, confirm_frames=4, orientation_tol_deg=25.0)

        # 1. Single ArUco detection MUST NEVER verify parking
        r1 = ver.evaluate(
            vehicle_id=2,
            marker_id=2,
            assigned_slot=s1,
            all_slots=slots,
            observed_slot=s1,
            facility_pos=(228.0, 147.0),
            heading_deg=-90.0,
            speed_px=0.0,
            is_stationary=True,
            stationary_duration_s=1.0,
        )
        self.assertFalse(r1.verified)

        # 2. Short stationary duration rejected even after 5 frames
        ver_short = ParkingManoeuvreVerifier(min_stationary_sec=0.25, confirm_frames=4)
        res_short = None
        for _ in range(5):
            res_short = ver_short.evaluate(
                vehicle_id=2,
                marker_id=2,
                assigned_slot=s1,
                all_slots=slots,
                observed_slot=s1,
                facility_pos=(228.0, 147.0),
                heading_deg=-90.0,
                speed_px=0.0,
                is_stationary=True,
                stationary_duration_s=0.05,
            )
        assert res_short is not None
        self.assertFalse(res_short.verified)
        self.assertIn("SHORT_STATIONARY", res_short.failure_reasons)

        # 3. Bad orientation (45 deg off) rejected
        ver_ang = ParkingManoeuvreVerifier(min_stationary_sec=0.1, confirm_frames=2)
        r_ang = ver_ang.evaluate(
            vehicle_id=2,
            marker_id=2,
            assigned_slot=s1,
            all_slots=slots,
            observed_slot=s1,
            facility_pos=(228.0, 147.0),
            heading_deg=-45.0,
            speed_px=0.0,
            is_stationary=True,
            stationary_duration_s=0.5,
        )
        self.assertFalse(r_ang.verified)
        self.assertEqual(r_ang.stage, VERIF_PARKING_REJECTED)
        self.assertTrue(any("BAD_ALIGNMENT" in rs for rs in r_ang.failure_reasons))

        # 4. Wrong slot rejected
        r_wrong = ver_ang.evaluate(
            vehicle_id=2,
            marker_id=2,
            assigned_slot=s1,
            all_slots=slots,
            observed_slot=s2,
            facility_pos=(284.0, 147.0),
            heading_deg=-90.0,
            speed_px=0.0,
            is_stationary=True,
            stationary_duration_s=0.5,
        )
        self.assertFalse(r_wrong.verified)
        self.assertEqual(r_wrong.legacy_state, "PARKING_MISMATCH")

        # 5. Partial footprint & adjacent bay overlap rejected
        r_adj = ver_ang.evaluate(
            vehicle_id=2,
            marker_id=2,
            assigned_slot=s1,
            all_slots=slots,
            observed_slot=s1,
            facility_pos=(252.0, 147.0),
            heading_deg=-90.0,
            speed_px=0.0,
            is_stationary=True,
            stationary_duration_s=0.5,
        )
        self.assertFalse(r_adj.verified)
        self.assertTrue(
            any(
                "ADJACENT_OVERLAP" in rs or "OFFSET_CENTER" in rs or "PARTIAL_FOOTPRINT" in rs
                for rs in r_adj.failure_reasons
            )
        )

        # 6. Uncertain pose rejected
        r_unc = ver_ang.evaluate(
            vehicle_id=2,
            marker_id=2,
            assigned_slot=s1,
            all_slots=slots,
            observed_slot=s1,
            facility_pos=(228.0, 147.0),
            heading_deg=-90.0,
            speed_px=0.0,
            is_stationary=True,
            stationary_duration_s=0.5,
            pose_reliable=False,
        )
        self.assertFalse(r_unc.verified)
        self.assertIn("UNCERTAIN_POSE", r_unc.failure_reasons)

        # 7. False identity rejected
        r_id = ver_ang.evaluate(
            vehicle_id=2,
            marker_id=9,
            assigned_slot=s1,
            all_slots=slots,
            observed_slot=s1,
            facility_pos=(228.0, 147.0),
            heading_deg=-90.0,
            speed_px=0.0,
            is_stationary=True,
            stationary_duration_s=0.5,
        )
        self.assertFalse(r_id.verified)
        self.assertIn("INVALID_IDENTITY", r_id.failure_reasons)

        # 8. All conditions satisfied across confirm_frames -> VERIFIED, then post-verify movement rejected!
        ver_ok = ParkingManoeuvreVerifier(min_stationary_sec=0.25, confirm_frames=4)
        final_res = None
        for f in range(4):
            final_res = ver_ok.evaluate(
                vehicle_id=2,
                marker_id=2,
                assigned_slot=s1,
                all_slots=slots,
                observed_slot=s1,
                facility_pos=(228.0, 147.0),
                heading_deg=90.0,  # 180-deg flip along bay axis allowed!
                speed_px=0.5,
                is_stationary=True,
                stationary_duration_s=0.35 + f * 0.05,
            )
        assert final_res is not None
        self.assertTrue(final_res.verified)
        self.assertEqual(final_res.stage, VERIF_CV_PARKED_VERIFIED)
        self.assertGreaterEqual(final_res.footprint_containment, 0.70)

        r_moved = ver_ok.evaluate(
            vehicle_id=2,
            marker_id=2,
            assigned_slot=s1,
            all_slots=slots,
            observed_slot=s1,
            facility_pos=(228.0, 185.0),
            heading_deg=-90.0,
            speed_px=15.0,
            is_stationary=False,
            already_verified=True,
        )
        self.assertFalse(r_moved.verified)
        self.assertIn("POST_VERIFY_MOVEMENT", r_moved.failure_reasons)

        # 9. Verify ParkingManager SIM_PARKED isolation from CV verification
        pm = ParkingManager()
        ok, _ = pm.register_vehicle(1, source="SIM")
        self.assertTrue(ok)
        for _ in range(180):
            pm.update_vehicles(0.05)
        self.assertEqual(pm.vehicles[1].state, "parked")
        self.assertEqual(pm.vehicles[1].parking_verification_state, "SIM_PARKED")

    def test_05_checkpoint_monitoring_id44_id45_directed_and_edge_cases(self) -> None:
        cm = CheckpointMonitor(
            entrance_pos=(100.0, 560.0),
            entrance_dir=(1.0, 0.0),
            exit_pos=(700.0, 560.0),
            exit_dir=(1.0, 0.0),
            checkpoint_radius_px=45.0,
        )

        # Single static frame near checkpoint -> ZERO events
        evs_static = cm.evaluate_tracks([(1, 1, (100.0, 560.0), [(100.0, 560.0)], 0.9)], timestamp=1.0)
        self.assertEqual(evs_static, [])

        # Forward crossing at Entrance ID 44 -> ENTRY_CHECKPOINT, duplicate suppressed afterwards
        evs_ent = cm.evaluate_tracks(
            [(1, 1, (120.0, 560.0), [(80.0, 560.0), (100.0, 560.0), (120.0, 560.0)], 0.92)],
            timestamp=1.2,
        )
        self.assertEqual([e.event_type for e in evs_ent], ["ENTRY_CHECKPOINT"])
        evs_dup = cm.evaluate_tracks(
            [(1, 1, (132.0, 560.0), [(100.0, 560.0), (120.0, 560.0), (132.0, 560.0)], 0.92)],
            timestamp=1.3,
        )
        self.assertEqual(evs_dup, [])

        # Reverse direction across Entrance ID 44 -> REVERSE_ENTRY
        evs_rev_ent = cm.evaluate_tracks(
            [(2, 2, (82.0, 560.0), [(120.0, 560.0), (100.0, 560.0), (82.0, 560.0)], 0.9)],
            timestamp=1.5,
        )
        self.assertEqual([e.event_type for e in evs_rev_ent], ["REVERSE_ENTRY"])

        # Exit checkpoint: valid outward vs wrong-way re-entry + multi-vehicle close crossings
        evs_ext = cm.evaluate_tracks(
            [
                (1, 1, (720.0, 560.0), [(680.0, 560.0), (700.0, 560.0), (720.0, 560.0)], 0.95),
                (3, 3, (678.0, 560.0), [(718.0, 560.0), (698.0, 560.0), (678.0, 560.0)], 0.88),
            ],
            timestamp=2.0,
        )
        types = {e.vehicle_id: e.event_type for e in evs_ext}
        self.assertEqual(types[1], "EXIT_CHECKPOINT")
        self.assertEqual(types[3], "REVERSE_EXIT")

        # Release allows re-entry in a subsequent visit
        cm.release_vehicle(1)
        evs_re = cm.evaluate_tracks(
            [(1, 1, (118.0, 560.0), [(84.0, 560.0), (118.0, 560.0)], 0.9)],
            timestamp=5.0,
        )
        self.assertEqual([e.event_type for e in evs_re], ["ENTRY_CHECKPOINT"])

    def test_06_trajectory_analysis_forward_reverse_wrong_way_and_isolated_replan(self) -> None:
        ta = TrajectoryAnalyzer(
            route_deviation_px=45.0,
            deviation_confirm_frames=3,
            wrong_way_dot=-0.45,
            wrong_way_confirm_frames=3,
            bay_manoeuvre_radius_px=80.0,
            abnormal_stop_sec=2.0,
        )
        route = [(100.0, 300.0), (600.0, 300.0)]

        # 1. Normal forward driving along route
        tr_fwd = _make_track(
            1,
            (240.0, 300.0),
            [(200.0, 300.0), (220.0, 300.0), (240.0, 300.0)],
            heading_aoi_deg=0.0,
            speed_px=40.0,
            is_stationary=False,
        )
        st_fwd = ta.analyze_vehicle(1, 1, tr_fwd, (600.0, 150.0), route, "moving", "TRACKING", timestamp=1.0)
        self.assertEqual(st_fwd.motion_mode, "FORWARD")
        self.assertFalse(st_fwd.is_wrong_way)
        self.assertFalse(st_fwd.needs_replan)

        # 2. Benign reverse parking manoeuvre near own bay -> NO false WRONG_WAY
        tr_rev = _make_track(
            2,
            (590.0, 180.0),
            [(590.0, 210.0), (590.0, 195.0), (590.0, 180.0)],
            heading_aoi_deg=-90.0,
            speed_px=22.0,
            is_stationary=False,
        )
        st_rev = None
        for f in range(4):
            st_rev = ta.analyze_vehicle(
                2,
                2,
                tr_rev,
                (590.0, 150.0),
                [(590.0, 300.0), (590.0, 150.0)],
                "moving",
                "ENTERING_SLOT",
                timestamp=2.0 + f * 0.1,
            )
        assert st_rev is not None
        self.assertEqual(st_rev.motion_mode, "REVERSE")
        self.assertFalse(st_rev.is_wrong_way)

        # 3. Wrong-way movement far from bay + sustained deviation triggers isolated replan in ParkingManager
        tr_bad = _make_track(
            4,
            (260.0, 420.0),
            [(300.0, 420.0), (280.0, 420.0), (260.0, 420.0)],
            heading_aoi_deg=0.0,
            speed_px=35.0,
            is_stationary=False,
        )
        saw_wrong = False
        saw_replan = False
        for f in range(4):
            st_bad = ta.analyze_vehicle(
                4,
                4,
                tr_bad,
                (650.0, 150.0),
                route,
                "moving",
                "TRACKING",
                timestamp=3.0 + f * 0.1,
            )
            if st_bad.is_wrong_way:
                saw_wrong = True
            if st_bad.needs_replan:
                saw_replan = True
        self.assertTrue(saw_wrong)
        self.assertTrue(saw_replan)

        # Verify ParkingManager replans ONLY the deviated vehicle without altering sibling vehicles
        pm = ParkingManager()
        pm.register_vehicle(1, source="CAM")
        pm.register_vehicle(2, source="CAM")
        for _ in range(25):
            pm.update_vehicles(0.05)
        v2_before = list(pm.vehicles[2].route_nodes)
        old_reroutes = pm.metrics.reroute_count
        for f in range(4):
            dev_track = _make_track(
                1,
                (520.0, 300.0),
                [(490.0, 300.0), (505.0, 300.0), (520.0, 300.0)],
                heading_aoi_deg=0.0,
                speed_px=40.0,
                is_stationary=False,
                timestamp=1.0 + f * 0.1,
            )
            pm.sync_cv_vehicle_observations({1: dev_track}, has_valid_homography=True, frame_seq=f + 1)
        self.assertGreater(pm.metrics.reroute_count, old_reroutes)
        self.assertEqual(pm.vehicles[2].route_nodes, v2_before)

    def test_07_junction_exit_merge_congestion_and_exit_queue_authority(self) -> None:
        reg = CentralMarkerRegistry()
        reg.configure_from_facility(
            node_positions={"S_MID": (400, 300), "W_M": (100, 300), "E_M": (700, 300)},
            entrance_pos=(100, 560),
            exit_pos=(700, 560),
            merge_pos=(620, 560),
        )
        segs = {
            "Mid-Seg": [((100, 300), (700, 300))],
            "Exit-Seg": [((550, 560), (700, 560))],
        }
        jm = JunctionAndConflictMonitor(registry=reg, segment_geometries=segs, prolonged_stop_s=1.0)

        jm.update_traffic(
            [
                (1, (400.0, 300.0), 0.0, 0.0, True),
                (2, (405.0, 305.0), 90.0, 20.0, False),
                (4, (620.0, 560.0), 0.0, 18.0, False),
            ],
            timestamp=0.0,
            reserved_exit_vehicle_id=7,
        )
        juncs, loads = jm.update_traffic(
            [
                (1, (400.0, 300.0), 0.0, 0.0, True),
                (2, (405.0, 305.0), 90.0, 20.0, False),
                (4, (620.0, 560.0), 0.0, 18.0, False),
            ],
            timestamp=1.5,
            reserved_exit_vehicle_id=7,
        )
        cen = juncs[config.LANDMARK_CENTRAL_JUNC_ID]
        mrg = juncs[config.LANDMARK_EXIT_MERGE_ID]
        self.assertGreater(cen.congestion_factor, 0.5)
        self.assertIn(1, cen.prolonged_stop_vids)
        self.assertTrue(len(cen.competing_pairs) >= 1)
        self.assertIn("Mid-Seg", loads)
        self.assertIn(4, mrg.unauthorized_occupants)
        self.assertTrue(any("MERGE ALERT (ID 49)" in a for a in jm.merge_alerts))

        # CRITICAL INVARIANT: Checkpoint ID 45 & Merge Zone ID 49 NEVER bypass ExitQueueManager authority!
        pm = ParkingManager()
        pm.register_vehicle(1, source="CAM")
        pm.register_vehicle(2, source="CAM")
        for _ in range(420):
            pm.update_vehicles(0.05)
            if pm.occupied_count == 2:
                break
        self.assertEqual(pm.occupied_count, 2)

        ok1, _ = pm.request_vehicle_exit(1)
        ok2, _ = pm.request_vehicle_exit(2)
        self.assertTrue(ok1 and ok2)
        reserved_holder = pm.exit_queue_manager.reserved_vehicle_id
        non_holder = 2 if reserved_holder == 1 else 1

        ex_dir = pm.checkpoint_monitor.exit_dir
        bypass_track = _make_track(
            non_holder,
            pm.exit_pos,
            [
                (pm.exit_pos[0] - 40.0 * ex_dir[0], pm.exit_pos[1] - 40.0 * ex_dir[1]),
                (pm.exit_pos[0] - 20.0 * ex_dir[0], pm.exit_pos[1] - 20.0 * ex_dir[1]),
                pm.exit_pos,
            ],
            heading_aoi_deg=math.degrees(math.atan2(-ex_dir[1], ex_dir[0])),
            speed_px=35.0,
            is_stationary=False,
            timestamp=10.0,
        )
        pm.sync_cv_vehicle_observations(
            {non_holder: bypass_track},
            has_valid_homography=True,
            frame_seq=10,
            infra_detections={config.LANDMARK_EXIT_ID: _make_marker_det(45, pm.exit_pos)},
        )
        self.assertEqual(pm.exit_queue_manager.reserved_vehicle_id, reserved_holder)
        self.assertNotEqual(pm.vehicles[non_holder].exit_queue_state, "EXITING")
        self.assertEqual(pm.vehicles[non_holder].exit_verification_status, STATE_PHYSICALLY_EXIT_VERIFIED)


class TestArucoVisualDemonstrations(unittest.TestCase):
    """Part 14: Generate 10 reproducible visual demonstration PNGs for review."""

    DEMO_DIR = config.EVALUATION_DIR / "demos_aruco"

    def test_generate_all_ten_visual_demonstrations(self) -> None:
        self.DEMO_DIR.mkdir(parents=True, exist_ok=True)
        detector = VehicleMarkerDetector()
        pe = PoseEstimator(auto_load=False, mounting_offset_deg=90.0)

        # --- DEMO 1: ArUco Vehicle Identification & Orientation vs Landmark Filtering ---
        c1 = np.full((520, 860, 3), (30, 36, 46), dtype=np.uint8)
        _stamp_marker_onto_canvas(c1, 0, (160, 170), 86)
        _stamp_marker_onto_canvas(c1, 2, (410, 250), 86)
        _stamp_marker_onto_canvas(c1, 44, (160, 410), 80)
        _stamp_marker_onto_canvas(c1, 49, (620, 410), 80)
        res1 = detector.detect_detailed(c1)
        obs1 = pe.estimate_vehicle_observations(res1.detections, timestamp=1.0)
        vis1 = res1.annotated_frame.copy()
        for vid, o in obs1.items():
            if o.vehicle_id is None:
                continue
            cx, cy = int(round(o.center_cam[0])), int(round(o.center_cam[1]))
            rad = math.radians(o.vehicle_heading_cam_deg)
            cv2.arrowedLine(
                vis1,
                (cx, cy),
                (int(cx + 52 * math.cos(rad)), int(cy - 52 * math.sin(rad))),
                (255, 200, 60),
                3,
                tipLength=0.28,
            )
            cv2.putText(
                vis1,
                f"V{vid:02d} hdg={o.vehicle_heading_cam_deg:.0f}deg (off+90)",
                (cx - 75, cy + 72),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 220, 100),
                1,
                cv2.LINE_AA,
            )
        for det in res1.detections:
            if is_landmark_marker_id(det.marker_id):
                cx, cy = int(round(det.center[0])), int(round(det.center[1]))
                cv2.putText(
                    vis1,
                    f"LMK ID{det.marker_id} (Not Vehicle)",
                    (cx - 70, cy + 68),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    (80, 220, 180),
                    1,
                    cv2.LINE_AA,
                )
        cv2.putText(
            vis1,
            "DEMO 1: Vehicle Markers (0,2) w/ +90deg Offset vs Landmark Filtering (44,49)",
            (16, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (90, 225, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(self.DEMO_DIR / "demo_01_vehicle_id_pose.png"), vis1)

        # --- DEMO 2: Spatial Mapping Validated vs Uncalibrated Camera Fallback ---
        sm_ok = SpatialMapper(
            auto_load=False,
            target_corners=[(0, 0), (420, 0), (420, 360), (0, 360)],
            target_bounds=(0, 0, 420, 360),
            target_space="aerial_aoi",
        )
        sm_ok.estimate_from_points([(30, 30), (390, 30), (390, 330), (30, 330)], camera_resolution=(420, 360))
        p_left = np.full((380, 430, 3), (24, 34, 46), dtype=np.uint8)
        for idx, pt in enumerate([(35, 55), (395, 55), (395, 345), (35, 345)]):
            cv2.circle(p_left, pt, 8, (70, 220, 130), -1)
            cv2.putText(p_left, f"REF {40+idx}", (pt[0] - 24, pt[1] + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 240, 170), 1)
        aoi_pt = sm_ok.camera_to_facility((215, 200))
        cv2.circle(p_left, (215, 200), 10, (90, 220, 255), -1)
        cv2.putText(p_left, f"V01 AOI=({aoi_pt[0]:.0f},{aoi_pt[1]:.0f})", (115, 176), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(p_left, "CALIBRATED (IDs 40-43) -> AOI COORDS", (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (90, 235, 160), 2)

        p_right = np.full((380, 430, 3), (38, 28, 34), dtype=np.uint8)
        cv2.circle(p_right, (215, 200), 10, (80, 190, 255), -1)
        cv2.putText(p_right, "V01 CAM=(215,200) | AOI=None", (82, 176), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 210, 130), 2)
        cv2.putText(p_right, "NO HOMOGRAPHY -> CAM COORDS ONLY", (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (90, 190, 255), 2)
        cv2.imwrite(str(self.DEMO_DIR / "demo_02_calibration_and_fallback.png"), np.hstack([p_left, p_right]))

        def _new_sim() -> AerialParkingSimulator:
            s = AerialParkingSimulator(use_webcam=False, headless=False)
            s.show_cv_overlays = True
            return s

        # DEMO 3: Correctly Aligned & Verified Parking
        sim3 = _new_sim()
        pm3 = sim3.manager
        pm3.register_vehicle(2, source="CAM")
        slot_id3 = pm3.vehicles[2].assigned_slot_id
        sl3 = pm3._slot_lookup[slot_id3]
        for f in range(8):
            tr3 = _make_track(
                2,
                sl3.park_pos,
                [sl3.park_pos],
                heading_aoi_deg=sl3.orientation_deg,
                speed_px=0.0,
                is_stationary=True,
                stationary_duration_s=0.5 + f * 0.1,
                confidence=0.96,
                pose_reliable=True,
                timestamp=1.0 + f * 0.1,
            )
            pm3.sync_cv_vehicle_observations({2: tr3}, has_valid_homography=True, frame_seq=f + 1)
        sim3.selected_vehicle_id = 2
        sim3.render()
        _save_annotated_surface(
            sim3.screen,
            "DEMO 3: Multi-Condition Verified Parking Alignment",
            f"V02 in {slot_id3} verified after identity + containment + angle + duration",
            self.DEMO_DIR / "demo_03_parking_verified_aligned.png",
        )

        # DEMO 4: Rejected Parking (Bad Angle & Wrong Slot)
        sim4 = _new_sim()
        pm4 = sim4.manager
        pm4.register_vehicle(1, source="CAM")
        pm4.register_vehicle(5, source="CAM")
        for _ in range(30):
            pm4.update_vehicles(0.05)
            if 1 in pm4.vehicles and 5 in pm4.vehicles:
                break
        sl1 = pm4._slot_lookup[pm4.vehicles[1].assigned_slot_id]
        alt_sl = [s for s in pm4.slots if s.status == "available" and s.slot_id != pm4.vehicles[5].assigned_slot_id][0]
        pm4.sync_cv_vehicle_observations(
            {
                1: _make_track(
                    1,
                    sl1.park_pos,
                    [sl1.park_pos],
                    heading_aoi_deg=(sl1.orientation_deg + 42.0) % 360.0,
                    speed_px=0.0,
                    is_stationary=True,
                    stationary_duration_s=0.8,
                ),
                5: _make_track(
                    5,
                    alt_sl.park_pos,
                    [alt_sl.park_pos],
                    heading_aoi_deg=alt_sl.orientation_deg,
                    speed_px=0.0,
                    is_stationary=True,
                    stationary_duration_s=0.8,
                ),
            },
            has_valid_homography=True,
            frame_seq=1,
        )
        sim4.selected_vehicle_id = 1
        sim4.render()
        _save_annotated_surface(
            sim4.screen,
            "DEMO 4: Parking Rejected (Bad Angle + Wrong Slot Mismatch)",
            "V01 skewed +42deg -> REJECTED | V05 in wrong bay -> MISMATCH",
            self.DEMO_DIR / "demo_04_parking_rejected_bad_angle_and_wrong_slot.png",
        )

        # DEMO 5: Reverse Manoeuvre Inside / Near Bay
        sim5 = _new_sim()
        pm5 = sim5.manager
        pm5.register_vehicle(3, source="CAM")
        sl3b = pm5._slot_lookup[pm5.vehicles[3].assigned_slot_id]
        rad5 = math.radians(sl3b.orientation_deg)
        p_near = (float(sl3b.park_pos[0]), float(sl3b.entry_aisle_y))
        hist5 = [
            (p_near[0] + 18 * math.cos(rad5), p_near[1] - 18 * math.sin(rad5)),
            (p_near[0] + 9 * math.cos(rad5), p_near[1] - 9 * math.sin(rad5)),
            p_near,
        ]
        pm5.sync_cv_vehicle_observations(
            {
                3: _make_track(
                    3,
                    p_near,
                    hist5,
                    heading_aoi_deg=(sl3b.orientation_deg + 180.0) % 360.0,
                    speed_px=18.0,
                    is_stationary=False,
                )
            },
            has_valid_homography=True,
            frame_seq=1,
        )
        sim5.selected_vehicle_id = 3
        sim5.render()
        _save_annotated_surface(
            sim5.screen,
            "DEMO 5: Benign Reverse Manoeuvre Near Assigned Bay",
            "Reverse motion into/out of bay tagged REVERSE_MANOEUVRE without false WRONG_WAY",
            self.DEMO_DIR / "demo_05_reverse_manoeuvre.png",
        )

        # DEMO 6: Wrong-Way Driving & Route Deviation Replanning
        sim6 = _new_sim()
        pm6 = sim6.manager
        pm6.register_vehicle(4, source="CAM")
        for f in range(4):
            tr6 = _make_track(
                4,
                (460.0, 290.0),
                [(510.0, 290.0), (485.0, 290.0), (460.0, 290.0)],
                heading_aoi_deg=0.0,
                speed_px=36.0,
                is_stationary=False,
                timestamp=1.0 + f * 0.1,
            )
            pm6.sync_cv_vehicle_observations({4: tr6}, has_valid_homography=True, frame_seq=f + 1)
        sim6.selected_vehicle_id = 4
        sim6.show_route_debug = True
        sim6.render()
        _save_annotated_surface(
            sim6.screen,
            "DEMO 6: Wrong-Way Alert & Isolated Route Deviation Replanning",
            "V04 deviated & wrong-way -> WRONG_WAY warning + isolated NetworkX replan",
            self.DEMO_DIR / "demo_06_wrong_way_and_route_deviation.png",
        )

        # DEMO 7: Entrance (ID 44) & Exit (ID 45) Checkpoints
        sim7 = _new_sim()
        pm7 = sim7.manager
        pm7.register_vehicle(0, source="CAM")
        pm7.register_vehicle(6, source="CAM")
        for _ in range(30):
            pm7.update_vehicles(0.05)
            if 0 in pm7.vehicles and 6 in pm7.vehicles:
                break
        ex, ey = pm7.entrance_pos
        ox, oy = pm7.exit_pos
        e_dir = pm7.checkpoint_monitor.entrance_dir
        o_dir = pm7.checkpoint_monitor.exit_dir
        pm7.sync_cv_vehicle_observations(
            {
                0: _make_track(
                    0,
                    (ex + 18 * e_dir[0], ey + 18 * e_dir[1]),
                    [(ex - 20 * e_dir[0], ey - 20 * e_dir[1]), (ex, ey), (ex + 18 * e_dir[0], ey + 18 * e_dir[1])],
                    heading_aoi_deg=math.degrees(math.atan2(-e_dir[1], e_dir[0])),
                    speed_px=30.0,
                    is_stationary=False,
                ),
                6: _make_track(
                    6,
                    (ox + 18 * o_dir[0], oy + 18 * o_dir[1]),
                    [(ox - 20 * o_dir[0], oy - 20 * o_dir[1]), (ox, oy), (ox + 18 * o_dir[0], oy + 18 * o_dir[1])],
                    heading_aoi_deg=math.degrees(math.atan2(-o_dir[1], o_dir[0])),
                    speed_px=30.0,
                    is_stationary=False,
                ),
            },
            has_valid_homography=True,
            frame_seq=1,
            infra_detections={
                44: _make_marker_det(44, (ex, ey)),
                45: _make_marker_det(45, (ox, oy)),
            },
        )
        sim7.render()
        _save_annotated_surface(
            sim7.screen,
            "DEMO 7: Entrance (ID 44) & Exit (ID 45) Checkpoint Crossings",
            "Temporal vector crossings verified at CHK 44 & CHK 45 without duplicate fires",
            self.DEMO_DIR / "demo_07_checkpoints_entrance_exit.png",
        )

        # DEMO 8: Junction Monitoring & Dynamic Rerouting
        sim8 = _new_sim()
        pm8 = sim8.manager
        for vid in (0, 1, 2):
            pm8.register_vehicle(vid, source="CAM")
        for tick in range(55):
            pm8.update_vehicles(0.05)
            if tick == 30 and pm8.planner.segment_geometries:
                first_seg = next(iter(pm8.planner.segment_geometries))
                pm8.toggle_road_blockage(first_seg)
        sim8.render()
        _save_annotated_surface(
            sim8.screen,
            "DEMO 8: Junction Monitoring (IDs 46-48) & Congestion Rerouting",
            "Live junction congestion rings, vector telemetry & dynamic detour calculation",
            self.DEMO_DIR / "demo_08_junction_monitoring_and_congestion.png",
        )

        # DEMO 9: Exit Merge Monitoring (ID 49) & ExitQueueManager Authority
        sim9 = _new_sim()
        pm9 = sim9.manager
        pm9.register_vehicle(1, source="CAM")
        pm9.register_vehicle(2, source="CAM")
        for _ in range(420):
            pm9.update_vehicles(0.05)
            if pm9.occupied_count == 2:
                break
        pm9.request_vehicle_exit(1)
        pm9.request_vehicle_exit(2)
        holder = pm9.exit_queue_manager.reserved_vehicle_id
        other = 2 if holder == 1 else 1
        mrg_pos = pm9.marker_registry.get_spec(49).expected_facility_pos or pm9.exit_pos
        pm9.sync_cv_vehicle_observations(
            {other: _make_track(other, mrg_pos, [mrg_pos], heading_aoi_deg=0.0, speed_px=15.0, is_stationary=False, timestamp=5.0)},
            has_valid_homography=True,
            frame_seq=2,
        )
        sim9.selected_vehicle_id = other
        sim9.render()
        _save_annotated_surface(
            sim9.screen,
            "DEMO 9: Exit Merge Zone (ID 49) Alert & ExitQueueManager Authority",
            f"MRG 49 flags unauthorized V{other:02d}; reservation stays strictly locked on V{holder:02d}",
            self.DEMO_DIR / "demo_09_exit_merge_and_queue_authority.png",
        )

        # DEMO 10: Complete Integrated Workflow Summary
        sim10 = _new_sim()
        pm10 = sim10.manager
        pm10.set_scenario("Peak-Hour Traffic")
        for vid in (0, 2, 4, 5):
            pm10.register_vehicle(vid, source="CAM" if vid in (2, 4) else "SIM")
        for _ in range(160):
            pm10.update_vehicles(0.05)
        sim10.show_route_debug = True
        sim10.render()
        _save_annotated_surface(
            sim10.screen,
            "DEMO 10: Full Integrated ArUco Digital Twin Workflow",
            "Simultaneous CAM+SIM vehicles, TRJ+Route overlays, KPIs & live CV event stream",
            self.DEMO_DIR / "demo_10_complete_workflow.png",
        )

        expected_files = [
            "demo_01_vehicle_id_pose.png",
            "demo_02_calibration_and_fallback.png",
            "demo_03_parking_verified_aligned.png",
            "demo_04_parking_rejected_bad_angle_and_wrong_slot.png",
            "demo_05_reverse_manoeuvre.png",
            "demo_06_wrong_way_and_route_deviation.png",
            "demo_07_checkpoints_entrance_exit.png",
            "demo_08_junction_monitoring_and_congestion.png",
            "demo_09_exit_merge_and_queue_authority.png",
            "demo_10_complete_workflow.png",
        ]
        for fname in expected_files:
            p = self.DEMO_DIR / fname
            self.assertTrue(p.exists(), f"Missing demo screenshot: {p}")
            self.assertGreater(p.stat().st_size, 5000)


if __name__ == "__main__":
    unittest.main()
