"""
Comprehensive Automated Validation for Complete ArUco Tracking, Spatial Calibration,
Dynamic Aerial Occupancy, Multi-Criteria Parking Verification & CV Exit Detection.
"""

import json
import math
import os
from pathlib import Path
import tempfile
import time
import unittest

import cv2
import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame  # noqa: E402

import config
from src.aerial_facility_simulator import AerialParkingSimulator
from src.cv_monitor import build_aerial_infrastructure_stages, render_cv_monitor_tab
from src.marker_detector import (
    PreprocessConfig,
    VehicleMarkerDetector,
    angular_diff_mod180,
    compute_marker_heading_2d_deg,
)
from src.marker_generator import create_marker_image
from src.occupancy_detector import OccupancyDetector, OccupancyObservation, slot_rois_from_parking_slots
from src.parking_manager import ParkingManager
from src.simulator import WebcamFeed
from src.spatial_mapper import SpatialMapper, build_aerial_aoi_corners
from src.vehicle_marker_manager import VehicleMarkerRegistry
from src.vehicle_tracker import VehicleTracker


def _rotated_marker_bgr(marker_id: int, size_px: int = 90, rot_deg: float = 0.0) -> np.ndarray:
    """Create a white-bordered ArUco marker image rotated CCW by rot_deg in screen view."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICT_NAME)
    base = create_marker_image(marker_id, aruco_dict, size_px=size_px, border_px=16)
    # Remove bottom text footer so clean square pattern rotates cleanly
    sq_h = min(base.shape[0], base.shape[1])
    square = base[:sq_h, :sq_h]
    bgr = cv2.cvtColor(square, cv2.COLOR_GRAY2BGR)
    if abs(rot_deg) > 1e-3:
        h, w = bgr.shape[:2]
        m = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), rot_deg, 0.85)
        bgr = cv2.warpAffine(bgr, m, (w, h), borderValue=(255, 255, 255))
    return bgr


class _QueuedFrameCap:
    def __init__(self, frames: list) -> None:
        self._frames = list(frames)
        self._idx = 0
        self._opened = True

    def isOpened(self) -> bool:
        return self._opened

    def read(self):
        if not self._opened or not self._frames:
            return False, None
        f = self._frames[min(self._idx, len(self._frames) - 1)].copy()
        self._idx += 1
        return True, f

    def release(self) -> None:
        self._opened = False


class TestTrackingSpatialVerification(unittest.TestCase):
    def test_a_marker_registry_center_2d_heading_and_duplicate_suppression(self) -> None:
        reg = VehicleMarkerRegistry()
        vid, mid = reg.bind(5)
        self.assertEqual((vid, mid), (5, 5))
        self.assertEqual(reg.marker_for_vehicle(5), 5)
        self.assertEqual(reg.vehicle_for_marker(5), 5)
        with self.assertRaises(ValueError):
            reg.bind(40)  # Reserved reference ID
        with self.assertRaises(ValueError):
            reg.bind(6, marker_id=5)  # Duplicate marker binding

        # Check angle wraparound helpers
        self.assertAlmostEqual(angular_diff_mod180(179.0, -179.0), 2.0, places=3)
        self.assertAlmostEqual(angular_diff_mod180(90.0, -90.0), 0.0, places=3)
        self.assertAlmostEqual(angular_diff_mod180(85.0, -90.0), 5.0, places=3)

        # Calibration-free 2D heading + duplicate marker perimeter filtering
        det = VehicleMarkerDetector(preprocess_config=PreprocessConfig(mode="grayscale"))
        canvas = np.full((520, 720, 3), 210, dtype=np.uint8)
        upright = _rotated_marker_bgr(3, size_px=96, rot_deg=0.0)
        small_dup = cv2.resize(upright, (48, 48))
        turned = _rotated_marker_bgr(7, size_px=96, rot_deg=-90.0)  # Clockwise 90 => pointing 0 deg East
        canvas[60 : 60 + upright.shape[0], 80 : 80 + upright.shape[1]] = upright
        canvas[340:388, 80:128] = small_dup  # Smaller duplicate of ID 3
        canvas[120 : 120 + turned.shape[0], 420 : 420 + turned.shape[1]] = turned

        res = det.detect_detailed(canvas)
        self.assertEqual(res.detected_ids, [3, 7])
        d3 = next(d for d in res.detections if d.marker_id == 3)
        d7 = next(d for d in res.detections if d.marker_id == 7)
        # Kept larger ID 3 center (around y ~ 60 + half), NOT smaller duplicate around y=364
        self.assertLess(d3.center[1], 200.0)
        self.assertTrue(d3.heading_valid and d7.heading_valid)
        self.assertLess(abs(d3.angle_deg - 90.0), 8.0)
        self.assertLess(abs(d7.angle_deg - 0.0), 8.0)

    def test_b_continuous_tracking_prediction_history_and_stale_removal(self) -> None:
        det = VehicleMarkerDetector(preprocess_config=PreprocessConfig(mode="grayscale"))
        tracker = VehicleTracker(max_missing_frames=3, stationary_speed_px=8.0, stationary_confirm_frames=3, track_confirm_frames=2)

        def mk_frame(cx: int, cy: int, show: bool = True) -> np.ndarray:
            img = np.full((360, 480, 3), 215, dtype=np.uint8)
            if show:
                m = _rotated_marker_bgr(4, size_px=80, rot_deg=0.0)
                h, w = m.shape[:2]
                img[cy - h // 2 : cy - h // 2 + h, cx - w // 2 : cx - w // 2 + w] = m
            return img

        # Frames 1..3 moving east
        for x in (100, 130, 160):
            res = det.detect_detailed(mk_frame(x, 180, True))
            tracks = tracker.update(res.detections, dt=0.1)
        self.assertIn(4, tracks)
        self.assertEqual(tracks[4].track_state, "TRACKED")
        self.assertGreater(tracks[4].speed_px_per_sec, 40.0)
        self.assertIsNotNone(tracks[4].direction_deg)
        self.assertLess(abs(tracks[4].marker_heading_cam_deg - 90.0), 8.0)

        # Missing for 2 frames -> LOST_TEMP with predicted trajectory entries
        for _ in range(2):
            tracks = tracker.update([], dt=0.1)
            self.assertEqual(tracks[4].track_state, "LOST_TEMP")
            self.assertEqual(tracks[4].status, "LOST_TEMP")
            self.assertTrue(tracks[4].history_is_predicted[-1])

        # Reappears -> RECOVERED without creating duplicate track
        res_rec = det.detect_detailed(mk_frame(210, 180, True))
        tracks = tracker.update(res_rec.detections, dt=0.1)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[4].track_state, "RECOVERED")
        self.assertEqual(tracks[4].recovery_events, 1)

        # Stationary check retains independent marker heading once Kalman velocity settles
        for _ in range(9):
            res_st = det.detect_detailed(mk_frame(210, 180, True))
            tracks = tracker.update(res_st.detections, dt=0.1)
        self.assertTrue(tracks[4].is_stationary)
        self.assertEqual(tracks[4].status, "STATIONARY")
        self.assertLess(abs(tracks[4].marker_heading_cam_deg - 90.0), 8.0)

        # Missing > max_missing_frames -> pruned into removed_tracks as LOST
        for _ in range(5):
            tracks = tracker.update([], dt=0.1)
        self.assertNotIn(4, tracks)
        self.assertIn(4, tracker.removed_tracks)
        self.assertEqual(tracker.removed_tracks[4].track_state, "LOST")

    def test_c_aerial_spatial_calibration_validation_reload_and_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cal_path = Path(tmp) / "aerial_cal.json"
            aoi_w, aoi_h = 620, 440
            aoi_corners = build_aerial_aoi_corners(aoi_w, aoi_h)
            mapper = SpatialMapper(
                auto_load=False,
                config_path=cal_path,
                target_corners=aoi_corners,
                target_bounds=(0.0, 0.0, float(aoi_w), float(aoi_h)),
                target_space="aerial_aoi",
                expected_aoi_dims=(aoi_w, aoi_h),
            )
            # Collinear points must be rejected
            bad = mapper.estimate_from_points([(10, 10), (20, 10), (30, 10), (40, 20)], aoi_corners)
            self.assertFalse(bad.is_valid)

            # Valid perspective camera points (1280x720) -> AOI (620x440)
            cam_pts = [(160.0, 80.0), (1120.0, 90.0), (1160.0, 640.0), (120.0, 630.0)]
            val = mapper.estimate_from_points(
                cam_pts,
                aoi_corners,
                camera_resolution=(1280, 720),
                aoi_dimensions=(aoi_w, aoi_h),
            )
            self.assertTrue(val.is_valid)
            self.assertLess(val.reprojection_error_px, 1.0)
            mapper.save()

            # Reload matching dims -> valid
            reloaded = SpatialMapper(
                auto_load=True,
                config_path=cal_path,
                target_corners=aoi_corners,
                target_space="aerial_aoi",
                expected_aoi_dims=(aoi_w, aoi_h),
                expected_camera_res=(1280, 720),
            )
            self.assertTrue(reloaded.has_valid_homography)
            mapped_tl = reloaded.camera_to_facility((160.0, 80.0))
            self.assertIsNotNone(mapped_tl)
            self.assertLess(math.hypot(mapped_tl[0], mapped_tl[1]), 2.0)

            # Invalidate automatically when AOI dims change or camera resolution changes
            mismatch_aoi = SpatialMapper(
                auto_load=True,
                config_path=cal_path,
                target_corners=build_aerial_aoi_corners(800, 500),
                expected_aoi_dims=(800, 500),
            )
            self.assertFalse(mismatch_aoi.has_valid_homography)
            self.assertFalse(reloaded.validate_context(camera_resolution=(640, 480)))
            self.assertFalse(reloaded.has_valid_homography)

            # Malformed calibration file rejected safely
            cal_path.write_text("{corrupt", encoding="utf-8")
            broken = SpatialMapper(auto_load=True, config_path=cal_path)
            self.assertFalse(broken.has_valid_homography)

    def test_d_occupancy_dynamic_aerial_rois_and_source_isolation(self) -> None:
        pm = ParkingManager.from_aerial_facility()
        # Static photo bay stays STATIC_PHOTO occupied even if live camera reports unmatched/empty
        static_slot = next(s for s in pm.slots if s.static_status == "occupied")
        pm.sync_cv_occupancy({"P1": OccupancyObservation("P1", "available", "available", None, 0.0, 0.0, 0.0, False, False, 4, True)})
        self.assertIn("P1", pm.unmatched_cv_slot_ids)
        self.assertEqual(static_slot.status, "occupied")
        self.assertEqual(static_slot.occupancy_origin, "STATIC_PHOTO")

        rois = slot_rois_from_parking_slots(pm.slots)
        self.assertEqual([r.slot_id for r in rois], [s.slot_id for s in pm.slots])
        self.assertIsNotNone(rois[0].facility_polygon)

        # Synthetic SIM slot vs Live CV slot isolation
        avail_slot = next(s for s in pm.slots if s.status == "available")
        sim_ok, _ = pm.spawn_synthetic_vehicle()
        self.assertTrue(sim_ok)
        sim_v = next(v for v in pm.vehicles.values() if v.source == "SIM")
        pm.sync_cv_vehicle_observations({}, has_valid_homography=True, frame_seq=1)
        self.assertEqual(sim_v.source, "SIM")
        self.assertIsNotNone(avail_slot)

    def test_e_f_parking_verification_mismatch_and_cv_exit(self) -> None:
        pm = ParkingManager.from_aerial_facility()
        # Register V02 and advance simulation briefly so V05 dispatches cleanly out of entrance_queue
        pm.register_vehicle(2, source="CAM")
        pm.register_vehicle(5, source="CAM")
        for _ in range(40):
            pm.update_vehicles(0.05)
            if 2 in pm.vehicles and 5 in pm.vehicles:
                break
        v2 = pm.vehicles[2]
        v5 = pm.vehicles[5]
        s2 = pm._slot_lookup[v2.assigned_slot_id]
        s5 = pm._slot_lookup[v5.assigned_slot_id]
        avail_third = next(s for s in pm.slots if s.status == "available" and s.slot_id not in (s2.slot_id, s5.slot_id))

        class _MockTrack:
            def __init__(self, mid, pos, hdg, stationary=True, state="TRACKED", region="FACILITY"):
                self.marker_id = mid
                self.current_center = pos
                self.facility_pos = pos
                self.marker_heading_aoi_deg = hdg
                self.speed_px_per_sec = 0.0 if stationary else 30.0
                self.direction_deg = None
                self.is_stationary = stationary
                self.detection_confidence = 1.0
                self.last_seen_timestamp = 1.0
                self.track_state = state
                self.region = region

        # 1. Inside own slot, moving -> ENTERING_SLOT (must NOT confirm parked!)
        pm.sync_cv_vehicle_observations(
            {2: _MockTrack(2, s2.park_pos, s2.orientation_deg, stationary=False)},
            has_valid_homography=True,
        )
        self.assertEqual(v2.parking_verification_state, "ENTERING_SLOT")

        # 2. Stationary inside own slot, wrong heading (off by 45 deg) -> NOT verified
        pm.sync_cv_vehicle_observations(
            {2: _MockTrack(2, s2.park_pos, s2.orientation_deg + 45.0, stationary=True)},
            has_valid_homography=True,
        )
        self.assertFalse(v2.cv_angle_valid)
        self.assertNotEqual(v2.parking_verification_state, "CV_PARKED_VERIFIED")

        # 3. Stationary + opposite mod-180 heading (within tolerance!) for N confirm frames -> CV_PARKED_VERIFIED
        opp_hdg = (s2.orientation_deg + 180.0 - 8.0)
        for _ in range(config.PARKING_VERIFY_CONFIRM_FRAMES):
            pm.sync_cv_vehicle_observations(
                {
                    2: _MockTrack(2, s2.park_pos, opp_hdg, stationary=True),
                    5: _MockTrack(5, avail_third.park_pos, avail_third.orientation_deg, stationary=True),
                },
                has_valid_homography=True,
            )
        self.assertEqual(v2.parking_verification_state, "CV_PARKED_VERIFIED")
        self.assertEqual(s2.status, "occupied")
        self.assertEqual(s2.occupancy_origin, "LIVE_CAMERA")
        # V05 entered avail_third instead of s5 -> PARKING_MISMATCH; s5 remains unverified!
        self.assertEqual(v5.parking_verification_state, "PARKING_MISMATCH")
        self.assertEqual(v5.observed_slot_id, avail_third.slot_id)
        self.assertEqual(s5.status, "reserved")
        self.assertTrue(len(pm.cv_mismatch_alerts) >= 1)

        # 4. Brief LOST_TEMP or moving inside own polygon must NEVER release s2
        for _ in range(4):
            pm.sync_cv_vehicle_observations(
                {2: _MockTrack(2, s2.park_pos, opp_hdg, stationary=True, state="LOST_TEMP")},
                has_valid_homography=True,
            )
        self.assertEqual(v2.parking_verification_state, "CV_PARKED_VERIFIED")
        self.assertEqual(s2.status, "occupied")

        # Moving within s2 polygon resets exit streak
        shifted = (s2.park_pos[0] + 4.0, s2.park_pos[1] - 4.0)
        pm.sync_cv_vehicle_observations(
            {2: _MockTrack(2, shifted, opp_hdg, stationary=False)},
            has_valid_homography=True,
        )
        self.assertEqual(v2.cv_exit_streak, 0)
        self.assertEqual(s2.status, "occupied")

        # 5. Moving outside s2 toward EXIT for CV_EXIT_CONFIRM_FRAMES -> releases s2 cleanly ONCE
        aisle_pt = (pm.exit_pos[0], pm.exit_pos[1])
        for _ in range(config.CV_EXIT_CONFIRM_FRAMES):
            pm.sync_cv_vehicle_observations(
                {2: _MockTrack(2, aisle_pt, 0.0, stationary=False, region="EXIT")},
                has_valid_homography=True,
            )
        self.assertEqual(s2.status, "available")
        self.assertIsNone(s2.vehicle_id)
        self.assertNotIn(2, pm.vehicles)
        self.assertTrue(len(pm.completed_lifecycles) >= 1)
        ok_cons, issues = pm.validate_state_consistency()
        self.assertTrue(ok_cons, msg=f"Consistency errors: {issues}")

    def test_g_end_to_end_calibrated_aerial_digital_twin_and_demos(self) -> None:
        # Full E2E test with live synthetic video stream mapped into actual photo2 AOI coordinates
        sim = AerialParkingSimulator(use_webcam=False, headless=False)
        aoi_w, aoi_h = sim.aoi_w, sim.aoi_h
        cam_w, cam_h = 1280, 720
        aoi_corners = build_aerial_aoi_corners(aoi_w, aoi_h)
        # Identity-scaled perspective homography from camera rectangle -> extracted AOI bounds
        cam_corners = [(100.0, 60.0), (1180.0, 60.0), (1180.0, 660.0), (100.0, 660.0)]
        sim.spatial_mapper.estimate_from_points(
            cam_corners,
            aoi_corners,
            camera_resolution=(cam_w, cam_h),
            aoi_dimensions=(aoi_w, aoi_h),
        )
        self.assertTrue(sim.spatial_mapper.has_valid_homography)
        # Query actual intelligent allocator choice for first arrival and an alternative wrong bay
        avail_ids = [s.slot_id for s in sim.manager.slots if s.status == "available"]
        occ_ids = {s.slot_id for s in sim.manager.slots if s.status != "available"}
        best_evals = sim.manager.planner.evaluate_slots_multifactor(avail_ids, occupied_slot_ids=occ_ids)
        slot_target = sim.manager._slot_lookup[best_evals[0].slot_id]
        slot_wrong = sim.manager._slot_lookup[best_evals[-1].slot_id]
        cam_target = sim.spatial_mapper.facility_to_camera([slot_target.park_pos])[0]
        cam_wrong = sim.spatial_mapper.facility_to_camera([slot_wrong.park_pos])[0]
        cam_exit = sim.spatial_mapper.facility_to_camera([sim.manager.exit_pos])[0]

        def mk_cam_scene(v2_pos, v2_rot, v5_pos=None) -> np.ndarray:
            frame = np.full((cam_h, cam_w, 3), 210, dtype=np.uint8)
            items = [(2, v2_pos, v2_rot)]
            if v5_pos is not None:
                items.append((5, v5_pos, 0.0))
            for mid, pt, rot in items:
                if pt is None:
                    continue
                m = _rotated_marker_bgr(mid, size_px=64, rot_deg=rot)
                mh, mw = m.shape[:2]
                cx, cy = int(round(pt[0])), int(round(pt[1]))
                x0 = max(0, min(cam_w - mw, cx - mw // 2))
                y0 = max(0, min(cam_h - mh, cy - mh // 2))
                frame[y0 : y0 + mh, x0 : x0 + mw] = m
            return frame

        state_box = {"phase": "park"}

        class _DynamicSceneCap:
            def __init__(self) -> None:
                self._opened = True

            def isOpened(self) -> bool:
                return self._opened

            def read(self):
                if not self._opened:
                    return False, None
                time.sleep(0.025)
                ph = state_box["phase"]
                if ph == "park":
                    return True, mk_cam_scene(cam_target, 0.0, cam_wrong)
                if ph == "occlude":
                    return True, mk_cam_scene(None, 0.0, cam_wrong)
                if ph == "recover":
                    return True, mk_cam_scene(cam_target, 0.0, cam_wrong)
                return True, mk_cam_scene(cam_exit, -90.0, cam_wrong)

            def release(self) -> None:
                self._opened = False

        feed = WebcamFeed(
            capture_factory=_DynamicSceneCap,
            spatial_mapper=sim.spatial_mapper,
            slot_rois=sim._aerial_slot_rois,
            aoi_dimensions=(aoi_w, aoi_h),
            entrance_pos=sim.manager.entrance_pos,
            exit_pos=sim.manager.exit_pos,
        )
        sim.webcam = feed
        feed.start()
        out_dir = config.EVALUATION_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        saved_verified = False
        occlude_frames = 0
        try:
            deadline = time.monotonic() + 14.0
            while time.monotonic() < deadline:
                sim.step(0.04)
                v2 = sim.manager.vehicles.get(2)
                v5 = sim.manager.vehicles.get(5)
                if (
                    state_box["phase"] == "park"
                    and v2 is not None
                    and v5 is not None
                    and v2.parking_verification_state == "CV_PARKED_VERIFIED"
                    and v5.parking_verification_state == "PARKING_MISMATCH"
                ):
                    if not saved_verified:
                        sim.render()
                        pygame.image.save(sim.screen, str(out_dir / "demo_cv_verified_and_mismatch.png"))
                        mon = render_cv_monitor_tab(
                            6,
                            build_aerial_infrastructure_stages(),
                            telemetry=sim._build_monitor_telemetry(),
                        )
                        self.assertEqual(mon.shape, (660, 1260, 3))
                        cv2.imwrite(str(out_dir / "demo_cv_telemetry_dashboard.png"), mon)
                        if sim._latest_cv.cv_composite_frame is not None:
                            cv2.imwrite(str(out_dir / "demo_webcam_aruco_tracking.png"), sim._latest_cv.cv_composite_frame)
                        saved_verified = True
                        state_box["phase"] = "occlude"
                elif state_box["phase"] == "occlude":
                    occlude_frames += 1
                    self.assertEqual(slot_target.status, "occupied")
                    if occlude_frames >= 4:
                        state_box["phase"] = "recover"
                elif state_box["phase"] == "recover":
                    if v2 is not None and v2.cv_track_state in ("TRACKED", "RECOVERED"):
                        self.assertEqual(v2.parking_verification_state, "CV_PARKED_VERIFIED")
                        state_box["phase"] = "exit"
                elif state_box["phase"] == "exit":
                    if 2 not in sim.manager.vehicles and len(sim.manager.completed_lifecycles) >= 1:
                        sim.render()
                        pygame.image.save(sim.screen, str(out_dir / "demo_cv_exit_released.png"))
                        break
                time.sleep(0.015)

            self.assertTrue(saved_verified, "V02 failed CV_PARKED_VERIFIED + V05 mismatch during E2E stream")
            self.assertNotIn(2, sim.manager.vehicles, "V02 failed to complete CV departure")
            self.assertEqual(slot_target.status, "available")
            self.assertTrue(len(sim.manager.completed_lifecycles) >= 1)
            self.assertTrue((out_dir / "demo_cv_verified_and_mismatch.png").exists())
            self.assertTrue((out_dir / "demo_cv_telemetry_dashboard.png").exists())
            self.assertTrue((out_dir / "demo_cv_exit_released.png").exists())
        finally:
            feed.stop()
            pygame.quit()

    def test_h_automatic_calibration_save_retry_fallback_and_invalidation(self) -> None:
        import src.spatial_mapper as sm_mod

        self.assertFalse(hasattr(sm_mod, "run_interactive_aerial_calibration"))
        self.assertFalse(hasattr(AerialParkingSimulator, "_trigger_aoi_calibration"))

        with tempfile.TemporaryDirectory() as tmp:
            cal_path = Path(tmp) / "auto_aerial_homography.json"
            sim = AerialParkingSimulator(use_webcam=False, headless=True)
            aoi_w, aoi_h = sim.aoi_w, sim.aoi_h
            aoi_corners = build_aerial_aoi_corners(aoi_w, aoi_h)
            mapper = SpatialMapper(
                auto_load=False,
                config_path=cal_path,
                target_corners=aoi_corners,
                target_bounds=(0.0, 0.0, float(aoi_w), float(aoi_h)),
                target_space="aerial_aoi",
                expected_aoi_dims=(aoi_w, aoi_h),
                expected_source_dims=sim._source_dims,
            )

            def mk_frame(cam_w: int, cam_h: int, with_refs: bool, veh_center: tuple) -> np.ndarray:
                img = np.full((cam_h, cam_w, 3), 215, dtype=np.uint8)
                if with_refs:
                    pts = [(90, 80), (cam_w - 90, 80), (cam_w - 90, cam_h - 80), (90, cam_h - 80)]
                    for rid, (px, py) in zip(config.REFERENCE_MARKER_IDS, pts):
                        m = _rotated_marker_bgr(rid, size_px=64, rot_deg=0.0)
                        mh, mw = m.shape[:2]
                        img[py - mh // 2 : py - mh // 2 + mh, px - mw // 2 : px - mw // 2 + mw] = m
                mv = _rotated_marker_bgr(3, size_px=64, rot_deg=0.0)
                mh, mw = mv.shape[:2]
                vx, vy = veh_center
                img[vy - mh // 2 : vy - mh // 2 + mh, vx - mw // 2 : vx - mw // 2 + mw] = mv
                return img

            phase = {"mode": "no_refs"}

            class _AutoCalCap:
                def __init__(self) -> None:
                    self._opened = True

                def isOpened(self) -> bool:
                    return self._opened

                def read(self):
                    if not self._opened:
                        return False, None
                    time.sleep(0.025)
                    m = phase["mode"]
                    if m == "no_refs":
                        return True, mk_frame(1280, 720, False, (640, 360))
                    if m == "with_refs":
                        return True, mk_frame(1280, 720, True, (640, 360))
                    # Resolution change -> invalidates old homography & recalculates automatically
                    return True, mk_frame(800, 600, True, (400, 300))

                def release(self) -> None:
                    self._opened = False

            feed = WebcamFeed(
                capture_factory=_AutoCalCap,
                spatial_mapper=mapper,
                slot_rois=sim._aerial_slot_rois,
                aoi_dimensions=(aoi_w, aoi_h),
                source_dimensions=sim._source_dims,
                entrance_pos=sim.manager.entrance_pos,
                exit_pos=sim.manager.exit_pos,
                auto_save_calibration=True,
            )
            sim.webcam = feed
            feed.start()
            try:
                # 1. No refs -> stays uncalibrated, tracks in camera coordinates, NEVER fabricates AOI coords
                t0 = time.monotonic() + 3.0
                saw_cam_only = False
                while time.monotonic() < t0:
                    sim.step(0.03)
                    snap = sim._latest_cv
                    if snap.is_active and not snap.is_warming_up and 3 in snap.tracks:
                        self.assertFalse(snap.has_homography)
                        self.assertIsNone(snap.tracks[3].facility_pos)
                        saw_cam_only = True
                        break
                    time.sleep(0.02)
                self.assertTrue(saw_cam_only, "Expected camera-space tracking before reference markers appear")

                # 2. Refs 40-43 appear -> automatic calibration + save without ANY manual key/click
                phase["mode"] = "with_refs"
                t1 = time.monotonic() + 4.0
                locked = False
                while time.monotonic() < t1:
                    sim.step(0.03)
                    snap = sim._latest_cv
                    if snap.has_homography and 3 in snap.tracks and snap.tracks[3].facility_pos is not None:
                        locked = True
                        break
                    time.sleep(0.02)
                self.assertTrue(locked, "Expected automatic calibration lock once refs 40-43 became visible")
                self.assertTrue(cal_path.exists(), "Expected automatic calibration file persistence")

                # 3. Reload saved calibration cleanly with matching context
                reloaded = SpatialMapper(
                    auto_load=True,
                    config_path=cal_path,
                    target_corners=aoi_corners,
                    target_space="aerial_aoi",
                    expected_aoi_dims=(aoi_w, aoi_h),
                    expected_source_dims=sim._source_dims,
                    expected_camera_res=(1280, 720),
                )
                self.assertTrue(reloaded.has_valid_homography)

                # 4. Live camera resolution changes (1280x720 -> 800x600) -> auto-invalidates and recalculates
                phase["mode"] = "res_change"
                t2 = time.monotonic() + 4.0
                recal_ok = False
                while time.monotonic() < t2:
                    sim.step(0.03)
                    snap = sim._latest_cv
                    if snap.camera_resolution == (800, 600) and snap.has_homography:
                        recal_ok = True
                        break
                    time.sleep(0.02)
                self.assertTrue(recal_ok, "Expected automatic recalculation after camera resolution change")
            finally:
                feed.stop()


if __name__ == "__main__":
    unittest.main()
