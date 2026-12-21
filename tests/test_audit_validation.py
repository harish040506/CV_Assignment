"""
Strict Audit Validation Suite:
  1. Multi-vehicle OBB collision avoidance (following, sudden stop, red signals,
     conflicting intersections, simultaneous turns, narrow road head-on hold).
  2. Deterministic persistent dynamic rerouting + no-alternative-route recovery.
  3. Calibration loading, scale factor, invalid calibration gating, & 3D pose sensitivity.
  4. Textured & foreground occupancy confusion matrix, out-of-FOV 'unknown', & PM sync.
  5. End-to-end WebcamFeed -> CV Pipeline -> ParkingSimulator -> ParkingManager lifecycle.
"""

import math
import os
from pathlib import Path
import tempfile
import time
import unittest

import cv2
import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import config
from src.camera_calibration import CalibrationResult, CameraCalibrator, save_calibration
from src.collision_manager import vehicles_overlap_obb
from src.marker_detector import VehicleMarkerDetector
from src.marker_generator import create_marker_image
from src.motion_analyzer import MotionAnalyzer
from src.occupancy_detector import OccupancyDetector, SlotROI, default_slot_rois
from src.parking_manager import ParkingManager, Vehicle
from src.pose_estimator import PoseEstimator
from src.simulator import ParkingSimulator
from src.spatial_mapper import FACILITY_CORNERS, SpatialMapper
from src.traffic_signal import SIGNAL_GREEN, SIGNAL_RED


def _marker_bgr(marker_id: int, size_px: int = 140) -> np.ndarray:
    aruco_dict = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICT_NAME)
    gray = create_marker_image(marker_id, aruco_dict)
    return cv2.resize(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), (size_px, size_px))


def _assert_no_obb_overlaps(test_case: unittest.TestCase, pm: ParkingManager, step_label: str) -> None:
    vehicles = list(pm.vehicles.values())
    for i in range(len(vehicles)):
        for j in range(i + 1, len(vehicles)):
            a, b = vehicles[i], vehicles[j]
            if a.state == "parked" and b.state == "parked":
                continue
            ov = vehicles_overlap_obb(
                a.render_x,
                a.render_y,
                a.display_angle_deg,
                b.render_x,
                b.render_y,
                b.display_angle_deg,
                margin_px=0.0,
            )
            dist = math.hypot(a.render_x - b.render_x, a.render_y - b.render_y)
            test_case.assertFalse(
                ov,
                f"OBB overlap at {step_label}: V{a.vehicle_id}({a.render_x:.1f},{a.render_y:.1f},{a.display_angle_deg:.0f}) "
                f"vs V{b.vehicle_id}({b.render_x:.1f},{b.render_y:.1f},{b.display_angle_deg:.0f}), dist={dist:.1f}px",
            )


class _ScriptedCapture:
    """Deterministic OpenCV VideoCapture-compatible frame source for integration tests."""

    def __init__(self, frames: list) -> None:
        self._frames = list(frames)
        self._idx = 0
        self._opened = True

    def isOpened(self) -> bool:
        return self._opened

    def read(self):
        if not self._opened or not self._frames:
            return False, None
        idx = min(self._idx, len(self._frames) - 1)
        frame = self._frames[idx].copy()
        self._idx += 1
        return True, frame

    def release(self) -> None:
        self._opened = False


class TestAuditValidation(unittest.TestCase):
    def test_collision_following_and_sudden_stop(self) -> None:
        """Two vehicles following in the same lane must maintain separation even on sudden stop."""
        pm = ParkingManager(allocation_mode="baseline")
        # Assign P7 (lead) then P8 (trailing) along W_S -> W_M -> Middle-West
        ok1, _ = pm.register_vehicle(1, source="CAM")
        self.assertTrue(ok1)
        for _ in range(25):  # Let V1 advance cleanly past entrance gate (~87.5 px)
            pm.update_vehicles(0.025)
        ok2, _ = pm.register_vehicle(2, source="CAM")
        self.assertTrue(ok2)
        self.assertIn(2, pm.vehicles)

        saw_sudden_brake = False
        for tick in range(460):
            # Force lead vehicle V1 to suddenly brake/stop on corridor for 1.5s while V2 trails behind
            if 45 <= tick <= 110 and 1 in pm.vehicles and pm.vehicles[1].state == "moving":
                v1 = pm.vehicles[1]
                v1.blocked_no_route = True
            elif tick == 111 and 1 in pm.vehicles:
                pm.vehicles[1].blocked_no_route = False

            pm.update_vehicles(0.025)
            _assert_no_obb_overlaps(self, pm, f"follow_tick={tick}")

            if 1 in pm.vehicles and 2 in pm.vehicles and pm.vehicles[1].state == "moving":
                d = math.hypot(
                    pm.vehicles[1].render_x - pm.vehicles[2].render_x,
                    pm.vehicles[1].render_y - pm.vehicles[2].render_y,
                )
                self.assertGreaterEqual(d, 55.0, f"Inline gap collapsed to {d:.1f}px")
                if pm.vehicles[2].wait_reason == "VEHICLE_AHEAD" and pm.vehicles[2].speed_factor < 0.2:
                    saw_sudden_brake = True

        self.assertTrue(saw_sudden_brake)
        self.assertEqual(pm.occupied_count, 2)

    def test_collision_red_signal_conflicting_intersections_and_turns(self) -> None:
        """
        Verify:
          - Approaching RED signal stops cleanly inside [30, 64] px stop zone.
          - Conflicting perpendicular approaches at intersections yield cleanly without OBB overlap.
          - Simultaneous exits/entries turning at adjacent junctions never overlap.
        """
        pm = ParkingManager(allocation_mode="intelligent")

        # Park 3 vehicles via direct state setup into P7 (exiting west), P1 (exiting), plus 2 moving from Entrance
        pm._prefill_nearly_full()
        # Keep only P7, P8, P1 occupied and release the rest
        for s in pm.slots:
            if s.slot_id not in ("P1", "P7", "P8"):
                if s.vehicle_id in pm.vehicles:
                    del pm.vehicles[s.vehicle_id]
                    if s.vehicle_id in pm.registration_order:
                        pm.registration_order.remove(s.vehicle_id)
                s.status = "available"
                s.vehicle_id = None

        # Adaptive conflict check on W_M: force P7/P8 westbound detour across W_M
        # at the same moment V10 approaches W_M northbound -> true NS vs EW conflict!
        sig_wm = pm.signal_manager.get_signal("W_M")
        assert sig_wm is not None
        p7_slot = pm._slot_lookup["P7"]
        ok_n, _ = pm.register_vehicle(10, source="CAM")
        self.assertTrue(ok_n)

        stopped_for_red = False
        saw_intersection_or_ahead_yield = False

        for tick in range(520):
            if tick == 35:
                pm.toggle_road_blockage("East-Lower")
            if tick == 40:
                # Exit P7 and P8 westbound through W_M while V10 approaches northbound
                pm.request_vehicle_exit(p7_slot.vehicle_id)
                p8_vid = pm._slot_lookup["P8"].vehicle_id
                if p8_vid is not None:
                    pm.request_vehicle_exit(p8_vid)
            if tick == 65:
                pm.register_vehicle(11, source="CAM")
            if tick == 105:
                pm.register_vehicle(12, source="CAM")

            pm.update_vehicles(0.025)
            _assert_no_obb_overlaps(self, pm, f"inter_tick={tick}")

            for v in pm.vehicles.values():
                if v.wait_reason == "SIGNAL":
                    stopped_for_red = True
                    next_n = v.route_nodes[1] if len(v.route_nodes) >= 2 else None
                    if next_n and pm.signal_manager.get_signal(next_n) is not None:
                        sig = pm.signal_manager.get_signal(next_n)
                        assert sig is not None
                        dist = math.hypot(sig.pos[0] - v.x, sig.pos[1] - v.y)
                        self.assertGreaterEqual(dist, 58.0)
                        self.assertLessEqual(dist, 78.0)
                elif v.wait_reason in ("INTERSECTION", "VEHICLE_AHEAD"):
                    saw_intersection_or_ahead_yield = True

        self.assertTrue(stopped_for_red)
        self.assertTrue(saw_intersection_or_ahead_yield)

    def test_collision_narrow_road_head_on_prevention(self) -> None:
        """Two opposing vehicles on the same centerline (lat=0, narrow road) must stop safely without passing through."""
        pm = ParkingManager()
        p_w1 = pm.planner.get_node_pos("W_M")
        p_e1 = pm.planner.get_node_pos("E_M")
        v1 = Vehicle(
            vehicle_id=1, display_label="V01", source="CAM", assigned_slot_id="P9",
            x=p_w1[0] + 60.0, y=p_w1[1], render_x=p_w1[0] + 60.0, render_y=p_w1[1],
            angle_deg=0.0, display_angle_deg=0.0, lane_shift=0.0,
            waypoints=[p_e1], segment_ids=["Middle-West"], route_nodes=["W_M", "E_M"],
            state="moving",
        )
        v2 = Vehicle(
            vehicle_id=2, display_label="V02", source="CAM", assigned_slot_id="P7",
            x=p_w1[0] + 240.0, y=p_w1[1], render_x=p_w1[0] + 240.0, render_y=p_w1[1],
            angle_deg=180.0, display_angle_deg=180.0, lane_shift=0.0,
            waypoints=[p_w1], segment_ids=["Middle-West"], route_nodes=["E_M", "W_M"],
            state="moving",
        )
        pm.vehicles = {1: v1, 2: v2}
        pm.registration_order = [1, 2]

        # Test direct CollisionManager decision at zero lateral separation
        dec1 = pm.collision_manager.evaluate_vehicle_motion(
            v1, [v1, v2], pm.signal_manager, ux=1.0, uy=0.0
        )
        dec2 = pm.collision_manager.evaluate_vehicle_motion(
            v2, [v1, v2], pm.signal_manager, ux=-1.0, uy=0.0
        )
        self.assertGreaterEqual(dec1.speed_factor, 0.0)
        self.assertGreaterEqual(dec2.speed_factor, 0.0)

        # Advance them toward each other on narrow centerline (lane_shift forced 0)
        for tick in range(140):
            d1 = pm.collision_manager.evaluate_vehicle_motion(v1, [v1, v2], pm.signal_manager, 1.0, 0.0, lookahead_px=4.0)
            d2 = pm.collision_manager.evaluate_vehicle_motion(v2, [v1, v2], pm.signal_manager, -1.0, 0.0, lookahead_px=4.0)
            v1.x += 140.0 * 0.025 * d1.speed_factor
            v2.x -= 140.0 * 0.025 * d2.speed_factor
            v1.render_x, v1.render_y = v1.x, v1.y
            v2.render_x, v2.render_y = v2.x, v2.y
            _assert_no_obb_overlaps(self, pm, f"narrow_headon={tick}")
            self.assertLess(v1.x, v2.x, "Opposing narrow-road vehicles passed through each other")

    def test_deterministic_dynamic_rerouting_and_no_route_fallback(self) -> None:
        """
        1. Vehicle starts travelling along W_S -> W_M (West-Lower).
        2. While mid-way on West-Lower, West-Lower is permanently blocked.
        3. Vehicle detects invalid route, computes South-Lane detour, follows it,
           and reaches its assigned slot P7.
        4. When NO alternative path exists (both West-Lower & South-Lane blocked),
           vehicle halts cleanly with NO_ROUTE instead of driving onto blocked road,
           then recovers when South-Lane reopens.
        """
        pm = ParkingManager(allocation_mode="intelligent")
        ok, _ = pm.register_vehicle(3, source="CAM")
        self.assertTrue(ok)
        v = pm.vehicles[3]
        self.assertEqual(v.assigned_slot_id, "P7")
        initial_nodes = list(v.route_nodes)
        self.assertIn("W_M", initial_nodes)

        # Advance until actively mid-way on West-Lower (between W_S y=566 and W_M y=366)
        entered_west_lower = False
        for _ in range(80):
            pm.update_vehicles(0.025)
            if v.route_nodes[:2] == ["W_S", "W_M"] and 430.0 <= v.y <= 545.0:
                entered_west_lower = True
                break
        self.assertTrue(entered_west_lower, "Vehicle did not enter West-Lower as expected")

        # Trigger persistent blockage while mid-route
        now_blocked = pm.toggle_road_blockage("West-Lower")
        self.assertTrue(now_blocked)
        self.assertGreaterEqual(pm.reroute_count, 1)
        self.assertIn("S_MID", v.route_nodes, f"Expected South-Lane detour, got {v.route_nodes}")
        self.assertNotIn("West-Lower", [s for s in v.segment_ids if s is not None])

        # Record trajectory and ensure it hits S_MID, leaves West-Lower permanently blocked, and parks in P7
        visited_south_detour = False
        for _ in range(950):
            pm.update_vehicles(0.025)
            self.assertTrue(pm.planner.is_segment_blocked("West-Lower"))
            if v.x >= 350.0 and v.y >= 540.0:
                visited_south_detour = True
            if v.state == "parked":
                break

        self.assertTrue(visited_south_detour)
        self.assertEqual(v.state, "parked")
        self.assertEqual(pm._slot_lookup["P7"].status, "occupied")

        # Case B: No alternative route exists -> block South-Lane while West-Lower is STILL blocked
        pm.toggle_road_blockage("South-Lane")
        ok2, _ = pm.register_vehicle(4, source="CAM")
        self.assertFalse(ok2, "Dispatch when all exit corridors from ENTRANCE are blocked should fail gracefully")

        # Now spawn a vehicle while South-Lane is open, then cut off South-Lane & East-Upper mid-way
        pm.toggle_road_blockage("South-Lane")  # Open temporarily
        ok3, _ = pm.register_vehicle(6, source="CAM")
        self.assertTrue(ok3)
        v6 = pm.vehicles[6]
        for _ in range(40):
            pm.update_vehicles(0.025)
        # Cut off South-Lane while West-Lower is already blocked -> zero valid routes out of W_S / S_MID area
        pm.toggle_road_blockage("South-Lane")
        self.assertTrue(v6.blocked_no_route)
        self.assertEqual(v6.wait_reason, "NO_ROUTE")
        frozen_pos = (v6.x, v6.y)
        for _ in range(40):
            pm.update_vehicles(0.025)
        self.assertAlmostEqual(v6.x, frozen_pos[0], places=3)
        self.assertAlmostEqual(v6.y, frozen_pos[1], places=3)
        self.assertNotEqual(v6.state, "parked")

        # Reopen South-Lane and confirm recovery to assigned slot
        pm.toggle_road_blockage("South-Lane")
        for _ in range(950):
            pm.update_vehicles(0.025)
            if v6.state == "parked":
                break
        self.assertEqual(v6.state, "parked")

    def test_pose_estimation_calibration_validation_and_sensitivity(self) -> None:
        """
        Verify file calibration reload, physical marker scaling, strict rejection of
        invalid calibration, and expected XYZ + yaw deltas when marker moves/rotates.
        """
        cols, rows = config.CHESSBOARD_SIZE
        sq = 32
        board = np.full(((rows + 3) * sq, (cols + 3) * sq), 255, dtype=np.uint8)
        for r in range(rows + 1):
            for c in range(cols + 1):
                if (r + c) % 2 == 0:
                    board[(r + 1) * sq : (r + 2) * sq, (c + 1) * sq : (c + 2) * sq] = 0
        board_bgr = cv2.cvtColor(board, cv2.COLOR_GRAY2BGR)
        bh, bw = board_bgr.shape[:2]
        src = np.float32([[0, 0], [bw, 0], [bw, bh], [0, bh]])
        tilts = [
            [(180, 110), (1040, 130), (1010, 610), (200, 600)],
            [(220, 90), (1060, 150), (990, 640), (160, 580)],
            [(150, 140), (980, 95), (1050, 590), (230, 635)],
            [(240, 130), (1010, 115), (960, 570), (260, 590)],
        ]
        views = [
            cv2.warpPerspective(board_bgr, cv2.getPerspectiveTransform(src, np.float32(dst)), (1280, 720), borderValue=(220, 220, 220))
            for dst in tilts
        ]
        calib = CameraCalibrator().calibrate_from_images(views, min_views=4)

        with tempfile.TemporaryDirectory() as tmp:
            calib_file = Path(tmp) / "cal.json"
            save_calibration(calib, calib_file)
            pe = PoseEstimator(auto_load=False)
            self.assertFalse(pe.has_calibration)
            self.assertTrue(pe.reload_calibration(calib_file))
            self.assertTrue(pe.has_calibration)

        # Invalid/corrupted CalibrationResult MUST disable metric output
        bad_calib = CalibrationResult(
            camera_matrix=np.array([[-500.0, 0.0, 640.0], [0.0, 500.0, 360.0], [0.0, 0.0, 1.0]]),
            dist_coeffs=np.zeros((1, 5)),
            reprojection_error=0.5,
            image_size=(1280, 720),
            board_size=config.CHESSBOARD_SIZE,
            square_size_m=0.025,
            num_images=4,
            calibrated_at="invalid",
        )
        bad_pe = PoseEstimator(calibration=bad_calib, marker_size_m=0.05, auto_load=False)
        self.assertFalse(bad_pe.has_calibration)

        det = VehicleMarkerDetector()
        m0 = _marker_bgr(0, 160)

        def _render(cx: int, cy: int, size_px: int = 160, angle: float = 0.0):
            canvas = np.full((720, 1280, 3), 200, dtype=np.uint8)
            patch = cv2.resize(m0, (size_px, size_px))
            if abs(angle) > 1e-3:
                rm = cv2.getRotationMatrix2D((size_px / 2.0, size_px / 2.0), angle, 1.0)
                patch = cv2.warpAffine(patch, rm, (size_px, size_px), borderValue=(255, 255, 255))
            canvas[cy - size_px // 2 : cy + size_px // 2, cx - size_px // 2 : cx + size_px // 2] = patch
            return det.detect_detailed(canvas)

        res_c = _render(640, 360)
        self.assertEqual(bad_pe.estimate_poses(res_c.detections), [])
        vis_uncal = bad_pe.draw_poses(res_c.annotated_frame, [], res_c.detections)
        self.assertEqual(vis_uncal.shape, (720, 1280, 3))

        pe_small = PoseEstimator(calibration=calib, marker_size_m=0.05, auto_load=False)
        pe_large = PoseEstimator(calibration=calib, marker_size_m=0.10, auto_load=False)

        p_c = pe_small.estimate_poses(res_c.detections)[0]
        p_c_big = pe_large.estimate_poses(res_c.detections)[0]
        # Doubling configured marker size must double metric translation depth
        self.assertAlmostEqual(p_c_big.distance_m / p_c.distance_m, 2.0, places=1)

        p_r = pe_small.estimate_poses(_render(820, 360).detections)[0]
        p_u = pe_small.estimate_poses(_render(640, 240).detections)[0]
        p_far = pe_small.estimate_poses(_render(640, 360, size_px=110).detections)[0]
        p_rot = pe_small.estimate_poses(_render(640, 360, angle=30.0).detections)[0]

        self.assertGreater(p_r.position_m[0], p_c.position_m[0] + 0.02)
        self.assertLess(p_u.position_m[1], p_c.position_m[1] - 0.02)
        self.assertGreater(p_far.position_m[2], p_c.position_m[2] + 0.04)
        self.assertGreater(abs(p_rot.euler_deg[2] - p_c.euler_deg[2]), 15.0)

    def test_occupancy_confusion_matrix_foreground_unknown_and_pm_sync(self) -> None:
        """
        Verify ROI mapping, ArUco occupancy, MOG2 foreground occupancy, out-of-FOV 'unknown',
        temporal confirmation delay, confusion matrix metrics, and ParkingManager synchronization.
        """
        mapper = SpatialMapper(auto_load=False)
        mapper.estimate_from_points([(80, 60), (1200, 60), (1200, 660), (80, 660)], FACILITY_CORNERS)

        rois = default_slot_rois()
        occ_aruco = OccupancyDetector(slot_rois=rois, confirm_frames=3, mode="aruco")
        occ_fg = OccupancyDetector(slot_rois=default_slot_rois(), confirm_frames=3, mode="foreground")
        motion = MotionAnalyzer(min_contour_area=300)
        det = VehicleMarkerDetector()

        gt_occupied = {"P1": 0, "P4": 1, "P6": 2, "P9": 3, "P12": 4}
        rng = np.random.default_rng(77)
        bg = np.clip(185 + rng.integers(-5, 6, size=(720, 1280, 3), dtype=np.int16), 0, 255).astype(np.uint8)
        for roi in rois:
            x, y, w, h = roi.facility_rect
            pts = np.round(mapper.facility_to_camera([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])).astype(np.int32)
            cv2.polylines(bg, [pts], True, (130, 130, 130), 2)
        for _ in range(10):
            motion.analyze(bg, [])

        occ_frame = bg.copy()
        for sid, mid in gt_occupied.items():
            r = next(r for r in rois if r.slot_id == sid)
            x, y, w, h = r.facility_rect
            pts = np.round(mapper.facility_to_camera([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])).astype(np.int32)
            cx, cy = int(np.mean(pts[:, 0])), int(np.mean(pts[:, 1]))
            cv2.rectangle(occ_frame, (cx - 42, cy - 42), (cx + 42, cy + 42), (40, 50, 65), -1)
            occ_frame[cy - 34 : cy + 34, cx - 34 : cx + 34] = _marker_bgr(mid, 68)

        obs_a, obs_f = {}, {}
        for frame_num in range(1, 5):
            d_res = det.detect_detailed(occ_frame)
            m_res = motion.analyze(occ_frame, d_res.detections)
            obs_a = occ_aruco.analyze_frame(occ_frame, d_res.detections, spatial_mapper=mapper, foreground_mask=m_res.foreground_mask)
            obs_f = occ_fg.analyze_frame(occ_frame, d_res.detections, spatial_mapper=mapper, foreground_mask=m_res.foreground_mask)
            if frame_num < 3:
                self.assertFalse(obs_a["P1"].confirmed)

        tp = tn = fp = fn = 0
        ftp = ftn = ffp = ffn = 0
        for r in rois:
            gt = r.slot_id in gt_occupied
            pa = obs_a[r.slot_id].status == "occupied"
            pf = obs_f[r.slot_id].status == "occupied"
            tp += int(gt and pa)
            tn += int((not gt) and (not pa))
            fp += int((not gt) and pa)
            fn += int(gt and (not pa))
            ftp += int(gt and pf)
            ftn += int((not gt) and (not pf))
            ffp += int((not gt) and pf)
            ffn += int(gt and (not pf))

        self.assertEqual((tp, tn, fp, fn), (5, 7, 0, 0))
        self.assertGreaterEqual(ftp, 4)
        self.assertEqual(ffp, 0)

        # Out-of-view ROI must classify cleanly as 'unknown' rather than false 'available'
        offscreen_occ = OccupancyDetector(
            slot_rois=[SlotROI("OFF1", (0, 0, 50, 50), camera_polygon=np.array([[1500, 100], [1600, 100], [1600, 200], [1500, 200]], dtype=np.float32))],
            confirm_frames=1,
        )
        off_obs = offscreen_occ.analyze_frame(occ_frame, [], spatial_mapper=mapper)
        self.assertEqual(off_obs["OFF1"].status, "unknown")

        # Sync confirmed CV observations into ParkingManager without corrupting empty reservation states
        pm = ParkingManager()
        pm.register_vehicle(7, source="CAM")
        pm.sync_cv_occupancy(obs_a)
        self.assertEqual(pm._slot_lookup["P1"].cv_status, "occupied")
        self.assertEqual(pm._slot_lookup["P2"].cv_status, "available")
        # P1 was not allocated to V7 (P7 was), so slot.status remains "available" while cv_status tracks physical state
        self.assertEqual(pm._slot_lookup["P1"].status, "available")

    def test_end_to_end_webcam_feed_integration(self) -> None:
        """
        Exercise full WebcamFeed thread -> MarkerDetector -> VehicleTracker -> OccupancyDetector
        -> ParkingSimulator -> ParkingManager lifecycle using an OpenCV frame stream:
          - Temporary occlusion recovery without duplicate vehicle
          - Duplicate confirmation resistance
          - Slot allocation, simulated navigation to parked state, exit & slot release
        """
        anchors = [(40, 80, 60), (41, 1080, 60), (42, 1080, 540), (43, 80, 540)]

        def make_frame(show_v5: bool, v5_x: int = 240, duplicate_v5: bool = False) -> np.ndarray:
            canvas = np.full((720, 1280, 3), 195, dtype=np.uint8)
            for mid, ax, ay in anchors:
                canvas[ay : ay + 90, ax : ax + 90] = _marker_bgr(mid, 90)
            if show_v5:
                canvas[280:400, v5_x : v5_x + 120] = _marker_bgr(5, 120)
                if duplicate_v5:
                    canvas[280:380, v5_x + 220 : v5_x + 320] = _marker_bgr(5, 100)
            return canvas

        frames = (
            [make_frame(True, 220, duplicate_v5=True) for _ in range(config.MARKER_CONFIRM_FRAMES + 3)]
            + [make_frame(False) for _ in range(4)]  # Temporary disappearance (4 frames < max_missing_frames=15)
            + [make_frame(True, 340) for _ in range(config.MARKER_CONFIRM_FRAMES + 3)]  # Reappearance
        )
        scripted_cap = _ScriptedCapture(frames)

        from src.simulator import WebcamFeed
        sim = ParkingSimulator(use_webcam=False, headless=True)
        feed = WebcamFeed(capture_factory=lambda: scripted_cap)
        sim.webcam = feed
        feed.start()

        try:
            seen_ids = set()
            recovered_or_seen_after_gap = False
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline and (
                sim.manager.registered_count == 0 or feed._latest.frame_seq < len(frames) - 1
            ):
                sim.step(0.03)
                snap = feed.get_latest_snapshot()
                if 5 in snap.tracks and snap.tracks[5].recovery_events >= 1:
                    recovered_or_seen_after_gap = True
                if snap.detected_ids:
                    seen_ids.update(snap.detected_ids)
                time.sleep(0.015)

            self.assertEqual(sim.manager.registered_count, 1)
            self.assertIn(5, sim.manager.vehicles)
            self.assertTrue(feed.get_latest_snapshot().has_homography)
            self.assertTrue(recovered_or_seen_after_gap)
        finally:
            feed.stop()

        # Advance simulator navigation until V05 reaches bay and parks, then exits & frees slot
        for _ in range(900):
            sim.step(0.025)
            if sim.manager.occupied_count == 1:
                break
        self.assertEqual(sim.manager.occupied_count, 1)

        ok_ex, _ = sim.manager.request_vehicle_exit(5)
        self.assertTrue(ok_ex)
        for _ in range(900):
            sim.step(0.025)
            if sim.manager.available_count == 12:
                break
        self.assertEqual(sim.manager.available_count, 12)
        self.assertEqual(sim.manager.metrics.total_vehicles_served, 1)


if __name__ == "__main__":
    unittest.main()
