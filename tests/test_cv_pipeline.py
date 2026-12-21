"""
Unit and Integration Test Suite for the Vision-Based Smart Parking & Traffic
Management System.

Covers all CV modules, parking/path-planning logic, and Pygame simulator
integration without requiring a physical webcam.
"""

import os
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame  # noqa: E402

import config
from src.camera_calibration import CameraCalibrator, load_calibration, save_calibration
from src.marker_detector import (
    PREPROCESS_MODES,
    PreprocessConfig,
    VehicleMarkerDetector,
    build_comparison_view,
)
from src.marker_generator import create_marker_image, generate_markers
from src.occupancy_detector import OccupancyDetector, default_slot_rois
from src.parking_manager import ParkingManager, SCENARIO_BLOCKAGE, SCENARIO_PEAK
from src.path_planner import PathPlanner
from src.pose_estimator import PoseEstimator
from src.simulator import CVFrameOutput, ParkingSimulator, build_cv_monitor_window
from src.spatial_mapper import FACILITY_CORNERS, SpatialMapper
from src.vehicle_tracker import VehicleTracker


def _marker_bgr(marker_id: int, size_px: int = 140) -> np.ndarray:
    aruco_dict = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICT_NAME)
    gray = create_marker_image(marker_id, aruco_dict)
    return cv2.resize(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), (size_px, size_px))


def _synthetic_chessboard() -> np.ndarray:
    cols, rows = config.CHESSBOARD_SIZE
    sq = 32
    board = np.full(((rows + 3) * sq, (cols + 3) * sq), 255, dtype=np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                board[(r + 1) * sq : (r + 2) * sq, (c + 1) * sq : (c + 2) * sq] = 0
    return cv2.cvtColor(board, cv2.COLOR_GRAY2BGR)


class TestCVPipeline(unittest.TestCase):
    def test_marker_generation_and_detection_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            paths = generate_markers([0, 3, 7], output_dir=out_dir)
            self.assertEqual(len(paths), 3)
            for p in paths:
                self.assertTrue(p.exists())

            with self.assertRaises(ValueError):
                generate_markers([55], output_dir=out_dir)

        # Multi-marker scene across all preprocessing modes
        scene = np.full((720, 1280, 3), 185, dtype=np.uint8)
        scene[120:260, 200:340] = _marker_bgr(1, 140)
        scene[120:260, 560:700] = _marker_bgr(4, 140)
        scene[360:500, 900:1040] = _marker_bgr(9, 140)

        for mode in PREPROCESS_MODES:
            det = VehicleMarkerDetector(preprocess_config=PreprocessConfig(mode=mode))
            res = det.detect_detailed(scene)
            self.assertEqual(res.detected_ids, [1, 4, 9], f"Failed in mode={mode}")
            self.assertEqual(len(res.detections), 3)
            for d in res.detections:
                self.assertEqual(d.corners.shape, (4, 2))
                self.assertAlmostEqual(d.stability, 1.0 / config.STABILITY_WINDOW_FRAMES, places=4)

            comp = build_comparison_view(scene, res.processed_gray, mode)
            self.assertEqual(comp.shape[1], scene.shape[1] * 2)

    def test_camera_calibration_and_pose_estimation(self) -> None:
        board = _synthetic_chessboard()
        bh, bw = board.shape[:2]
        src = np.float32([[0, 0], [bw, 0], [bw, bh], [0, bh]])
        tilts = [
            [(180, 110), (1040, 130), (1010, 610), (200, 600)],
            [(220, 90), (1060, 150), (990, 640), (160, 580)],
            [(150, 140), (980, 95), (1050, 590), (230, 635)],
            [(240, 130), (1010, 115), (960, 570), (260, 590)],
        ]
        views = [
            cv2.warpPerspective(
                board,
                cv2.getPerspectiveTransform(src, np.float32(dst)),
                (1280, 720),
                borderValue=(220, 220, 220),
            )
            for dst in tilts
        ]

        calibrator = CameraCalibrator()
        calib = calibrator.calibrate_from_images(views, min_views=4)
        self.assertLess(calib.reprojection_error, 2.0)

        with tempfile.TemporaryDirectory() as tmp:
            calib_path = Path(tmp) / "calib.json"
            save_calibration(calib, calib_path)
            loaded = load_calibration(calib_path)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertAlmostEqual(loaded.reprojection_error, calib.reprojection_error, places=4)

        # Uncalibrated PoseEstimator must NOT produce metric poses
        uncal_pose = PoseEstimator(calibration=None, auto_load=False)
        det = VehicleMarkerDetector()
        scene = np.full((720, 1280, 3), 190, dtype=np.uint8)
        scene[260:420, 560:720] = _marker_bgr(2, 160)
        d_res = det.detect_detailed(scene)
        self.assertEqual(uncal_pose.estimate_poses(d_res.detections), [])

        # Calibrated PoseEstimator produces valid rvec, tvec, distance, and XYZ axes
        cal_pose = PoseEstimator(calibration=calib, marker_size_m=0.05, auto_load=False)
        poses = cal_pose.estimate_poses(d_res.detections)
        self.assertEqual(len(poses), 1)
        self.assertGreater(poses[0].distance_m, 0.05)
        drawn = cal_pose.draw_poses(d_res.annotated_frame, poses, d_res.detections)
        self.assertEqual(drawn.shape, scene.shape)

    def test_spatial_mapper_and_reference_markers(self) -> None:
        mapper = SpatialMapper(auto_load=False)
        # Reject collinear points
        bad = mapper.estimate_from_points([(0, 0), (100, 0), (200, 0), (300, 0)])
        self.assertFalse(bad.is_valid)
        self.assertIsNone(mapper.camera_to_facility((100, 100)))

        # Auto-estimate from 4 reference anchor markers 40..43
        scene = np.full((720, 1280, 3), 190, dtype=np.uint8)
        anchors = [(40, 80, 60), (41, 1080, 60), (42, 1080, 540), (43, 80, 540)]
        for mid, x, y in anchors:
            scene[y : y + 100, x : x + 100] = _marker_bgr(mid, 100)

        det = VehicleMarkerDetector()
        d_res = det.detect_detailed(scene)
        val = mapper.estimate_from_reference_markers(d_res.detections)
        self.assertIsNotNone(val)
        assert val is not None and val.is_valid

        mapped = mapper.camera_to_facility((630.0, 350.0), require_inside=True)
        self.assertIsNotNone(mapped)

        bev, ok_bev = mapper.generate_birds_eye_view(scene)
        self.assertTrue(ok_bev)
        self.assertEqual(bev.shape[:2], (320, 440))

    def test_vehicle_tracker_recovery_and_stale_removal(self) -> None:
        mapper = SpatialMapper(auto_load=False)
        mapper.estimate_from_points([(80, 60), (1200, 60), (1200, 660), (80, 660)], FACILITY_CORNERS)
        tracker = VehicleTracker(max_missing_frames=5)
        det = VehicleMarkerDetector()

        for step_idx in range(14):
            scene = np.full((720, 1280, 3), 190, dtype=np.uint8)
            if not (4 <= step_idx <= 6):  # Temporarily disappear for 3 frames
                cx = 300 + step_idx * 20
                scene[300:420, cx : cx + 120] = _marker_bgr(5, 120)
            res = det.detect_detailed(scene)
            tracks = tracker.update(res.detections, dt=1.0 / 30.0, spatial_mapper=mapper)
            if step_idx == 5:
                self.assertEqual(tracks[5].status, "LOST_TEMP")
            if step_idx == 7:
                self.assertEqual(tracks[5].status, "RECOVERED")

        self.assertEqual(tracker.total_recovery_events, 1)
        self.assertEqual(tracker.total_lost_events, 1)

        # Disappear beyond max_missing_frames -> stale track removed
        empty = np.full((720, 1280, 3), 190, dtype=np.uint8)
        for _ in range(7):
            tracker.update([], dt=1.0 / 30.0, spatial_mapper=mapper)
        self.assertNotIn(5, tracker.tracks)
        self.assertEqual(tracker.total_stale_removed, 1)

    def test_occupancy_detector_temporal_validation(self) -> None:
        mapper = SpatialMapper(auto_load=False)
        mapper.estimate_from_points([(80, 60), (1200, 60), (1200, 660), (80, 660)], FACILITY_CORNERS)
        rois = default_slot_rois()
        occ = OccupancyDetector(slot_rois=rois, confirm_frames=3)
        det = VehicleMarkerDetector()

        # Without homography, observations must stay "unknown"
        blank = np.full((720, 1280, 3), 200, dtype=np.uint8)
        unk = occ.analyze_frame(blank, [], spatial_mapper=None)
        self.assertEqual(unk["P1"].status, "unknown")

        # Place marker 0 inside P1's projected location
        scene = np.full((720, 1280, 3), 205, dtype=np.uint8)
        p1_x, p1_y, p1_w, p1_h = rois[0].facility_rect
        cam_p1 = mapper.facility_to_camera([(p1_x + p1_w / 2, p1_y + p1_h / 2)])[0]
        cx, cy = int(cam_p1[0]), int(cam_p1[1])
        scene[cy - 38 : cy + 38, cx - 38 : cx + 38] = _marker_bgr(0, 76)

        d_res = det.detect_detailed(scene)
        # First 2 frames should not yet confirm
        obs1 = occ.analyze_frame(scene, d_res.detections, spatial_mapper=mapper)
        self.assertFalse(obs1["P1"].confirmed)
        occ.analyze_frame(scene, d_res.detections, spatial_mapper=mapper)
        obs3 = occ.analyze_frame(scene, d_res.detections, spatial_mapper=mapper)
        self.assertTrue(obs3["P1"].confirmed)
        self.assertEqual(obs3["P1"].status, "occupied")
        self.assertEqual(obs3["P1"].marker_id, 0)
        self.assertEqual(obs3["P2"].status, "available")

    def test_parking_manager_path_planner_and_simulator(self) -> None:
        planner = PathPlanner()
        best, _ = planner.select_best_slot(["P1", "P7", "P12"])
        self.assertEqual(best, "P7")

        pm = ParkingManager()
        self.assertEqual(pm.available_count, 12)
        ok, _ = pm.register_vehicle(2)
        self.assertTrue(ok)
        ok_dup, _ = pm.register_vehicle(2)
        self.assertFalse(ok_dup)

        # Scenario: Road Blockage reroutes active vehicle
        pm.set_scenario(SCENARIO_BLOCKAGE)
        self.assertTrue(pm.planner.is_segment_blocked("West-Lower"))
        pm.set_scenario(SCENARIO_PEAK)
        self.assertFalse(pm.planner.is_segment_blocked("West-Lower"))

        for _ in range(420):
            pm.update_vehicles(0.05)
        self.assertEqual(pm.occupied_count, 1)

        ok_ex, _ = pm.request_vehicle_exit(2)
        self.assertTrue(ok_ex)
        for _ in range(420):
            pm.update_vehicles(0.05)
        self.assertEqual(pm.available_count, 12)

        # Simulator startup & headless rendering + CV Monitor composite
        sim = ParkingSimulator(use_webcam=False, headless=False)
        self.assertEqual(sim.manager.available_count, 12)
        sim.process_detected_markers([17])
        sim.process_detected_markers([])
        self.assertEqual(sim.manager.registered_count, 0)

        for _ in range(config.MARKER_CONFIRM_FRAMES):
            sim.process_detected_markers([4])
        self.assertEqual(sim.manager.registered_count, 1)
        sim.step(0.05)
        sim.render()

        snap = CVFrameOutput(
            original_frame=np.zeros((480, 640, 3), dtype=np.uint8),
            processed_gray=np.zeros((480, 640), dtype=np.uint8),
            cv_composite_frame=np.zeros((480, 640, 3), dtype=np.uint8),
            bev_frame=np.zeros((320, 440, 3), dtype=np.uint8),
            bev_valid=False,
        )
        monitor = build_cv_monitor_window(snap)
        self.assertIsNotNone(monitor)
        assert monitor is not None
        self.assertEqual(monitor.shape, (500, 1200, 3))
        pygame.quit()


if __name__ == "__main__":
    unittest.main()
