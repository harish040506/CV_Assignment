"""
Traffic Simulation, Collision Avoidance, Signal Control, Multi-Factor Allocation,
Motion Analysis & Benchmarking Test Suite.
"""

import math
import os
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame  # noqa: E402

import config
from src.camera_calibration import CameraCalibrator, undistort_frame
from src.collision_manager import vehicles_overlap_obb
from src.evaluation import run_benchmark_suite
from src.marker_detector import VehicleMarkerDetector
from src.marker_generator import create_marker_image
from src.motion_analyzer import MotionAnalyzer
from src.parking_manager import (
    ALL_SCENARIOS,
    ParkingManager,
    SCENARIO_BLOCKAGE,
    SCENARIO_ENTRANCE_CONG,
    SCENARIO_EXIT_CONG,
    SCENARIO_NEARLY_FULL,
    SCENARIO_PEAK,
)
from src.path_planner import PathPlanner
from src.simulator import CVFrameOutput, ParkingSimulator, build_cv_monitor_window
from src.traffic_signal import SIGNAL_GREEN, SIGNAL_RED, SIGNAL_YELLOW, TrafficSignalManager


def _marker_bgr(marker_id: int, size_px: int = 120) -> np.ndarray:
    aruco_dict = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICT_NAME)
    gray = create_marker_image(marker_id, aruco_dict)
    return cv2.resize(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), (size_px, size_px))


class TestTrafficAndCVExtensions(unittest.TestCase):
    def test_undistortion_and_motion_analyzer(self) -> None:
        # Build synthetic chessboard calibration and verify undistort_frame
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
        undist = undistort_frame(views[0], calib)
        self.assertEqual(undist.shape, views[0].shape)

        # MotionAnalyzer: Lucas-Kanade optical flow + MOG2 foreground detection
        det = VehicleMarkerDetector()
        motion = MotionAnalyzer(min_contour_area=400)
        for step in range(6):
            frame = np.full((480, 640, 3), 185, dtype=np.uint8)
            cx = 160 + step * 18
            frame[180:300, cx - 60 : cx + 60] = _marker_bgr(3, 120)
            d_res = det.detect_detailed(frame)
            m_res = motion.analyze(frame, d_res.detections)

        self.assertGreater(m_res.num_flow_features, 5)
        self.assertGreater(m_res.mean_magnitude_px, 2.0)
        self.assertGreaterEqual(len(m_res.moving_regions), 1)
        self.assertIn(3, m_res.marker_flow_comparisons)

        # Global brightness jump must NOT create a full-frame false moving region
        bright_frame = np.full((480, 640, 3), 245, dtype=np.uint8)
        bright_res = motion.analyze(bright_frame, [])
        self.assertEqual(len(bright_res.moving_regions), 0)

    def test_traffic_signals_and_multifactor_allocation(self) -> None:
        sm = TrafficSignalManager(green_sec=2.0, yellow_sec=0.5, all_red_sec=0.5)
        sig_ws = sm.get_signal("W_S")
        assert sig_ws is not None
        self.assertEqual(sig_ws.ns_state, SIGNAL_GREEN)
        self.assertEqual(sig_ws.ew_state, SIGNAL_RED)
        sm.update(2.1)
        self.assertEqual(sig_ws.ns_state, SIGNAL_YELLOW)
        sm.update(0.5)
        self.assertEqual(sig_ws.ns_state, SIGNAL_RED)
        sm.update(0.5)
        self.assertEqual(sig_ws.ew_state, SIGNAL_GREEN)

        planner = PathPlanner()
        evals = planner.evaluate_slots_multifactor(["P1", "P7", "P12"])
        self.assertEqual(evals[0].slot_id, "P7")

        # When Middle-West is heavily congested, multi-factor allocator chooses North row P1
        planner.update_segment_loads({"Middle-West": 3.0})
        evals_cong = planner.evaluate_slots_multifactor(["P1", "P7"])
        self.assertEqual(evals_cong[0].slot_id, "P1")

    def test_collision_avoidance_signals_queues_and_rerouting(self) -> None:
        pm = ParkingManager(allocation_mode="intelligent")

        # Rapidly queue 5 vehicles at entrance + trigger signal & crossing interactions
        for vid in range(5):
            ok, _ = pm.register_vehicle(vid, source="CAM")
            self.assertTrue(ok)
        self.assertGreater(pm.entrance_queue_len, 0)

        min_sep = 999.0
        saw_signal_or_queue_wait = False
        rerouted_done = False

        for tick in range(650):
            pm.update_vehicles(0.05)

            # Mid-simulation blockage on West-Lower -> vehicles still en route must detour
            if tick == 45:
                pm.toggle_road_blockage("West-Lower")
                rerouted_done = True

            active = [v for v in pm.vehicles.values() if v.state != "parked"]
            for v in active:
                if v.is_waiting:
                    saw_signal_or_queue_wait = True
                # Verify no active vehicle advances on a blocked segment
                if v.segment_ids and v.segment_ids[0] is not None:
                    self.assertNotIn(v.segment_ids[0], pm.planner.blocked_segments)

            for i in range(len(active)):
                for j in range(i + 1, len(active)):
                    d = math.hypot(
                        active[i].render_x - active[j].render_x,
                        active[i].render_y - active[j].render_y,
                    )
                    min_sep = min(min_sep, d)
                    self.assertFalse(
                        vehicles_overlap_obb(
                            active[i].render_x,
                            active[i].render_y,
                            active[i].display_angle_deg,
                            active[j].render_x,
                            active[j].render_y,
                            active[j].display_angle_deg,
                        ),
                        f"OBB overlap at tick={tick} dist={d:.2f}",
                    )

        self.assertTrue(rerouted_done)
        self.assertTrue(saw_signal_or_queue_wait)
        self.assertGreaterEqual(min_sep, 27.5, f"Collision/overlap detected: min_sep={min_sep:.2f}px")
        self.assertEqual(pm.occupied_count, 5)
        self.assertEqual(pm.entrance_queue_len, 0)

        # Simultaneous exits
        for vid in range(5):
            ok_ex, _ = pm.request_vehicle_exit(vid)
            self.assertTrue(ok_ex)

        for _ in range(450):
            pm.update_vehicles(0.05)
        self.assertEqual(pm.available_count, 12)
        self.assertEqual(pm.metrics.total_vehicles_served, 5)

    def test_all_six_scenarios_and_simulator_controls(self) -> None:
        pm = ParkingManager()
        for sc in ALL_SCENARIOS:
            pm.reset()
            pm.set_scenario(sc)
            for _ in range(60):
                pm.update_vehicles(0.05)

        sim = ParkingSimulator(use_webcam=False, headless=False)
        sim.render()
        self.assertIsNotNone(sim._pause_btn_rect)
        self.assertIsNotNone(sim._speed_btn_rect)
        self.assertIsNotNone(sim._scenario_btn_rect)
        self.assertIsNotNone(sim._auto_btn_rect)
        self.assertIsNotNone(sim._cv_btn_rect)
        self.assertIsNotNone(sim._spawn_btn_rect)
        self.assertIsNotNone(sim._reset_btn_rect)

        # Toggle pause, speed, spawn SIM car, and verify 6-panel CV monitor window
        sim.handle_click(sim._spawn_btn_rect.center)
        self.assertEqual(sim.manager.registered_count, 1)
        sim.handle_click(sim._pause_btn_rect.center)
        self.assertTrue(sim.paused)
        sim.step(0.5)
        sim.handle_click(sim._pause_btn_rect.center)
        sim.handle_click(sim._speed_btn_rect.center)
        self.assertEqual(sim.sim_speed, 2.0)

        snap = CVFrameOutput(
            original_frame=np.zeros((480, 640, 3), dtype=np.uint8),
            processed_gray=np.zeros((480, 640), dtype=np.uint8),
            cv_composite_frame=np.zeros((480, 640, 3), dtype=np.uint8),
            flow_vis_frame=np.zeros((480, 640, 3), dtype=np.uint8),
            fg_mask_frame=np.zeros((480, 640), dtype=np.uint8),
            bev_frame=np.zeros((320, 440, 3), dtype=np.uint8),
        )
        mon = build_cv_monitor_window(snap)
        self.assertIsNotNone(mon)
        assert mon is not None
        self.assertEqual(mon.shape, (500, 1200, 3))
        pygame.quit()

    def test_benchmark_and_chart_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "eval"
            charts_dir = out_dir / "charts"
            rep = run_benchmark_suite(output_dir=out_dir, charts_dir=charts_dir, n_trials=2)
            self.assertIn("scenarios", rep)
            self.assertTrue((out_dir / "benchmark_comparison.json").exists())
            self.assertTrue((out_dir / "benchmark_comparison.csv").exists())
            self.assertTrue((out_dir / "scenario_timeseries.csv").exists())
            for cname in (
                "waiting_time_comparison.png",
                "travel_distance_comparison.png",
                "congestion_comparison.png",
                "peak_timeseries_density_occupancy.png",
                "cv_stage_latency.png",
            ):
                self.assertTrue((charts_dir / cname).exists(), f"Missing chart {cname}")


if __name__ == "__main__":
    unittest.main()
