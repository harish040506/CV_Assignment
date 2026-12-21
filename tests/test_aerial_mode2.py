"""
Comprehensive Automated Integration & Validation Suite for MODE 2:
Aerial-Image-Based Intelligent Parking Digital Twin.

Validates:
  - Aerial photo preservation & missing/present 4-ArUco AOI extraction (ortho + warp)
  - Strict separation of Facility Reference IDs (40-43) vs Vehicle IDs (0-39)
  - CV stall & road detection Precision/Recall/F1/IoU vs independent manual GT
  - Static aerial photo occupancy (A14 occupied sedan vs empty shadowed stalls)
  - FacilityAnnotator polygon edits & NetworkX JSON reconstruction
  - Full 12-step AerialDigitalTwin lifecycle (webcam frame stream -> tracking ->
    allocation -> traffic signals -> OBB collision checks -> mid-trip rerouting -> exit)
  - All 6 tabs of CV Monitoring Interface + Aerial benchmark & CSV/JSON/chart exports
"""

import json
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
from src.aerial_image_manager import get_aerial_image_info
from src.aoi_detector import detect_and_extract_aoi, embed_aoi_reference_markers
from src.collision_manager import vehicles_overlap_obb
from src.cv_evaluation import evaluate_aerial_infrastructure
from src.cv_monitor import build_aerial_infrastructure_stages, render_cv_monitor_tab
from src.evaluation import run_aerial_benchmark_suite
from src.facility_annotator import FacilityAnnotator
from src.marker_generator import create_marker_image
from src.parking_space_detector import detect_parking_infrastructure
from src.simulator import WebcamFeed
from src.vehicle_marker_manager import (
    generate_facility_reference_markers,
    generate_vehicle_markers,
    validate_marker_roles,
)


def _marker_bgr(marker_id: int, size_px: int = 120) -> np.ndarray:
    aruco_dict = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICT_NAME)
    gray = create_marker_image(marker_id, aruco_dict)
    return cv2.resize(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), (size_px, size_px))


class _FrameStreamCapture:
    def __init__(self, frames: list) -> None:
        self._frames = list(frames)
        self._idx = 0
        self._opened = True

    def isOpened(self) -> bool:
        return self._opened

    def read(self):
        if not self._opened or not self._frames:
            return False, None
        frame = self._frames[min(self._idx, len(self._frames) - 1)].copy()
        self._idx += 1
        return True, frame

    def release(self) -> None:
        self._opened = False


class TestAerialDigitalTwinMode2(unittest.TestCase):
    def test_aerial_photo_preservation_and_aoi_marker_extraction(self) -> None:
        info = get_aerial_image_info()
        self.assertTrue(info.is_valid, f"Aerial original missing/invalid: {info.message}")
        self.assertGreaterEqual(info.width, 640)

        orig = cv2.imread(str(config.AERIAL_ORIGINAL_FILE))
        assert orig is not None

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            aruco_img, placements = embed_aoi_reference_markers(orig, out_aruco_path=tmp_dir / "aruco.jpg")

            # Removing marker 42 must trigger explicit failure/warning (not silent wrong AOI)
            broken = aruco_img.copy()
            bx0, by0 = placements[42]
            broken[by0 : by0 + 70, bx0 : bx0 + 70] = 80
            fail_res = detect_and_extract_aoi(
                aruco_image=broken,
                out_aoi_path=tmp_dir / "fail_aoi.jpg",
                out_config_path=tmp_dir / "fail_cfg.json",
            )
            self.assertFalse(fail_res.success)
            self.assertIn(42, fail_res.missing_marker_ids)
            self.assertFalse((tmp_dir / "fail_aoi.jpg").exists())

            # Full 4 markers extract cleanly via orthographic mode
            ok_res = detect_and_extract_aoi(
                aruco_image=aruco_img,
                out_aoi_path=tmp_dir / "ok_aoi.jpg",
                out_config_path=tmp_dir / "ok_cfg.json",
            )
            self.assertTrue(ok_res.success)
            self.assertEqual(ok_res.detected_marker_ids, [40, 41, 42, 43])
            self.assertEqual(ok_res.extraction_mode, "orthographic_crop")
            self.assertTrue((tmp_dir / "ok_aoi.jpg").exists())

            # Oblique perspective quad triggers perspective_warp explicitly
            warp_res = detect_and_extract_aoi(
                aruco_image=aruco_img,
                out_aoi_path=tmp_dir / "warp_aoi.jpg",
                out_config_path=tmp_dir / "warp_cfg.json",
                force_perspective_warp=True,
            )
            self.assertTrue(warp_res.success)
            self.assertEqual(warp_res.extraction_mode, "perspective_warp")

    def test_marker_role_separation_and_collision_validation(self) -> None:
        ok, _ = validate_marker_roles((40, 41, 42, 43), [0, 1, 5, 11])
        self.assertTrue(ok)
        bad_overlap, _ = validate_marker_roles((40, 41, 42, 43), [5, 41])
        self.assertFalse(bad_overlap)
        bad_dup, _ = validate_marker_roles((40, 40, 42, 43), [0])
        self.assertFalse(bad_dup)

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            fac = generate_facility_reference_markers(output_dir=td / "fac")
            veh = generate_vehicle_markers([0, 1, 15], vehicles_dir=td / "veh", legacy_dir=None)
            self.assertEqual(len(fac), 4)
            self.assertEqual(len(veh), 3)
            with self.assertRaises(ValueError):
                generate_vehicle_markers([40], vehicles_dir=td / "veh", legacy_dir=None)

    def test_cv_infrastructure_metrics_and_annotator(self) -> None:
        ae = evaluate_aerial_infrastructure()
        self.assertTrue(ae.get("available"))
        self.assertGreaterEqual(ae["aoi_marker_detection_rate"], 0.90)

        spd = ae["parking_space_detection"]
        self.assertTrue(spd["gt_available"])
        self.assertGreaterEqual(spd["precision"], 0.90)
        self.assertGreaterEqual(spd["recall"], 0.90)
        self.assertGreaterEqual(spd["f1_score"], 0.90)
        self.assertGreaterEqual(spd["mean_polygon_iou"], 0.75)

        soc = ae["static_occupancy_classification"]
        self.assertGreaterEqual(soc["accuracy"], 0.95)
        self.assertGreaterEqual(soc["f1_score"], 0.90)

        # Annotator add/delete without corrupting live workspace JSONs
        aoi = cv2.imread(str(config.AERIAL_AOI_FILE))
        assert aoi is not None
        ann = FacilityAnnotator(aoi)
        init_n = len(ann.spaces)
        added = ann.add_space_from_rect((100, 100), (170, 220))
        self.assertEqual(len(ann.spaces), init_n + 1)
        removed = ann.delete_space(len(ann.spaces) - 1)
        self.assertEqual(removed.space_id, added.space_id)
        self.assertEqual(len(ann.spaces), init_n)

    def test_aerial_digital_twin_e2e_lifecycle_reroute_and_render(self) -> None:
        sim = AerialParkingSimulator(use_webcam=False, headless=False)
        self.assertGreaterEqual(sim.manager.total_slots, 12)
        # Static occupied bays from the photo must start occupied & never be assigned to arrivals
        static_occ = [s for s in sim.manager.slots if s.status == "occupied" and s.occupancy_source == "static_photo"]
        self.assertGreaterEqual(len(static_occ), 1)
        occ_ids = {s.slot_id for s in static_occ}
        init_avail = sim.manager.available_count

        # Feed real OpenCV stream with Facility Ref 40 (must be ignored!) + Vehicle 02 & 05
        def mk_cam(show_v2: bool, show_v5: bool) -> np.ndarray:
            frame = np.full((720, 1280, 3), 195, dtype=np.uint8)
            frame[50:150, 50:150] = _marker_bgr(40, 100)  # Reference marker MUST NEVER register
            if show_v2:
                frame[280:400, 250:370] = _marker_bgr(2, 120)
            if show_v5:
                frame[280:400, 720:840] = _marker_bgr(5, 120)
            return frame

        frames = (
            [mk_cam(True, False) for _ in range(config.MARKER_CONFIRM_FRAMES + 2)]
            + [mk_cam(False, False) for _ in range(3)]  # Temp occlusion of V02
            + [mk_cam(True, True) for _ in range(config.MARKER_CONFIRM_FRAMES + 2)]
        )
        feed = WebcamFeed(capture_factory=lambda: _FrameStreamCapture(frames))
        sim.webcam = feed
        feed.start()
        try:
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline and (len(sim.manager.vehicles) < 2):
                sim.step(0.03)
                time.sleep(0.015)

            self.assertNotIn(40, sim.manager.vehicles)
            self.assertIn(2, sim.manager.vehicles)
            self.assertIn(5, sim.manager.vehicles)
            for v in sim.manager.vehicles.values():
                self.assertNotIn(v.assigned_slot_id, occ_ids)
        finally:
            feed.stop()

        # Advance until moving on road network, render Pygame aerial canvas, trigger blockage detour
        sim.render()
        sim.manager.spawn_synthetic_vehicle()
        rerouted_triggered = False
        for tick in range(900):
            sim.step(0.025)
            active = [v for v in sim.manager.vehicles.values() if v.state != "parked"]
            if tick == 45 and active:
                cand_segs = [s for s in active[0].segment_ids if s in ("West-Link", "East-Link")]
                seg = cand_segs[0] if cand_segs else ("West-Link" if "West-Link" in sim.manager.planner.segment_geometries else None)
                if seg:
                    sim.manager.toggle_road_blockage(seg)
                    rerouted_triggered = True

            for i in range(len(active)):
                for j in range(i + 1, len(active)):
                    self.assertFalse(
                        vehicles_overlap_obb(
                            active[i].render_x,
                            active[i].render_y,
                            active[i].display_angle_deg,
                            active[j].render_x,
                            active[j].render_y,
                            active[j].display_angle_deg,
                            vehicle_length_px=sim.manager.collision_manager.vehicle_length_px,
                            vehicle_width_px=sim.manager.collision_manager.vehicle_width_px,
                        ),
                        f"Aerial OBB overlap at tick={tick}",
                    )
            if sim.manager.parked_count == 3 and tick > 60:
                break

        self.assertTrue(rerouted_triggered or sim.manager.parked_count >= 1)
        self.assertEqual(sim.manager.parked_count, 3)

        # Exit all 3 registered vehicles and confirm slots return cleanly while A14 remains static_photo occupied
        for vid in [2, 5, 101]:
            ok_ex, _ = sim.manager.request_vehicle_exit(vid)
            self.assertTrue(ok_ex)

        for _ in range(900):
            sim.step(0.025)
            if sim.manager.available_count == init_avail and sim.manager.registered_count == 0:
                break

        self.assertEqual(sim.manager.available_count, init_avail)
        for oid in occ_ids:
            self.assertEqual(sim.manager._slot_lookup[oid].status, "occupied")
        self.assertEqual(sim.manager.metrics.total_vehicles_served, 3)
        pygame.quit()

    def test_multi_vehicle_static_car_avoidance_and_unique_slots(self) -> None:
        from src.collision_manager import _rect_obb_overlap

        sim = AerialParkingSimulator(use_webcam=False, headless=True)
        cm = sim.manager.collision_manager
        self.assertGreaterEqual(len(cm.static_obstacles), 1)

        for vid in [6, 8, 10, 2, 5]:
            ok, _ = sim.manager.register_vehicle(vid, source="CAM")
            self.assertTrue(ok)

        for tick in range(950):
            sim.step(0.025)
            assigned = [v.assigned_slot_id for v in sim.manager.vehicles.values()]
            self.assertEqual(len(assigned), len(set(assigned)), f"Duplicate slot assignment at tick={tick}")

            all_v = list(sim.manager.vehicles.values())
            for i in range(len(all_v)):
                for j in range(i + 1, len(all_v)):
                    self.assertFalse(
                        vehicles_overlap_obb(
                            all_v[i].render_x,
                            all_v[i].render_y,
                            all_v[i].display_angle_deg,
                            all_v[j].render_x,
                            all_v[j].render_y,
                            all_v[j].display_angle_deg,
                            vehicle_length_px=cm.vehicle_length_px,
                            vehicle_width_px=cm.vehicle_width_px,
                        ),
                        f"OBB overlap at tick={tick}",
                    )
            for v in all_v:
                for obs_id, ox, oy, o_ang, o_len, o_wid in cm.static_obstacles:
                    self.assertFalse(
                        _rect_obb_overlap(
                            v.render_x,
                            v.render_y,
                            v.display_angle_deg,
                            cm.vehicle_length_px,
                            cm.vehicle_width_px,
                            ox,
                            oy,
                            o_ang,
                            o_len,
                            o_wid,
                        ),
                        f"Vehicle V{v.vehicle_id} collided with static CAR bay {obs_id} at tick={tick}",
                    )
            if sim.manager.parked_count == 5:
                break

        self.assertEqual(sim.manager.parked_count, 5)

    def test_cv_monitor_tabs_and_aerial_benchmark_exports(self) -> None:
        stages = build_aerial_infrastructure_stages()
        for tab_idx in range(6):
            vis = render_cv_monitor_tab(tab_idx, stages)
            self.assertEqual(vis.shape, (660, 1260, 3))

        with tempfile.TemporaryDirectory() as tmp:
            odir = Path(tmp) / "eval"
            cdir = odir / "charts"
            rep = run_aerial_benchmark_suite(output_dir=odir, charts_dir=cdir, n_trials=1)
            self.assertIn("scenarios", rep)
            self.assertTrue((odir / "aerial_benchmark_comparison.json").exists())
            self.assertTrue((odir / "aerial_benchmark_comparison.csv").exists())
            self.assertTrue((cdir / "aerial_waiting_time_comparison.png").exists())
            self.assertTrue((cdir / "aerial_congestion_comparison.png").exists())


if __name__ == "__main__":
    unittest.main()
