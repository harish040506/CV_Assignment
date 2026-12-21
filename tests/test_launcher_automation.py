"""
Automated Verification Suite for the 5-Option Launcher & Automatic Aerial Pipeline.

Validates:
  - Main menu exposes strictly 5 user-facing options (1..5)
  - Full automated pipeline [1/8]..[8/8] runs end-to-end from the raw aerial image
  - Caching reuses saved facility configuration when source image hash is unchanged
  - Missing intermediate files regenerate cleanly while preserving validated_by_user edits
  - Changing the source aerial image triggers automatic reprocessing & backs up manual edits
  - Invalid/corrupt source images fail explicitly rather than saving broken layouts
  - Low detection confidence triggers warning + interactive FacilityAnnotator path cleanly
  - Webcam unavailability falls back cleanly to Offline Simulation Mode; --video validated
  - Evaluation & Performance Reports submenu + Classic/Aerial/Monitor menu routing work
"""

import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import config
import main
from src import aerial_pipeline
from src.aoi_detector import (
    detect_reference_markers,
    extract_aoi_workflow_a,
    map_aoi_to_original_point,
    map_original_to_aoi_point,
)
from src.facility_data_manager import (
    ParkingSpaceRecord,
    RoadNodeRecord,
    RoadSegmentRecord,
    load_facility_metadata,
    load_parking_layout,
    save_facility_metadata,
    save_parking_layout,
    save_road_network,
)
from src.parking_space_detector import InfrastructureDetectionResult


def _make_temp_paths(tmp_root: Path) -> dict:
    aerial_dir = tmp_root / "aerial"
    data_dir = tmp_root / "facility_data"
    fac_markers = tmp_root / "markers" / "facility"
    veh_markers = tmp_root / "markers" / "vehicles"
    leg_markers = tmp_root / "markers"
    aerial_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    fac_markers.mkdir(parents=True, exist_ok=True)
    veh_markers.mkdir(parents=True, exist_ok=True)
    return {
        "original_file": aerial_dir / "parking_facility_original.jpg",
        "aruco_file": aerial_dir / "parking_facility_aruco.jpg",
        "aoi_file": aerial_dir / "parking_facility_aoi.jpg",
        "aoi_config_file": data_dir / "aoi_config.json",
        "layout_file": data_dir / "parking_layout.json",
        "road_file": data_dir / "road_network.json",
        "meta_file": data_dir / "facility_metadata.json",
        "facility_markers_dir": fac_markers,
        "vehicle_markers_dir": veh_markers,
        "legacy_markers_dir": leg_markers,
    }


class LauncherAutomationTests(unittest.TestCase):
    def test_five_option_menu_structure(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main.print_menu()
        text = buf.getvalue()
        self.assertIn("1. Classic Smart Parking Simulator", text)
        self.assertIn("2. Aerial Digital Twin — Automatic Mode", text)
        self.assertIn("3. Computer Vision Monitoring", text)
        self.assertIn("4. Evaluation & Performance Reports", text)
        self.assertIn("5. Exit", text)
        self.assertNotIn("6.", text)
        self.assertNotIn("18.", text)

    def test_automatic_pipeline_cold_run_and_cache_reuse(self) -> None:
        self.assertTrue(config.AERIAL_ORIGINAL_FILE.exists(), "Configured original aerial image must exist")
        with tempfile.TemporaryDirectory() as tmp:
            paths = _make_temp_paths(Path(tmp))
            shutil.copy2(config.AERIAL_ORIGINAL_FILE, paths["original_file"])

            buf1 = io.StringIO()
            with contextlib.redirect_stdout(buf1):
                res1 = aerial_pipeline.prepare_aerial_facility(**paths, interactive_low_conf=False)
            out1 = buf1.getvalue()

            for step in ("[1/8]", "[2/8]", "[3/8]", "[4/8]", "[5/8]", "[6/8]"):
                self.assertIn(step, out1)
            self.assertFalse(res1.reused_cache)
            self.assertFalse(res1.source_changed)
            self.assertGreaterEqual(res1.space_count, 20)
            self.assertGreaterEqual(res1.road_segment_count, 4)
            self.assertTrue(paths["aoi_file"].exists())
            self.assertTrue(paths["layout_file"].exists())
            self.assertTrue(paths["road_file"].exists())
            meta1 = load_facility_metadata(paths["meta_file"])
            self.assertIsNotNone(meta1)
            self.assertEqual(meta1["source_image_sha256"], res1.source_sha256)

            # Second run with identical image and intact files must reuse cache cleanly
            res2 = aerial_pipeline.prepare_aerial_facility(**paths, interactive_low_conf=False)
            self.assertTrue(res2.reused_cache)
            self.assertEqual(res2.regenerated_stages, [])
            self.assertEqual(res2.space_count, res1.space_count)
            self.assertEqual(res2.source_sha256, res1.source_sha256)

    def test_preserves_manual_annotations_when_intermediate_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = _make_temp_paths(Path(tmp))
            shutil.copy2(config.AERIAL_ORIGINAL_FILE, paths["original_file"])

            res1 = aerial_pipeline.prepare_aerial_facility(**paths, interactive_low_conf=False)
            spaces = load_parking_layout(paths["layout_file"])
            nodes, segments, en, ex, ctrl = aerial_pipeline.load_road_network(paths["road_file"])

            # Simulate user annotation tweak & verified flag
            spaces[0].space_id = "MANUAL_A01"
            spaces[0].detection_source = "user_verified"
            save_parking_layout(spaces, path=paths["layout_file"])
            save_facility_metadata(
                res1.aoi_dimensions,
                spaces,
                segments,
                entry_node=en,
                exit_node=ex,
                controlled_nodes=ctrl,
                validated_by_user=True,
                path=paths["meta_file"],
                source_image_path=paths["original_file"],
                source_image_sha256=res1.source_sha256,
            )

            # Delete intermediate artifacts cleanly
            paths["aoi_file"].unlink()
            paths["aruco_file"].unlink()
            (paths["facility_markers_dir"] / "facility_ref_TL_40.png").unlink()

            res2 = aerial_pipeline.prepare_aerial_facility(**paths, interactive_low_conf=False)
            self.assertIn("facility_markers", res2.regenerated_stages)
            self.assertIn("aruco_embedded_image", res2.regenerated_stages)
            self.assertIn("aoi_extraction", res2.regenerated_stages)
            self.assertNotIn("infrastructure_detection", res2.regenerated_stages)
            self.assertTrue(res2.validated_by_user)

            reloaded = load_parking_layout(paths["layout_file"])
            self.assertEqual(reloaded[0].space_id, "MANUAL_A01")
            self.assertTrue(load_facility_metadata(paths["meta_file"])["validated_by_user"])

    def test_reprocesses_and_archives_manual_edits_when_source_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = _make_temp_paths(Path(tmp))
            shutil.copy2(config.AERIAL_ORIGINAL_FILE, paths["original_file"])

            res1 = aerial_pipeline.prepare_aerial_facility(**paths, interactive_low_conf=False)
            spaces = load_parking_layout(paths["layout_file"])
            _, segments, en, ex, ctrl = aerial_pipeline.load_road_network(paths["road_file"])
            spaces[0].space_id = "MANUAL_KEEP"
            save_parking_layout(spaces, path=paths["layout_file"])
            save_facility_metadata(
                res1.aoi_dimensions,
                spaces,
                segments,
                entry_node=en,
                exit_node=ex,
                controlled_nodes=ctrl,
                validated_by_user=True,
                path=paths["meta_file"],
                source_image_path=paths["original_file"],
                source_image_sha256=res1.source_sha256,
            )

            # Modify source aerial image subtly -> different SHA-256 while still valid
            img = cv2.imread(str(paths["original_file"]))
            assert img is not None
            modified = np.clip(img.astype(np.int16) + 2, 0, 255).astype(np.uint8)
            cv2.imwrite(str(paths["original_file"]), modified, [cv2.IMWRITE_JPEG_QUALITY, 95])

            res2 = aerial_pipeline.prepare_aerial_facility(**paths, interactive_low_conf=False)
            self.assertTrue(res2.source_changed)
            self.assertFalse(res2.reused_cache)
            self.assertNotEqual(res2.source_sha256, res1.source_sha256)
            self.assertIn("infrastructure_detection", res2.regenerated_stages)
            self.assertIsNotNone(res2.preserved_backup_dir)
            archived_layout = res2.preserved_backup_dir / "parking_layout.json"
            self.assertTrue(archived_layout.exists())
            archived_spaces = json.loads(archived_layout.read_text(encoding="utf-8"))["spaces"]
            self.assertEqual(archived_spaces[0]["space_id"], "MANUAL_KEEP")

    def test_invalid_image_rejected_explicitly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = _make_temp_paths(Path(tmp))
            blank = np.full((800, 1000, 3), 120, dtype=np.uint8)
            cv2.imwrite(str(paths["original_file"]), blank)

            with self.assertRaises(ValueError):
                aerial_pipeline.prepare_aerial_facility(**paths, interactive_low_conf=False)
            self.assertFalse(paths["layout_file"].exists())

    def test_low_confidence_warns_and_triggers_annotator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = _make_temp_paths(Path(tmp))
            shutil.copy2(config.AERIAL_ORIGINAL_FILE, paths["original_file"])

            valid_nodes = [
                RoadNodeRecord("ENTRANCE", (60.0, 200.0), "entry"),
                RoadNodeRecord("EXIT", (60.0, 400.0), "exit"),
                RoadNodeRecord("N_BAY", (300.0, 200.0), "slot_access"),
            ]
            valid_segs = [
                RoadSegmentRecord("S1", "ENTRANCE", "N_BAY", [[60.0, 200.0], [300.0, 200.0]], 240.0),
                RoadSegmentRecord("S2", "N_BAY", "EXIT", [[300.0, 200.0], [60.0, 400.0]], 312.0),
            ]
            tiny_space = ParkingSpaceRecord(
                "A01", 0, 0, [[280, 120], [320, 120], [320, 180], [280, 180]], (300.0, 150.0),
                90.0, 40.0, 60.0, "AVAILABLE", "N_BAY"
            )
            low_det = InfrastructureDetectionResult(
                aoi_dimensions=(1387, 1126),
                spaces=[tiny_space],
                nodes=valid_nodes,
                segments=valid_segs,
                entry_node="ENTRANCE",
                exit_node="EXIT",
                controlled_nodes=[],
                hough_line_count=2,
                stage_frames={},
            )

            class FakeAnnotator:
                called = False

                def __init__(self, _aoi_img) -> None:
                    self.spaces = [tiny_space]
                    self.nodes = valid_nodes
                    self.segments = valid_segs
                    self.entry_node = "ENTRANCE"
                    self.exit_node = "EXIT"
                    self.controlled_nodes = []

                def run_interactive(self) -> bool:
                    FakeAnnotator.called = True
                    corrected = [
                        ParkingSpaceRecord(
                            f"C{i+1:02d}", 0, i,
                            [[280, 120], [320, 120], [320, 180], [280, 180]],
                            (300.0, 150.0), 90.0, 40.0, 60.0, "AVAILABLE", "N_BAY"
                        )
                        for i in range(6)
                    ]
                    save_parking_layout(corrected, path=paths["layout_file"])
                    save_road_network(valid_nodes, valid_segs, "ENTRANCE", "EXIT", [], path=paths["road_file"])
                    return True

            buf = io.StringIO()
            with patch.object(aerial_pipeline, "detect_parking_infrastructure", return_value=low_det), \
                 patch.object(aerial_pipeline, "FacilityAnnotator", FakeAnnotator), \
                 contextlib.redirect_stdout(buf):
                res = aerial_pipeline.prepare_aerial_facility(**paths, interactive_low_conf=True)

            self.assertTrue(FakeAnnotator.called)
            self.assertIsNotNone(res.low_confidence_warning)
            self.assertIn("[WARN]", buf.getvalue())
            self.assertTrue(res.validated_by_user)
            self.assertEqual(res.space_count, 6)

    def test_webcam_unavailable_fallback_and_video_handling(self) -> None:
        # Interactive prompt accepts offline fallback
        res_prompt_y = aerial_pipeline.resolve_video_source(
            probe_fn=lambda _: (False, "Camera offline"),
            allow_prompt=True,
            input_fn=lambda _: "y",
        )
        self.assertTrue(res_prompt_y.proceed)
        self.assertFalse(res_prompt_y.use_webcam)

        # User declines fallback
        res_prompt_n = aerial_pipeline.resolve_video_source(
            probe_fn=lambda _: (False, "Camera offline"),
            allow_prompt=True,
            input_fn=lambda _: "n",
        )
        self.assertFalse(res_prompt_n.proceed)

        # Non-interactive fallback
        res_auto = aerial_pipeline.resolve_video_source(
            probe_fn=lambda _: (False, "Camera offline"),
            allow_prompt=False,
        )
        self.assertTrue(res_auto.proceed)
        self.assertFalse(res_auto.use_webcam)

        # Missing --video file raises explicitly
        with self.assertRaises(FileNotFoundError):
            aerial_pipeline.resolve_video_source(video_path=Path("non_existent_video_file.mp4"))

        # Valid --video stream resolves cleanly
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "test_stream.avi"
            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
            writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
            writer.release()

            res_vid = aerial_pipeline.resolve_video_source(video_path=vid_path)
            self.assertTrue(res_vid.proceed)
            self.assertTrue(res_vid.use_webcam)
            self.assertEqual(res_vid.video_path, vid_path)

    def test_launch_aerial_auto_steps_7_and_8_without_gui(self) -> None:
        buf = io.StringIO()
        with patch.object(aerial_pipeline, "probe_webcam", return_value=(False, "No hardware camera")), \
             contextlib.redirect_stdout(buf):
            pipe_res, vid_res = aerial_pipeline.launch_aerial_digital_twin_auto(
                allow_prompt=False,
                launch_simulator=False,
            )
        out = buf.getvalue()
        self.assertIn("[7/8] Initializing vehicle tracking...", out)
        self.assertIn("[8/8] Launching aerial digital twin...", out)
        self.assertFalse(vid_res.use_webcam)
        self.assertTrue(vid_res.proceed)
        self.assertGreaterEqual(pipe_res.space_count, 12)

    def test_menu_dispatch_and_eval_submenu(self) -> None:
        calls = []
        answers = iter(["1", "2", "3", "4", "1", "2", "3", "4", "99", "5"])

        with patch.object(main, "handle_classic_simulator", side_effect=lambda **kw: calls.append("classic")), \
             patch.object(main, "handle_aerial_automatic", side_effect=lambda **kw: calls.append("aerial")), \
             patch.object(main, "run_cv_monitor_demo", side_effect=lambda: calls.append("monitor")), \
             patch.object(main, "run_full_evaluation", side_effect=lambda: calls.append("cv_eval")), \
             patch.object(main, "run_benchmark_suite", side_effect=lambda: calls.append("bench_m1")), \
             patch.object(main, "run_aerial_benchmark_suite", side_effect=lambda: calls.append("bench_m2")), \
             patch.object(main, "export_all_reports_and_charts", side_effect=lambda: calls.append("export")), \
             patch("sys.argv", ["main.py"]):
            main.main(input_fn=lambda _p: next(answers))

        self.assertEqual(
            calls,
            ["classic", "aerial", "monitor", "cv_eval", "bench_m1", "bench_m2", "export"],
        )

    def test_cli_direct_run_commands(self) -> None:
        dispatched = []
        with patch.object(main, "handle_classic_simulator", side_effect=lambda **kw: dispatched.append(("classic", kw))), \
             patch.object(main, "handle_aerial_automatic", side_effect=lambda **kw: dispatched.append(("aerial", kw))), \
             patch.object(main, "run_cv_monitor_demo", side_effect=lambda: dispatched.append(("monitor", {}))), \
             patch.object(main, "export_all_reports_and_charts", side_effect=lambda: dispatched.append(("export", {}))):
            for argv in (
                ["main.py", "--run", "classic-sim", "--no-webcam"],
                ["main.py", "--run", "aerial-sim", "--video", "demo.mp4"],
                ["main.py", "--run", "cv-monitor"],
                ["main.py", "--run", "export-reports"],
            ):
                with patch("sys.argv", argv):
                    main.main()

        self.assertEqual(dispatched[0], ("classic", {"no_webcam": True, "allow_prompt": False}))
        self.assertEqual(
            dispatched[1],
            ("aerial", {"video_path": Path("demo.mp4"), "no_webcam": False, "allow_prompt": False, "interactive_workflow": False}),
        )
        self.assertEqual(dispatched[2][0], "monitor")
        self.assertEqual(dispatched[3][0], "export")

    @staticmethod
    def _build_synthetic_parking_photo(w: int = 1280, h: int = 860, embed_ids: list | None = None) -> np.ndarray:
        """Create a textured synthetic parking photo with bay stripes & optional physical ArUco refs."""
        img = np.full((h, w, 3), (68, 102, 58), dtype=np.uint8)  # surrounding grass
        # Asphalt sub-lot in center
        x0, y0, x1, y1 = 180, 120, w - 180, h - 120
        cv2.rectangle(img, (x0, y0), (x1, y1), (132, 134, 138), -1)
        # Draw crisp upper and lower rows of parking stall dividers + bright asphalt contrast
        stall_w = 68
        num_stalls = 11
        sx_start = x0 + 90
        for row_y0, row_y1 in ((y0 + 25, y0 + 165), (y0 + 260, y0 + 400), (y1 - 165, y1 - 25)):
            for i in range(num_stalls + 1):
                xx = sx_start + i * stall_w
                cv2.line(img, (xx, row_y0), (xx, row_y1), (242, 244, 245), 4)
            cv2.line(img, (sx_start, row_y0), (sx_start + num_stalls * stall_w, row_y0), (242, 244, 245), 4)

        if embed_ids:
            aruco_dict = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICT_NAME)
            patch_px = 52
            quiet = 6
            tot = patch_px + 2 * quiet
            placements = {
                40: (x0 - tot - 6, y0 - tot - 6),
                41: (x1 + 6, y0 - tot - 6),
                42: (x1 + 6, y1 + 6),
                43: (x0 - tot - 6, y1 + 6),
            }
            for rid in embed_ids:
                if rid in placements:
                    m = cv2.aruco.generateImageMarker(aruco_dict, int(rid), patch_px)
                    padded = cv2.copyMakeBorder(m, quiet, quiet, quiet, quiet, cv2.BORDER_CONSTANT, value=255)
                    bgr = cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)
                    px, py = placements[rid]
                    img[py : py + tot, px : px + tot] = bgr
        return img

    def test_photo_selection_existing_new_browse_and_no_stale_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = _make_temp_paths(root)
            source_meta = root / "aerial" / "source_metadata.json"
            archive_root = root / "facility_data" / "preserved_configurations"
            new_img_path = root / "incoming_lot.jpg"
            cv2.imwrite(str(new_img_path), self._build_synthetic_parking_photo(1280, 860))

            # Seed existing photo & stale old layout
            shutil.copy2(config.AERIAL_ORIGINAL_FILE, paths["original_file"])
            res_old = aerial_pipeline.prepare_aerial_facility(**paths, interactive_low_conf=False)
            old_spaces = load_parking_layout(paths["layout_file"])
            old_spaces[0].space_id = "STALE_OLD_SLOT"
            save_parking_layout(old_spaces, path=paths["layout_file"])

            common_kw = dict(
                preview_gui=False,
                original_file=paths["original_file"],
                source_meta_file=source_meta,
                aruco_file=paths["aruco_file"],
                aoi_file=paths["aoi_file"],
                aoi_config_file=paths["aoi_config_file"],
                layout_file=paths["layout_file"],
                road_file=paths["road_file"],
                facility_meta_file=paths["meta_file"],
                archive_root=archive_root,
            )

            # 1) Option 4 -> cancel
            act_cancel, _ = aerial_pipeline.select_aerial_image_interactive(
                input_fn=lambda _: "4", **common_kw
            )
            self.assertEqual(act_cancel, "cancel")

            # 2) Option 1 -> reuse previously loaded photo (cached vs reselect)
            inputs_reuse = iter(["1", ""])
            act_reuse, info_reuse = aerial_pipeline.select_aerial_image_interactive(
                input_fn=lambda _: next(inputs_reuse), **common_kw
            )
            self.assertEqual(act_reuse, "use_cached")
            self.assertIsNotNone(info_reuse)
            self.assertGreaterEqual(info_reuse.width, 640)

            inputs_reselect = iter(["1", "r"])
            act_resel, _ = aerial_pipeline.select_aerial_image_interactive(
                input_fn=lambda _: next(inputs_reselect), **common_kw
            )
            self.assertEqual(act_resel, "reselect_aoi")

            # 3) Option 3 (Browse) -> selects new image, archives old config, wipes stale JSONs
            act_new, info_new = aerial_pipeline.select_aerial_image_interactive(
                input_fn=lambda _: "3",
                browse_fn=lambda: new_img_path,
                **common_kw,
            )
            self.assertEqual(act_new, "new_image")
            self.assertIsNotNone(info_new)
            self.assertEqual((info_new.width, info_new.height), (1280, 860))
            self.assertFalse(paths["layout_file"].exists(), "Old parking_layout.json must be cleared for new image")
            self.assertFalse(paths["aoi_config_file"].exists(), "Old aoi_config.json must be cleared for new image")
            self.assertNotEqual(res_old.source_sha256, aerial_pipeline.compute_file_sha256(paths["original_file"]))

            # Previous configuration must be preserved cleanly in snapshot archive
            snaps = list(archive_root.glob("snapshot_*"))
            self.assertEqual(len(snaps), 1)
            archived_spaces = json.loads((snaps[0] / "parking_layout.json").read_text(encoding="utf-8"))["spaces"]
            self.assertEqual(archived_spaces[0]["space_id"], "STALE_OLD_SLOT")

    def test_workflow_a_physical_markers_in_original_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = _make_temp_paths(Path(tmp))
            phys_img = self._build_synthetic_parking_photo(1280, 860, embed_ids=[40, 41, 42, 43])
            cv2.imwrite(str(paths["original_file"]), phys_img, [cv2.IMWRITE_JPEG_QUALITY, 96])

            res = aerial_pipeline.prepare_aerial_facility(
                **paths, interactive_low_conf=False, is_new_image=True
            )
            self.assertFalse(res.markers_digitally_embedded)
            self.assertIn("Workflow A", res.workflow_used)
            self.assertEqual(res.detected_ref_count, 4)
            self.assertGreaterEqual(res.space_count, 10)
            aoi_cfg = json.loads(paths["aoi_config_file"].read_text(encoding="utf-8"))
            self.assertFalse(aoi_cfg["markers_digitally_embedded"])
            self.assertEqual(aoi_cfg["detected_marker_count"], 4)

    def test_incomplete_physical_markers_handled_explicitly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = _make_temp_paths(Path(tmp))
            partial_img = self._build_synthetic_parking_photo(1280, 860, embed_ids=[40, 41, 42])
            cv2.imwrite(str(paths["original_file"]), partial_img, [cv2.IMWRITE_JPEG_QUALITY, 96])

            _, det_ids, miss_ids, _ = detect_reference_markers(partial_img)
            self.assertEqual(det_ids, [40, 41, 42])
            self.assertEqual(miss_ids, [43])

            ext = extract_aoi_workflow_a(
                partial_img,
                aruco_image_path=paths["aruco_file"],
                out_aoi_path=paths["aoi_file"],
                out_config_path=paths["aoi_config_file"],
            )
            self.assertFalse(ext.success)
            self.assertEqual(ext.missing_marker_ids, [43])

            with self.assertRaises(RuntimeError) as ctx:
                aerial_pipeline.prepare_aerial_facility(
                    **paths, interactive_low_conf=False, interactive_workflow=False, is_new_image=True
                )
            self.assertIn("3/4", str(ctx.exception))
            self.assertIn("43", str(ctx.exception))

    def test_workflow_b_custom_quad_embedding_and_coordinate_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = _make_temp_paths(Path(tmp))
            shutil.copy2(config.AERIAL_ORIGINAL_FILE, paths["original_file"])
            orig_im = cv2.imread(str(paths["original_file"]))
            oh, ow = orig_im.shape[:2]
            custom_quad = [
                (round(0.14 * ow, 1), round(0.06 * oh, 1)),
                (round(0.86 * ow, 1), round(0.06 * oh, 1)),
                (round(0.86 * ow, 1), round(0.92 * oh, 1)),
                (round(0.14 * ow, 1), round(0.92 * oh, 1)),
            ]

            res = aerial_pipeline.prepare_aerial_facility(
                **paths,
                interactive_low_conf=False,
                is_new_image=True,
                aoi_corners=custom_quad,
            )
            self.assertTrue(res.markers_digitally_embedded)
            self.assertIn("Workflow B", res.workflow_used)
            self.assertEqual(res.detected_ref_count, 4)

            # Original photo must stay completely untouched (0 markers in original)
            orig_loaded = cv2.imread(str(paths["original_file"]))
            _, orig_ids, _, _ = detect_reference_markers(orig_loaded)
            self.assertEqual(orig_ids, [])

            # Processed copy must contain all 4 markers (40..43)
            aruco_loaded = cv2.imread(str(paths["aruco_file"]))
            _, proc_ids, _, _ = detect_reference_markers(aruco_loaded)
            self.assertEqual(proc_ids, [40, 41, 42, 43])

            # Coordinate mapping round-trip Original <-> AOI & bays strictly inside AOI
            aoi_cfg = json.loads(paths["aoi_config_file"].read_text(encoding="utf-8"))
            h_mat = aoi_cfg["transform_matrix"]
            tl_orig = tuple(aoi_cfg["aoi_corners_original"][0])
            tl_aoi = map_original_to_aoi_point(tl_orig, h_mat)
            tl_back = map_aoi_to_original_point(tl_aoi, h_mat)
            self.assertLess(abs(tl_aoi[0]), 2.0)
            self.assertLess(abs(tl_aoi[1]), 2.0)
            self.assertAlmostEqual(tl_back[0], tl_orig[0], places=3)
            self.assertAlmostEqual(tl_back[1], tl_orig[1], places=3)

            aw, ah = res.aoi_dimensions
            spaces = load_parking_layout(paths["layout_file"])
            for sp in spaces:
                self.assertGreaterEqual(sp.centroid[0], 0.0)
                self.assertLessEqual(sp.centroid[0], float(aw))
                self.assertGreaterEqual(sp.centroid[1], 0.0)
                self.assertLessEqual(sp.centroid[1], float(ah))


if __name__ == "__main__":
    unittest.main()
