"""
Comprehensive Evaluation & Multi-Condition Verification Suite for the
Upgraded Robust Aerial Parking-Space Detector & Review Annotator.

Validates:
  - Active aerial photograph (photo2.jpg) 20/20 bay detection & 7/7 occupancy vs independent GT
  - Preserved second real aerial photograph (Wikimedia 1387x1126) multi-row detection vs GT
  - Angled 45-deg parallelogram stalls under uneven shadow gradient illumination
  - Horizontal 0-deg stalls under muted dusk contrast
  - Geometrically inferred occluded divider recovery vs directly observed provenance
  - Separation of permanent bay geometry from static occupancy classification
  - Refusal to hallucinate bays on unmarked tarmac
  - FacilityAnnotator 7-layer review frames, split_space(), and merge_spaces()
"""

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

import config
from src.cv_evaluation import evaluate_aerial_infrastructure, evaluate_parking_spaces_against_gt
from src.facility_annotator import FacilityAnnotator
from src.parking_space_detector import detect_parking_infrastructure


class TestRobustAerialParkingDetector(unittest.TestCase):
    def test_active_aerial_photo_vs_independent_gt_and_per_row(self) -> None:
        p2_gt = config.FACILITY_DATA_DIR / "photo2_ground_truth.json"
        self.assertTrue(config.AERIAL_AOI_FILE.exists())
        self.assertTrue(p2_gt.exists())

        res = evaluate_aerial_infrastructure()
        self.assertTrue(res["available"])
        sp = res["parking_space_detection"]
        occ = res["static_occupancy_classification"]

        self.assertTrue(sp["gt_available"])
        self.assertEqual(sp["gt_count"], 20)
        self.assertEqual(sp["detected_count"], 20)
        self.assertGreaterEqual(sp["f1_score"], 0.95)
        self.assertGreaterEqual(sp["mean_polygon_iou"], 0.75)
        self.assertEqual(sp["direct_detected_count"], 20)
        self.assertEqual(sp["inferred_count"], 0)
        self.assertEqual(len(sp["per_row_metrics"]), 2)
        for row_m in sp["per_row_metrics"]:
            self.assertEqual(row_m["gt_count"], 10)
            self.assertGreaterEqual(row_m["recall"], 0.9)

        self.assertEqual(occ["accuracy"], 1.0)
        self.assertEqual(occ["f1_score"], 1.0)
        self.assertTrue((config.EVALUATION_DIR / "aerial_gt_vs_pred_comparison.png").exists())

    def test_preserved_wikimedia_real_photo_vs_manual_gt(self) -> None:
        snaps = sorted((config.FACILITY_DATA_DIR / "preserved_configurations").glob("snapshot_*/parking_facility_aoi.jpg"))
        if not snaps:
            self.skipTest("Preserved Wikimedia AOI snapshot not present.")
        img = cv2.imread(str(snaps[0]))
        self.assertIsNotNone(img)
        det = detect_parking_infrastructure(img, save_json=False)
        gt = json.loads(config.MANUAL_GROUND_TRUTH_FILE.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            sp, occ = evaluate_parking_spaces_against_gt(
                img, det, gt, save_comparison_path=Path(tmp) / "wiki_comp.png"
            )
            self.assertTrue((Path(tmp) / "wiki_comp.png").exists())
        self.assertGreaterEqual(sp["f1_score"], 0.85)
        self.assertGreaterEqual(sp["recall"], 0.90)
        self.assertGreaterEqual(sp["mean_polygon_iou"], 0.72)
        occ_spaces = [s for s in det.spaces if s.static_occupancy == "OCCUPIED"]
        self.assertEqual(len(occ_spaces), 1)
        self.assertEqual(occ_spaces[0].row, 0)

    def test_angled_45_echelon_under_illumination_gradient(self) -> None:
        base = np.full((700, 900, 3), (128, 130, 132), dtype=np.uint8)
        for row_y in (180, 440):
            for k in range(8):
                x0 = 140 + k * 75
                cv2.line(base, (x0, row_y), (x0 + 85, row_y + 85), (240, 242, 245), 4)
            cv2.line(base, (140, row_y), (140 + 7 * 75, row_y), (240, 242, 245), 3)
        grad = np.linspace(0.65, 1.15, 900, dtype=np.float32)[None, :, None]
        ang_img = np.clip(base.astype(np.float32) * grad, 0, 255).astype(np.uint8)

        det = detect_parking_infrastructure(ang_img, save_json=False)
        self.assertEqual(len(det.spaces), 14)
        self.assertLess(abs(det.dominant_orientation_deg - 45.0), 3.0)
        # Verify corners form genuine sheared 45-deg parallelogram (bottom shifted right vs top)
        p0, _, p2, p3 = det.spaces[0].polygon
        self.assertGreater(p3[0] - p0[0], 60.0)
        self.assertGreater(p2[0] - p0[0], 120.0)

    def test_horizontal_0_low_contrast_dusk_layout(self) -> None:
        h_img = np.full((800, 720, 3), (95, 98, 102), dtype=np.uint8)
        for col_x in (110, 420):
            for k in range(8):
                yy = 110 + k * 72
                cv2.line(h_img, (col_x, yy), (col_x + 150, yy), (185, 190, 192), 4)
            cv2.line(h_img, (col_x, 110), (col_x, 110 + 7 * 72), (185, 190, 192), 3)

        det = detect_parking_infrastructure(h_img, save_json=False)
        self.assertEqual(len(det.spaces), 14)
        ang_err = min(det.dominant_orientation_deg, abs(180.0 - det.dominant_orientation_deg))
        self.assertLess(ang_err, 3.0)

    def test_occluded_divider_recovery_and_geometry_vs_occupancy_separation(self) -> None:
        base_img = np.full((600, 900, 3), (125, 127, 130), dtype=np.uint8)
        for k in range(9):
            x = 120 + k * 76
            if k != 4:
                cv2.line(base_img, (x, 120), (x, 260), (240, 240, 240), 4)
                cv2.line(base_img, (x, 340), (x, 480), (240, 240, 240), 4)
        occ_img = base_img.copy()
        # Straddling vehicle hides middle divider while remaining clearly occupied
        cv2.rectangle(occ_img, (120 + 4 * 76 - 26, 135), (120 + 4 * 76 + 26, 250), (45, 55, 190), -1)
        # Centered parked cars inside clean bays 0 and 12
        cv2.rectangle(occ_img, (132, 135), (184, 245), (30, 30, 35), -1)

        det_occ = detect_parking_infrastructure(occ_img, save_json=False)
        self.assertEqual(len(det_occ.spaces), 16)
        self.assertEqual(det_occ.direct_count, 12)
        self.assertEqual(det_occ.inferred_count, 4)
        inferred = [s for s in det_occ.spaces if s.is_inferred]
        direct = [s for s in det_occ.spaces if not s.is_inferred]
        self.assertTrue(all(s.confidence <= 0.65 for s in inferred))
        self.assertTrue(all(s.confidence > 0.65 for s in direct))
        self.assertEqual(det_occ.spaces[0].static_occupancy, "OCCUPIED")

    def test_unmarked_lot_refusal(self) -> None:
        blank = np.full((600, 800, 3), (110, 112, 114), dtype=np.uint8)
        cv2.circle(blank, (400, 300), 65, (95, 98, 95), -1)
        det = detect_parking_infrastructure(blank, save_json=False)
        self.assertEqual(len(det.spaces), 0)
        self.assertIsNotNone(det.quality_warning)

    def test_annotator_seven_layers_and_split_merge(self) -> None:
        aoi = cv2.imread(str(config.AERIAL_AOI_FILE))
        det = detect_parking_infrastructure(aoi, save_json=False)
        ann = FacilityAnnotator(aoi, detection_result=det)
        stages = ann._ensure_det_stages()
        for key in ("preprocessed", "hough_lines", "candidate_polygons", "confidence_overlay", "inferred_vs_detected"):
            self.assertIn(key, stages)

        init_n = len(ann.spaces)
        split_res = ann.split_space(0)
        self.assertIsNotNone(split_res)
        self.assertEqual(len(ann.spaces), init_n + 1)
        self.assertEqual(split_res[0].detection_method, "manual_split")
        self.assertFalse(split_res[0].is_inferred)

        merged = ann.merge_spaces(0, 1)
        self.assertIsNotNone(merged)
        self.assertEqual(len(ann.spaces), init_n)
        self.assertEqual(merged.detection_method, "manual_merged")


if __name__ == "__main__":
    unittest.main()
