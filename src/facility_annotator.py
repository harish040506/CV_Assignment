"""
Semi-Automatic Interactive Aerial Facility Annotation Interface.

Allows users to visually verify CV-detected parking bays and road network over
parking_facility_aoi.jpg:
  - Inspect detected polygons, centroids, IDs, and static occupancy
  - Add a missing parking bay (click 2 corners or 4 corners)
  - Adjust polygon corners interactively (drag vertices)
  - Delete incorrect bay detections
  - Renumber IDs sequentially
  - Toggle / block / inspect road segments
  - Save confirmed parking_layout.json, road_network.json & facility_metadata.json
"""

import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.facility_data_manager import (
    ParkingSpaceRecord,
    RoadNodeRecord,
    RoadSegmentRecord,
    load_parking_layout,
    load_road_network,
    save_facility_metadata,
    save_parking_layout,
    save_road_network,
)
from src.parking_space_detector import InfrastructureDetectionResult, detect_parking_infrastructure


_REVIEW_LAYER_TITLES = {
    1: "1: Original Image",
    2: "2: Preprocessed (CLAHE+HSV)",
    3: "3: Detected Parking Lines",
    4: "4: Candidate Polygons",
    5: "5: Final Polygons & Roads",
    6: "6: Confidence Scores",
    7: "7: Detected vs Inferred",
}


class FacilityAnnotator:
    """Interactive OpenCV review & annotation editor for parking-space polygons and roads."""

    def __init__(
        self,
        aoi_image: np.ndarray,
        detection_result: Optional[InfrastructureDetectionResult] = None,
    ) -> None:
        self.aoi_image = aoi_image.copy()
        self.h, self.w = aoi_image.shape[:2]
        self._det_stages = dict(detection_result.stage_frames) if detection_result else {}

        if config.PARKING_LAYOUT_FILE.exists() and config.ROAD_NETWORK_FILE.exists():
            self.spaces: List[ParkingSpaceRecord] = load_parking_layout()
            (
                self.nodes,
                self.segments,
                self.entry_node,
                self.exit_node,
                self.controlled_nodes,
            ) = load_road_network()
        else:
            det = detection_result or detect_parking_infrastructure(self.aoi_image, save_json=False)
            self.spaces = det.spaces
            self.nodes = det.nodes
            self.segments = det.segments
            self.entry_node = det.entry_node
            self.exit_node = det.exit_node
            self.controlled_nodes = det.controlled_nodes
            self._det_stages = dict(det.stage_frames)

        self.mode: str = "select"  # "select", "add_box", "merge", "road_block"
        self.review_layer: int = 5
        self._pending_pt: Optional[Tuple[float, float]] = None
        self._merge_first_idx: Optional[int] = None
        self._selected_space_idx: Optional[int] = None
        self._drag_vertex_idx: Optional[int] = None
        self._status: str = "[1-7] View  [A]Add [D]Del [X]Split [M]Merge [S/ENTER]Accept"

    def _find_nearest_space(self, ax: float, ay: float, max_dist: float = 55.0) -> Optional[int]:
        if not self.spaces:
            return None
        dists = [math.hypot(ax - s.centroid[0], ay - s.centroid[1]) for s in self.spaces]
        idx = int(np.argmin(dists))
        return idx if dists[idx] <= max_dist else None

    def _find_nearest_access_node(self, ax: float, ay: float) -> str:
        acc = [n for n in self.nodes if n.node_type in ("slot_access", "intersection", "turn")]
        if not acc:
            return self.nodes[0].node_id
        best = min(acc, key=lambda n: math.hypot(ax - n.pos[0], ay - n.pos[1]))
        return best.node_id

    def _next_space_id(self) -> str:
        next_num = len(self.spaces) + 1
        existing_ids = {s.space_id for s in self.spaces}
        while f"A{next_num:02d}" in existing_ids:
            next_num += 1
        return f"A{next_num:02d}"

    def add_space_from_rect(self, p1: Tuple[float, float], p2: Tuple[float, float]) -> ParkingSpaceRecord:
        x0, x1 = sorted((float(p1[0]), float(p2[0])))
        y0, y1 = sorted((float(p1[1]), float(p2[1])))
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        poly = [[round(x0, 1), round(y0, 1)], [round(x1, 1), round(y0, 1)], [round(x1, 1), round(y1, 1)], [round(x0, 1), round(y1, 1)]]
        sid = self._next_space_id()
        rec = ParkingSpaceRecord(
            space_id=sid,
            row=0,
            col=len(self.spaces),
            polygon=poly,
            centroid=(round(cx, 1), round(cy, 1)),
            orientation_deg=90.0,
            width_px=round(max(10.0, x1 - x0), 1),
            height_px=round(max(10.0, y1 - y0), 1),
            static_occupancy="AVAILABLE",
            access_node_id=self._find_nearest_access_node(cx, cy),
            detection_source="manual_added",
            confidence=1.0,
            detection_method="manual_added",
            is_inferred=False,
        )
        self.spaces.append(rec)
        return rec

    def split_space(self, idx: int) -> Optional[Tuple[ParkingSpaceRecord, ParkingSpaceRecord]]:
        """Split an incorrectly merged parking polygon into two adjacent half-bays."""
        if not (0 <= idx < len(self.spaces)):
            return None
        orig = self.spaces[idx]
        pts = np.asarray(orig.polygon, dtype=np.float64)
        if pts.shape != (4, 2):
            return None
        e01 = math.hypot(pts[1, 0] - pts[0, 0], pts[1, 1] - pts[0, 1])
        e12 = math.hypot(pts[2, 0] - pts[1, 0], pts[2, 1] - pts[1, 1])
        if e01 >= e12 * 0.7:
            mid_top = 0.5 * (pts[0] + pts[1])
            mid_bot = 0.5 * (pts[3] + pts[2])
            p_a = [pts[0].tolist(), mid_top.tolist(), mid_bot.tolist(), pts[3].tolist()]
            p_b = [mid_top.tolist(), pts[1].tolist(), pts[2].tolist(), mid_bot.tolist()]
        else:
            mid_l = 0.5 * (pts[0] + pts[3])
            mid_r = 0.5 * (pts[1] + pts[2])
            p_a = [pts[0].tolist(), pts[1].tolist(), mid_r.tolist(), mid_l.tolist()]
            p_b = [mid_l.tolist(), mid_r.tolist(), pts[2].tolist(), pts[3].tolist()]

        def _make_half(poly_pts: List[List[float]], sid: str, col_v: int) -> ParkingSpaceRecord:
            arr = np.asarray(poly_pts, dtype=np.float64)
            cx, cy = float(np.mean(arr[:, 0])), float(np.mean(arr[:, 1]))
            return ParkingSpaceRecord(
                space_id=sid,
                row=orig.row,
                col=col_v,
                polygon=[[round(float(x), 1), round(float(y), 1)] for x, y in poly_pts],
                centroid=(round(cx, 1), round(cy, 1)),
                orientation_deg=orig.orientation_deg,
                width_px=round(0.5 * orig.width_px, 1),
                height_px=orig.height_px,
                static_occupancy=orig.static_occupancy,
                access_node_id=self._find_nearest_access_node(cx, cy),
                detection_source="manual_split",
                confidence=1.0,
                detection_method="manual_split",
                is_inferred=False,
            )

        rec_a = _make_half(p_a, orig.space_id, orig.col)
        new_id = self._next_space_id()
        rec_b = _make_half(p_b, new_id, orig.col + 1)
        self.spaces[idx : idx + 1] = [rec_a, rec_b]
        self._selected_space_idx = idx
        return rec_a, rec_b

    def merge_spaces(self, idx_a: int, idx_b: int) -> Optional[ParkingSpaceRecord]:
        """Merge two duplicate or over-split bays into one bounding bay."""
        if idx_a == idx_b or not (0 <= idx_a < len(self.spaces)) or not (0 <= idx_b < len(self.spaces)):
            return None
        sa, sb = self.spaces[idx_a], self.spaces[idx_b]
        all_pts = np.asarray(sa.polygon + sb.polygon, dtype=np.float32)
        rect = cv2.minAreaRect(all_pts)
        box = cv2.boxPoints(rect)
        s = box.sum(axis=1)
        diff = np.diff(box, axis=1).reshape(4)
        ordered = [
            box[int(np.argmin(s))].tolist(),
            box[int(np.argmin(diff))].tolist(),
            box[int(np.argmax(s))].tolist(),
            box[int(np.argmax(diff))].tolist(),
        ]
        cx, cy = float(np.mean(box[:, 0])), float(np.mean(box[:, 1]))
        rw, rh = sorted((float(rect[1][0]), float(rect[1][1])))
        merged = ParkingSpaceRecord(
            space_id=sa.space_id,
            row=sa.row,
            col=min(sa.col, sb.col),
            polygon=[[round(float(x), 1), round(float(y), 1)] for x, y in ordered],
            centroid=(round(cx, 1), round(cy, 1)),
            orientation_deg=sa.orientation_deg,
            width_px=round(rw, 1),
            height_px=round(rh, 1),
            static_occupancy="OCCUPIED" if ("OCCUPIED" in (sa.static_occupancy, sb.static_occupancy)) else "AVAILABLE",
            access_node_id=self._find_nearest_access_node(cx, cy),
            detection_source="manual_merged",
            confidence=1.0,
            detection_method="manual_merged",
            is_inferred=False,
        )
        hi, lo = max(idx_a, idx_b), min(idx_a, idx_b)
        self.spaces.pop(hi)
        self.spaces[lo] = merged
        self._selected_space_idx = lo
        return merged

    def _ensure_det_stages(self) -> Dict[str, np.ndarray]:
        if not self._det_stages:
            self._det_stages = dict(detect_parking_infrastructure(self.aoi_image, save_json=False).stage_frames)
        return self._det_stages

    def delete_space(self, idx: int) -> Optional[ParkingSpaceRecord]:
        if 0 <= idx < len(self.spaces):
            removed = self.spaces.pop(idx)
            if self._selected_space_idx == idx:
                self._selected_space_idx = None
            return removed
        return None

    def save_all(self, validated_by_user: bool = True) -> None:
        save_parking_layout(self.spaces)
        save_road_network(
            self.nodes,
            self.segments,
            entry_node=self.entry_node,
            exit_node=self.exit_node,
            controlled_nodes=self.controlled_nodes,
        )
        save_facility_metadata(
            (self.w, self.h),
            self.spaces,
            self.segments,
            entry_node=self.entry_node,
            exit_node=self.exit_node,
            controlled_nodes=self.controlled_nodes,
            validated_by_user=validated_by_user,
        )

    def run_interactive(self) -> bool:
        """Open OpenCV window for interactive verification and saving. Returns True if saved."""
        disp_w = 1180
        disp_h = int(round(disp_w * self.h / max(1, self.w)))
        sx, sy = self.w / float(disp_w), self.h / float(disp_h)
        win = "Aerial Facility Annotator ([A]Add [D]Del [B]RoadBlock [S]Save [Q]Quit)"
        node_lookup = {n.node_id: n.pos for n in self.nodes}

        def _on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
            ax, ay = max(0.0, min(self.w - 1.0, x * sx)), max(0.0, min(self.h - 1.0, y * sy))
            if event == cv2.EVENT_RBUTTONDOWN:
                idx = self._find_nearest_space(ax, ay)
                if idx is not None:
                    rem = self.delete_space(idx)
                    self._status = f"Deleted {rem.space_id}" if rem else self._status
                return

            if event == cv2.EVENT_LBUTTONDOWN:
                if self.mode == "add_box":
                    if self._pending_pt is None:
                        self._pending_pt = (ax, ay)
                        self._status = "Click opposite corner of new parking bay..."
                    else:
                        rec = self.add_space_from_rect(self._pending_pt, (ax, ay))
                        self._pending_pt = None
                        self.mode = "select"
                        self._status = f"Added {rec.space_id} ({int(rec.width_px)}x{int(rec.height_px)}px)"
                elif self.mode == "road_block":
                    # Find closest road segment
                    best_seg = None
                    best_d = 40.0
                    for seg in self.segments:
                        if not seg.segment_id or seg.u not in node_lookup or seg.v not in node_lookup:
                            continue
                        p1, p2 = node_lookup[seg.u], node_lookup[seg.v]
                        mx, my = 0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])
                        d = math.hypot(ax - mx, ay - my)
                        if d < best_d:
                            best_d = d
                            best_seg = seg.segment_id
                    if best_seg:
                        new_state = not any(s.segment_id == best_seg and s.blocked for s in self.segments)
                        for s in self.segments:
                            if s.segment_id == best_seg:
                                s.blocked = new_state
                        self._status = f"Road {best_seg} -> {'BLOCKED' if new_state else 'OPEN'}"
                elif self.mode == "merge":
                    idx = self._find_nearest_space(ax, ay)
                    if idx is not None:
                        if self._merge_first_idx is None:
                            self._merge_first_idx = idx
                            self._selected_space_idx = idx
                            self._status = f"Merge step 2: click second bay to merge with {self.spaces[idx].space_id}"
                        else:
                            m = self.merge_spaces(self._merge_first_idx, idx)
                            self._merge_first_idx = None
                            self.mode = "select"
                            self._status = f"Merged into {m.space_id}" if m else "Select 2 different bays to merge"
                else:
                    # Check vertex drag first on selected space
                    if self._selected_space_idx is not None and 0 <= self._selected_space_idx < len(self.spaces):
                        sp = self.spaces[self._selected_space_idx]
                        vd = [math.hypot(ax - v[0], ay - v[1]) for v in sp.polygon]
                        v_i = int(np.argmin(vd))
                        if vd[v_i] < 24.0:
                            self._drag_vertex_idx = v_i
                            return
                    idx = self._find_nearest_space(ax, ay)
                    self._selected_space_idx = idx
                    if idx is not None:
                        sp = self.spaces[idx]
                        self._status = (
                            f"Selected {sp.space_id} (conf={int(sp.confidence*100)}%, "
                            f"{'INFERRED' if sp.is_inferred else sp.detection_method})"
                        )
            elif event == cv2.EVENT_MOUSEMOVE and self._drag_vertex_idx is not None and self._selected_space_idx is not None:
                sp = self.spaces[self._selected_space_idx]
                sp.polygon[self._drag_vertex_idx] = [round(ax, 1), round(ay, 1)]
                arr = np.asarray(sp.polygon, dtype=np.float32)
                sp.centroid = (round(float(np.mean(arr[:, 0])), 1), round(float(np.mean(arr[:, 1])), 1))
                sp.detection_source = "user_verified"
            elif event == cv2.EVENT_LBUTTONUP:
                self._drag_vertex_idx = None

        cv2.namedWindow(win)
        cv2.setMouseCallback(win, _on_mouse)
        saved = False
        try:
            while True:
                stages = self._ensure_det_stages() if self.review_layer in (2, 3, 4) else {}
                if self.review_layer == 1:
                    vis = self.aoi_image.copy()
                elif self.review_layer == 2 and "preprocessed" in stages:
                    vis = stages["preprocessed"].copy()
                elif self.review_layer == 3 and "hough_lines" in stages:
                    vis = stages["hough_lines"].copy()
                elif self.review_layer == 4 and "candidate_polygons" in stages:
                    vis = stages["candidate_polygons"].copy()
                else:
                    vis = self.aoi_image.copy()
                    for idx, sp in enumerate(self.spaces):
                        pts = np.round(np.array(sp.polygon)).astype(np.int32)
                        is_sel = idx == self._selected_space_idx
                        if is_sel:
                            col = (0, 230, 255)
                            lbl = f"{sp.space_id}:{int(sp.confidence*100)}%"
                        elif self.review_layer == 6:
                            col = (40, 215, 115) if sp.confidence >= 0.75 else ((0, 200, 255) if sp.confidence >= 0.55 else (60, 110, 245))
                            lbl = f"{sp.space_id}:{int(sp.confidence*100)}%"
                        elif self.review_layer == 7:
                            col = (0, 195, 255) if sp.is_inferred else (40, 215, 115)
                            lbl = f"{sp.space_id}{'*INF' if sp.is_inferred else ''}"
                        else:
                            col = (60, 75, 240) if sp.static_occupancy == "OCCUPIED" else (40, 210, 110)
                            lbl = sp.space_id

                        cv2.polylines(vis, [pts], True, col, 3 if (is_sel or sp.is_inferred) else 2, cv2.LINE_AA)
                        if is_sel:
                            for vx, vy in sp.polygon:
                                cv2.circle(vis, (int(vx), int(vy)), 7, (0, 255, 255), -1)
                        cv2.putText(vis, lbl, (int(sp.centroid[0]) - 18, int(sp.centroid[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 2)

                    if self.review_layer == 5:
                        for seg in self.segments:
                            if seg.u in node_lookup and seg.v in node_lookup:
                                p1, p2 = node_lookup[seg.u], node_lookup[seg.v]
                                scol = (40, 40, 240) if seg.blocked else (255, 195, 50)
                                cv2.line(vis, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), scol, 3)
                        for n in self.nodes:
                            ncol = (0, 255, 130) if n.node_type == "entry" else ((60, 75, 240) if n.node_type == "exit" else (240, 200, 70))
                            cv2.circle(vis, (int(n.pos[0]), int(n.pos[1])), 6, ncol, -1)

                small = cv2.resize(vis, (disp_w, disp_h))
                cv2.rectangle(small, (0, 0), (disp_w, 46), (15, 22, 36), -1)
                layer_lbl = _REVIEW_LAYER_TITLES.get(self.review_layer, "5: Final")
                cv2.putText(
                    small,
                    f"Bays:{len(self.spaces)} | {layer_lbl} | Mode:{self.mode.upper()} | {self._status}",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (0, 230, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow(win, small)
                key = cv2.waitKey(16) & 0xFF
                if key in (ord("q"), 27):
                    break
                if ord("1") <= key <= ord("7"):
                    self.review_layer = key - ord("0")
                elif key == 9:
                    self.review_layer = (self.review_layer % 7) + 1
                elif key == ord("a"):
                    self.mode = "add_box"
                    self._pending_pt = None
                    self._status = "ADD BAY MODE: Click TL then BR corner"
                elif key == ord("x") and self._selected_space_idx is not None:
                    res = self.split_space(self._selected_space_idx)
                    self._status = f"Split into {res[0].space_id} & {res[1].space_id}" if res else self._status
                elif key == ord("m"):
                    if self._selected_space_idx is not None:
                        self._merge_first_idx = self._selected_space_idx
                        self.mode = "merge"
                        self._status = f"MERGE: Click second bay to merge with {self.spaces[self._merge_first_idx].space_id}"
                    else:
                        self._merge_first_idx = None
                        self.mode = "merge"
                        self._status = "MERGE: Click first bay, then second bay"
                elif key == ord("b"):
                    self.mode = "road_block" if self.mode != "road_block" else "select"
                    self._status = f"Mode -> {self.mode.upper()}"
                elif key == ord("d") and self._selected_space_idx is not None:
                    rem = self.delete_space(self._selected_space_idx)
                    self._status = f"Deleted {rem.space_id}" if rem else self._status
                elif key == ord("n"):
                    for i, sp in enumerate(sorted(self.spaces, key=lambda s: (round(s.centroid[1] / 60), s.centroid[0]))):
                        sp.space_id = f"A{i+1:02d}"
                    self._status = "Renumbered space IDs left-to-right top-to-bottom"
                elif key == ord("r"):
                    det = detect_parking_infrastructure(self.aoi_image, save_json=False)
                    self.spaces, self.nodes, self.segments = det.spaces, det.nodes, det.segments
                    self._det_stages = dict(det.stage_frames)
                    self._status = f"Re-ran CV detector ({len(self.spaces)} bays)"
                elif key in (ord("s"), 13, 10):
                    self.save_all(validated_by_user=True)
                    self._status = "SAVED parking_layout.json & road_network.json!"
                    saved = True
                    break
        finally:
            cv2.destroyAllWindows()
        return saved
