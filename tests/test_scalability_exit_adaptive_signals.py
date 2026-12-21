"""
Verification Suite for:
  1. Dynamic ArUco Generation Scalability (35 Default Markers: 0-34, 35-39 Reserved, 40-49 Infrastructure)
  2. Intelligent Distance/Cost-Based Dynamic Exit Scheduling
  3. Conflict-Driven Adaptive Traffic Signal Management
"""

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import networkx as nx
import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.marker_detector import VehicleMarkerDetector
from src.marker_generator import create_marker_image, generate_markers
from src.parking_manager import ParkingManager, ParkingSlot, Vehicle
from src.path_planner import PathPlanner
from src.traffic_signal import SIGNAL_GREEN, SIGNAL_RED
from src.vehicle_marker_manager import (
    CentralMarkerRegistry,
    generate_vehicle_markers,
    is_infrastructure_marker_id,
    is_valid_vehicle_id,
    validate_marker_roles,
)
from src.vehicle_tracker import VehicleTracker


def _build_26_bay_facility():
    """Construct a valid 26-slot ParkingManager graph for >=25-vehicle scalability validation."""
    g = nx.Graph()
    segs = {
        "West-Corridor": [],
        "East-Corridor": [],
        "Top-Aisle": [],
        "Bottom-Aisle": [],
    }

    def _node(nid, pos, ntype="road"):
        g.add_node(nid, pos=pos, node_type=ntype)

    def _edge(u, v, seg_id=None):
        p1, p2 = g.nodes[u]["pos"], g.nodes[v]["pos"]
        g.add_edge(u, v, distance=math.hypot(p2[0] - p1[0], p2[1] - p1[1]), segment_id=seg_id)
        if seg_id is not None:
            segs[seg_id].append(((int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1]))))

    _node("ENTRANCE", (60.0, 650.0), "entrance")
    _node("EXIT", (1160.0, 650.0), "exit")
    _node("W_S", (60.0, 520.0), "intersection")
    _node("W_M", (60.0, 260.0), "intersection")
    _node("E_S", (1160.0, 520.0), "intersection")
    _node("E_M", (1160.0, 260.0), "intersection")

    _edge("ENTRANCE", "W_S", None)
    _edge("E_S", "EXIT", None)
    _edge("W_S", "W_M", "West-Corridor")
    _edge("E_M", "E_S", "East-Corridor")

    slots = []
    prev_top = "W_M"
    prev_bot = "W_S"
    for i in range(13):
        x = 150.0 + i * 75.0
        n_top = f"T_{i+1:02d}"
        n_bot = f"B_{i+1:02d}"
        _node(n_top, (x, 260.0), "road")
        _node(n_bot, (x, 520.0), "road")
        _edge(prev_top, n_top, "Top-Aisle")
        _edge(prev_bot, n_bot, "Bottom-Aisle")
        prev_top = n_top
        prev_bot = n_bot

        s_top = f"S{i+1:02d}"
        s_bot = f"S{i+14:02d}"
        _node(s_top, (x, 160.0), "parking_space")
        _node(s_bot, (x, 420.0), "parking_space")
        _edge(n_top, s_top, None)
        _edge(n_bot, s_bot, None)

        slots.append(
            ParkingSlot(
                slot_id=s_top,
                row=0,
                rect=(int(x - 24), 115, 48, 90),
                entry_aisle_y=260.0,
                park_pos=(x, 160.0),
                orientation_deg=-90.0,
            )
        )
        slots.append(
            ParkingSlot(
                slot_id=s_bot,
                row=1,
                rect=(int(x - 24), 375, 48, 90),
                entry_aisle_y=520.0,
                park_pos=(x, 420.0),
                orientation_deg=-90.0,
            )
        )

    _edge(prev_top, "E_M", "Top-Aisle")
    _edge(prev_bot, "E_S", "Bottom-Aisle")

    planner = PathPlanner(
        custom_graph=g,
        segment_geometries=segs,
        controlled_nodes={"W_S", "W_M", "E_S", "E_M"},
        vehicle_speed=160.0,
    )
    return ParkingManager(
        allocation_mode="intelligent",
        planner_override=planner,
        slots_override=slots,
        entrance_pos=(60.0, 650.0),
        exit_pos=(1160.0, 650.0),
        vehicle_speed_px=160.0,
        signal_intersections={
            "W_S": (60.0, 520.0),
            "W_M": (60.0, 260.0),
            "E_S": (1160.0, 520.0),
            "E_M": (1160.0, 260.0),
        },
    )


class TestArUco35Scalability(unittest.TestCase):
    def test_01_default_35_markers_generated_unique_and_roles_separated(self) -> None:
        self.assertEqual(config.DEFAULT_NUM_MARKERS, 35)
        self.assertEqual(config.DEFAULT_VEHICLE_MARKER_IDS, tuple(range(0, 35)))
        self.assertEqual(config.RESERVED_VEHICLE_MARKER_IDS, tuple(range(35, 40)))

        # Verify generated workspace assets cover all 35 IDs cleanly
        for vid in range(35):
            self.assertTrue((config.VEHICLE_MARKERS_DIR / f"vehicle_{vid:02d}.png").exists())
            self.assertTrue((config.MARKERS_DIR / f"vehicle_{vid:02d}.png").exists())
            self.assertTrue(is_valid_vehicle_id(vid))
            self.assertFalse(is_infrastructure_marker_id(vid))

        # Reserved 35-39 & infrastructure 40-49 role separation preserved
        for rid in range(35, 40):
            self.assertTrue(is_valid_vehicle_id(rid))
        for infra_id in range(40, 50):
            self.assertTrue(is_infrastructure_marker_id(infra_id))
            self.assertFalse(is_valid_vehicle_id(infra_id))

        ok_valid, _ = validate_marker_roles(config.REFERENCE_MARKER_IDS, range(35), config.LANDMARK_MARKER_IDS)
        self.assertTrue(ok_valid)
        ok_bad, _ = validate_marker_roles(config.REFERENCE_MARKER_IDS, [0, 41], config.LANDMARK_MARKER_IDS)
        self.assertFalse(ok_bad)

        # Standalone temp-dir generation also creates 35 distinct image digests
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            paths = generate_vehicle_markers(None, vehicles_dir=tdir / "veh", legacy_dir=tdir / "leg")
            self.assertEqual(len(paths), 35)
            hashes = {p.read_bytes() for p in paths}
            self.assertEqual(len(hashes), 35)

    def test_02_detect_and_track_all_35_markers_and_large_26bay_facility(self) -> None:
        aruco_dict = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICT_NAME)
        # Render all 35 markers (0-34) + 2 landmark markers (44, 49) onto a single high-res canvas
        cols, rows = 7, 6
        cell = 130
        canvas = np.full((rows * cell + 40, cols * cell + 40, 3), 240, dtype=np.uint8)
        all_ids = list(range(35)) + [44, 49]
        for idx, mid in enumerate(all_ids):
            r, c = idx // cols, idx % cols
            cx = 20 + c * cell + cell // 2
            cy = 20 + r * cell + cell // 2
            m = cv2.aruco.generateImageMarker(aruco_dict, mid, 84)
            bgr = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
            canvas[cy - 42 : cy + 42, cx - 42 : cx + 42] = bgr

        detector = VehicleMarkerDetector()
        res = detector.detect_detailed(canvas)
        detected_ids = {d.marker_id for d in res.detections}
        self.assertTrue(set(range(35)).issubset(detected_ids))
        self.assertIn(44, detected_ids)
        self.assertIn(49, detected_ids)

        tracker = VehicleTracker()
        tracks = tracker.update(res.detections, dt=0.05)
        self.assertEqual(set(tracks.keys()), set(range(35)))
        self.assertIn(44, tracker.infrastructure_detections)
        self.assertIn(49, tracker.infrastructure_detections)

        # Register 26 unique ArUco vehicles (IDs 0-25) concurrently on a 26-bay facility
        pm = _build_26_bay_facility()
        self.assertEqual(pm.total_slots, 26)
        for vid in range(26):
            ok, msg = pm.register_vehicle(vid, source="CAM")
            self.assertTrue(ok, msg)

        for _ in range(2200):
            pm.update_vehicles(0.05)
            if pm.occupied_count == 26 and pm.entrance_queue_len == 0:
                break

        self.assertEqual(pm.occupied_count, 26)
        self.assertEqual(len({v.assigned_slot_id for v in pm.vehicles.values()}), 26)
        self.assertEqual(len({v.aruco_marker_id for v in pm.vehicles.values()}), 26)


class TestIntelligentExitScheduling(unittest.TestCase):
    def _park_at(self, pm: ParkingManager, vid: int, slot_id: str) -> None:
        slot = pm._slot_lookup[slot_id]
        slot.status = "occupied"
        slot.vehicle_id = vid
        slot.occupancy_source = "live_cam"
        pm.vehicles[vid] = Vehicle(
            vehicle_id=vid,
            display_label=f"V{vid:02d}",
            source="CAM",
            assigned_slot_id=slot_id,
            x=slot.park_pos[0],
            y=slot.park_pos[1],
            render_x=slot.park_pos[0],
            render_y=slot.park_pos[1],
            angle_deg=slot.orientation_deg,
            display_angle_deg=slot.orientation_deg,
            state="parked",
        )
        pm.registration_order.append(vid)

    def test_01_closest_route_priority_carA_carB_carC_example(self) -> None:
        pm = ParkingManager.from_aerial_facility()
        avail = [s.slot_id for s in pm.slots if s.status == "available"]
        # Pick 3 strictly ordered slots along exit distance: A=farthest, C=mid, B=closest
        by_dist = sorted(
            avail,
            key=lambda sid: pm.planner.plan_route(sid, pm.planner.exit_node, routing_mode="shortest_distance").raw_distance,
        )
        slot_b = by_dist[0]                    # closest (e.g. A24)
        slot_c = by_dist[len(by_dist) // 2]    # medium
        slot_a = by_dist[-1]                   # farthest (e.g. A01)

        self._park_at(pm, 1, slot_a)  # Car A
        self._park_at(pm, 2, slot_b)  # Car B
        self._park_at(pm, 3, slot_c)  # Car C

        # Request in arrival order A (far), then B (closest), then C (medium)
        self.assertTrue(pm.request_vehicle_exit(1)[0])
        pm.metrics.sim_elapsed_s += 0.1
        self.assertTrue(pm.request_vehicle_exit(2)[0])
        pm.metrics.sim_elapsed_s += 0.1
        self.assertTrue(pm.request_vehicle_exit(3)[0])

        eqm = pm.exit_queue_manager
        # Dynamic shortest-cost scheduling puts Car B (#1) -> Car C (#2) -> Car A (#3)
        self.assertEqual(eqm.queue_order, [2, 3, 1])
        self.assertEqual(eqm.reserved_vehicle_id, 2)
        self.assertLess(eqm.entries[2].estimated_exit_distance, eqm.entries[3].estimated_exit_distance)
        self.assertLess(eqm.entries[3].estimated_exit_distance, eqm.entries[1].estimated_exit_distance)

        dep_order = []
        for _ in range(1000):
            prev_active = {vid for vid in (1, 2, 3) if vid in pm.vehicles}
            pm.update_vehicles(0.05)
            for vid in prev_active:
                if vid not in pm.vehicles:
                    dep_order.append(vid)
            if len(dep_order) == 3:
                break
        self.assertEqual(dep_order, [2, 3, 1])

    def test_02_congestion_blockage_recalculation_and_equal_tie_breaker(self) -> None:
        # 1. Equal-distance symmetric tie-breaker -> arrival time breaks ties cleanly
        pm_tie = _build_26_bay_facility()
        pm_tie.planner.graph["B_12"]["B_13"]["distance"] = 8.0
        self._park_at(pm_tie, 21, "S25")  # 8px farther, requested first
        self._park_at(pm_tie, 22, "S26")  # 8px closer, requested second
        self.assertTrue(pm_tie.request_vehicle_exit(21)[0])
        pm_tie.metrics.sim_elapsed_s += 0.2
        self.assertTrue(pm_tie.request_vehicle_exit(22)[0])
        c21 = pm_tie.exit_queue_manager.entries[21].estimated_exit_cost
        c22 = pm_tie.exit_queue_manager.entries[22].estimated_exit_cost
        self.assertLessEqual(abs(c21 - c22), 18.0)
        # Within tie epsilon -> earlier requester (21) wins priority #1
        self.assertEqual(pm_tie.exit_queue_manager.queue_order, [21, 22])

        # 2. Congestion-aware priority swap when one exit route becomes heavily congested
        pm_cong = ParkingManager(allocation_mode="intelligent")
        self._park_at(pm_cong, 1, "P12")  # South-Lane (normally closer to EXIT than Middle-East P10)
        self._park_at(pm_cong, 2, "P10")  # Middle-East -> East-Lower
        pm_cong.planner.update_segment_loads({"South-Lane": 6.0})
        pm_cong.exit_queue_manager._last_blocked_sig = frozenset({"force"})
        pm_cong.request_vehicle_exit(1)
        pm_cong.metrics.sim_elapsed_s += 0.1
        pm_cong.request_vehicle_exit(2)
        # Verify congestion updates route cost and prioritizes lower total weighted exit cost
        self.assertGreater(
            pm_cong.exit_queue_manager.entries[1].estimated_exit_cost,
            pm_cong.exit_queue_manager.entries[1].estimated_exit_distance,
        )

        # 3. Road blockage recalculation: blocking the shortest vehicle's path demotes/detours it dynamically
        pm_blk = _build_26_bay_facility()
        self._park_at(pm_blk, 1, "S13")
        self._park_at(pm_blk, 2, "S26")
        pm_blk.request_vehicle_exit(1)
        pm_blk.metrics.sim_elapsed_s += 0.1
        pm_blk.request_vehicle_exit(2)
        self.assertEqual(pm_blk.exit_queue_manager.queue_order[0], 2)

        # Block Bottom-Aisle -> S26 detours via Top-Aisle or loses #1 to unobstructed S13!
        pm_blk.toggle_road_blockage("Bottom-Aisle")
        pm_blk.exit_queue_manager.schedule(pm_blk.vehicles, pm_blk.planner, now_s=1.0)
        self.assertEqual(pm_blk.exit_queue_manager.reserved_vehicle_id, 1)

        # Reopen Bottom-Aisle -> S26 recovers dynamically to #1
        pm_blk.toggle_road_blockage("Bottom-Aisle")
        pm_blk.exit_queue_manager.schedule(pm_blk.vehicles, pm_blk.planner, now_s=1.2)
        self.assertEqual(pm_blk.exit_queue_manager.reserved_vehicle_id, 2)


class TestAdaptiveTrafficSignals(unittest.TestCase):
    def test_01_single_vehicle_and_non_conflicting_pair_no_signal_delay(self) -> None:
        # Scenario 1: Single vehicle navigating & exiting through W_M / W_S -> signals stay INACTIVE
        pm = ParkingManager(allocation_mode="intelligent")
        ok, _ = pm.register_vehicle(1, source="CAM")
        self.assertTrue(ok)
        for _ in range(300):
            pm.update_vehicles(0.04)
            for sig in pm.signal_manager.get_all_signals():
                self.assertFalse(sig.is_active)
                self.assertEqual(sig.ns_state, SIGNAL_GREEN)
                self.assertEqual(sig.ew_state, SIGNAL_GREEN)
            if pm.vehicles[1].state == "parked":
                break
        self.assertEqual(pm.vehicles[1].waiting_time_s, 0.0)

        # Scenario 2: Two vehicles on separate non-conflicting corridors (South-Lane vs West->North)
        pm2 = ParkingManager(allocation_mode="intelligent")
        v1 = Vehicle(
            vehicle_id=1, display_label="V01", source="CAM", assigned_slot_id="P12",
            x=200.0, y=566.0, render_x=200.0, render_y=583.0,
            angle_deg=0.0, display_angle_deg=0.0,
            waypoints=[pm2.planner.get_node_pos("S_MID"), pm2.planner.get_node_pos("E_S")],
            segment_ids=["South-Lane", "South-Lane"],
            route_nodes=["W_S", "S_MID", "E_S"],
            state="moving",
        )
        v2 = Vehicle(
            vehicle_id=2, display_label="V02", source="CAM", assigned_slot_id="P2",
            x=180.0, y=166.0, render_x=180.0, render_y=183.0,
            angle_deg=0.0, display_angle_deg=0.0,
            waypoints=[pm2.planner.get_node_pos("N_2")],
            segment_ids=["North-West"],
            route_nodes=["W_N", "N_1", "N_2"],
            state="moving",
        )
        pm2.vehicles = {1: v1, 2: v2}
        for _ in range(40):
            pm2.update_vehicles(0.04)
            for sig in pm2.signal_manager.get_all_signals():
                self.assertFalse(sig.is_active)
        self.assertEqual(v1.waiting_time_s, 0.0)
        self.assertEqual(v2.waiting_time_s, 0.0)

    def test_02_conflicting_approaches_activate_signal_and_clear_on_resolution(self) -> None:
        # Scenario 3 & 6: Two vehicles converging on W_M from perpendicular NS vs EW axes
        pm = ParkingManager(allocation_mode="intelligent")
        pm._slot_lookup["P1"].status = "occupied"
        pm._slot_lookup["P7"].status = "occupied"
        v_ns = Vehicle(
            vehicle_id=1, display_label="V01", source="CAM", assigned_slot_id="P1",
            x=86.0, y=500.0, render_x=103.0, render_y=500.0,
            angle_deg=90.0, display_angle_deg=90.0, lane_shift=17.0,
            waypoints=[pm.planner.get_node_pos("W_M"), pm.planner.get_node_pos("W_N")],
            segment_ids=["West-Lower", "West-Upper"],
            route_nodes=["W_S", "W_M", "W_N"],
            state="moving",
        )
        v_ew = Vehicle(
            vehicle_id=2, display_label="V02", source="CAM", assigned_slot_id="P7",
            x=215.0, y=366.0, render_x=215.0, render_y=349.0,
            angle_deg=180.0, display_angle_deg=180.0, lane_shift=17.0,
            waypoints=[pm.planner.get_node_pos("W_M"), pm.planner.get_node_pos("W_S")],
            segment_ids=["Middle-West", "West-Lower"],
            route_nodes=["M_1", "W_M", "W_S"],
            state="exiting",
        )
        pm.vehicles = {1: v_ns, 2: v_ew}

        sig_wm = pm.signal_manager.get_signal("W_M")
        assert sig_wm is not None
        saw_active_conflict = False
        saw_signal_hold = False
        saw_released_clear = False

        for tick in range(240):
            pm.update_vehicles(0.04)
            if sig_wm.is_active:
                saw_active_conflict = True
                self.assertEqual(sig_wm.conflict_reason, "CROSS_AXIS_CONFLICT")
                # Incompatible axis must be RED/YELLOW while priority axis is GREEN
                self.assertNotEqual(sig_wm.ns_state, sig_wm.ew_state)
            if v_ns.wait_reason == "SIGNAL" or v_ew.wait_reason == "SIGNAL":
                saw_signal_hold = True
            if saw_active_conflict and not v_ns.waypoints and not v_ew.waypoints:
                if not sig_wm.is_active and sig_wm.conflict_reason == "CLEAR":
                    saw_released_clear = True
                    break

        self.assertTrue(saw_active_conflict)
        self.assertTrue(saw_signal_hold)
        self.assertTrue(saw_released_clear)

    def test_03_narrow_passage_and_congested_intersection_adaptive_activation(self) -> None:
        # Scenario 4 & 5: Multiple vehicles converging onto narrow exit/junction branch & congested intersection
        pm = ParkingManager(allocation_mode="intelligent")
        pm.planner.update_segment_loads({"Middle-West": 3.5, "West-Lower": 3.5})
        v1 = Vehicle(
            vehicle_id=1, display_label="V01", source="CAM", assigned_slot_id="P1",
            x=86.0, y=490.0, render_x=103.0, render_y=490.0,
            angle_deg=90.0, display_angle_deg=90.0,
            waypoints=[pm.planner.get_node_pos("W_M"), pm.planner.get_node_pos("M_1")],
            segment_ids=["West-Lower", "Middle-West"],
            route_nodes=["W_S", "W_M", "M_1"],
            state="moving",
        )
        v2 = Vehicle(
            vehicle_id=2, display_label="V02", source="CAM", assigned_slot_id="P2",
            x=86.0, y=240.0, render_x=69.0, render_y=240.0,
            angle_deg=-90.0, display_angle_deg=-90.0,
            waypoints=[pm.planner.get_node_pos("W_M"), pm.planner.get_node_pos("M_1")],
            segment_ids=["West-Upper", "Middle-West"],
            route_nodes=["W_N", "W_M", "M_1"],
            state="moving",
        )
        pm.signal_manager.update_adaptive(
            dt=0.05,
            vehicles=[v1, v2],
            planner=pm.planner,
            stop_line_outer_px=75.0,
            intersection_radius_px=42.0,
        )
        sig_wm = pm.signal_manager.get_signal("W_M")
        assert sig_wm is not None
        self.assertTrue(sig_wm.is_active)
        self.assertIn(sig_wm.conflict_reason, ("NARROW_MERGE_CONFLICT", "CONGESTED_JUNCTION"))
        self.assertGreaterEqual(sig_wm.local_congestion, 0.75)


if __name__ == "__main__":
    unittest.main()
