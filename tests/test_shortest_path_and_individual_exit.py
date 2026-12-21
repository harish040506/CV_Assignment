"""
Deterministic Shortest-Path, Individual Exit Control, UI Selection & Visual Demo Tests.

Covers:
  - Part 6 (#18): 10 shortest-path routing, snapping, validation & replanning tests
  - Part 6 (#19): 9 individual vehicle selection, exit, cancel, slot ownership & CV sync tests
  - Part 6 (#21): Deterministic simulator visual demonstrations A, B, and D
    (Demo C 6-vehicle simultaneous queue is covered by tests/test_exit_queue_traffic.py)
"""

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import networkx as nx
import pygame

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.aerial_facility_simulator import AerialParkingSimulator
from src.parking_manager import ParkingManager
from src.path_planner import (
    ROUTING_MODE_CONGESTION,
    ROUTING_MODE_SAFEST,
    ROUTING_MODE_SHORTEST,
    PathPlanner,
)


def _edge_weight_sum(planner: PathPlanner, node_path) -> float:
    return sum(
        float(planner.graph[u][v]["distance"])
        for u, v in zip(node_path[:-1], node_path[1:])
    )


def _park_aerial_vehicle_at(pm: ParkingManager, vid: int, slot_idx: int) -> str:
    """Place a CAM vehicle parked neatly inside an available aerial slot."""
    avail = [s for s in pm.slots if s.status == "available"]
    slot = avail[slot_idx]
    slot.status = "occupied"
    slot.vehicle_id = vid
    slot.occupancy_source = "live_cam"
    slot.occupancy_origin = "LIVE_CAMERA"

    from src.parking_manager import VEHICLE_COLORS, Vehicle

    v = Vehicle(
        vehicle_id=vid,
        display_label=f"V{vid:02d}",
        source="CAM",
        assigned_slot_id=slot.slot_id,
        x=float(slot.park_pos[0]),
        y=float(slot.park_pos[1]),
        render_x=float(slot.park_pos[0]),
        render_y=float(slot.park_pos[1]),
        angle_deg=float(slot.orientation_deg),
        display_angle_deg=float(slot.orientation_deg),
        state="parked",
        color=VEHICLE_COLORS[vid % len(VEHICLE_COLORS)],
        aruco_marker_id=vid,
        parking_verification_state="CV_PARKED_VERIFIED",
    )
    pm.vehicles[vid] = v
    pm.registration_order.append(vid)
    return slot.slot_id


def _build_diamond_test_planner() -> PathPlanner:
    """Build deterministic multi-path directed graph with short vs long routes & obstacle edge."""
    g = nx.DiGraph()
    nodes = {
        "ENTRANCE": ((0.0, 100.0), "entry"),
        "J_START": ((80.0, 100.0), "intersection"),
        "J_SHORT_1": ((200.0, 100.0), "road"),
        "J_SHORT_2": ((320.0, 100.0), "road"),
        "J_LONG_1": ((240.0, 260.0), "road"),
        "J_SAFE_1": ((80.0, 0.0), "road"),
        "J_SAFE_2": ((400.0, 0.0), "road"),
        "J_END": ((400.0, 100.0), "intersection"),
        "S_TARGET": ((400.0, 160.0), "parking_space"),
        "BAY_MID": ((260.0, 140.0), "parking_space"),
        "EXIT": ((480.0, 100.0), "exit"),
        "ISOLATED": ((900.0, 900.0), "road"),
    }
    for nid, (pos, ntype) in nodes.items():
        g.add_node(nid, pos=pos, node_type=ntype)

    seg_geoms = {
        "Seg-Short": [((80, 100), (200, 100)), ((200, 100), (320, 100)), ((320, 100), (400, 100))],
        "Seg-Long": [((80, 100), (240, 260)), ((240, 260), (400, 100))],
        "Seg-Safe": [((80, 100), (80, 0)), ((80, 0), (400, 0)), ((400, 0), (400, 100))],
    }

    def add_bidir(u, v, seg):
        p1, p2 = nodes[u][0], nodes[v][0]
        d = ((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2) ** 0.5
        g.add_edge(u, v, distance=d, segment_id=seg)
        g.add_edge(v, u, distance=d, segment_id=seg)

    # Entrance / exit / target spurs
    add_bidir("ENTRANCE", "J_START", None)
    add_bidir("J_END", "EXIT", None)
    add_bidir("J_END", "S_TARGET", None)
    # Shortcut through BAY_MID (must NEVER be used for intermediate travel!)
    add_bidir("J_SHORT_1", "BAY_MID", None)
    add_bidir("BAY_MID", "J_SHORT_2", None)

    # Short path: J_START -> J_SHORT_1 -> J_SHORT_2 -> J_END (total road = 320 px)
    add_bidir("J_START", "J_SHORT_1", "Seg-Short")
    add_bidir("J_SHORT_1", "J_SHORT_2", "Seg-Short")
    add_bidir("J_SHORT_2", "J_END", "Seg-Short")

    # Longer alternative: J_START -> J_LONG_1 -> J_END (2 * hypot(160, 160) ~ 452.5 px)
    add_bidir("J_START", "J_LONG_1", "Seg-Long")
    add_bidir("J_LONG_1", "J_END", "Seg-Long")

    # Outer perimeter safest route (total 520 px, avoids controlled intersection J_START->J_SHORT)
    add_bidir("J_START", "J_SAFE_1", "Seg-Safe")
    add_bidir("J_SAFE_1", "J_SAFE_2", "Seg-Safe")
    add_bidir("J_SAFE_2", "J_END", "Seg-Safe")

    return PathPlanner(
        custom_graph=g,
        segment_geometries=seg_geoms,
        controlled_nodes={"J_START", "J_END"},
        entrance_node="ENTRANCE",
        exit_node="EXIT",
        segment_capacity=1.0,
        slot_meta={"S_TARGET": (0, 0, -90.0), "BAY_MID": (0, 1, -90.0)},
    )


class TestShortestPathAndIndividualExit(unittest.TestCase):
    """Part 6 (#18, #19, #21) comprehensive verification."""

    # =========================================================================
    # SECTION 18: 10 DETERMINISTIC SHORTEST-PATH ROUTING & DIAGNOSTIC TESTS
    # =========================================================================

    def test_sp_01_direct_road_route(self) -> None:
        planner = _build_diamond_test_planner()
        plan = planner.plan_route("J_START", "J_SHORT_1", routing_mode=ROUTING_MODE_SHORTEST)
        self.assertEqual(plan.node_path, ["J_START", "J_SHORT_1"])
        self.assertAlmostEqual(plan.raw_distance, _edge_weight_sum(planner, plan.node_path), places=3)
        self.assertAlmostEqual(plan.raw_distance, 120.0, places=2)
        self.assertTrue(plan.is_valid)

    def test_sp_02_multiple_alternative_routes_and_no_bay_shortcut(self) -> None:
        planner = _build_diamond_test_planner()
        plan = planner.plan_route("ENTRANCE", "S_TARGET", routing_mode=ROUTING_MODE_SHORTEST)
        self.assertEqual(
            plan.node_path,
            ["ENTRANCE", "J_START", "J_SHORT_1", "J_SHORT_2", "J_END", "S_TARGET"],
        )
        self.assertNotIn("BAY_MID", plan.node_path)
        self.assertAlmostEqual(plan.raw_distance, _edge_weight_sum(planner, plan.node_path), places=3)
        self.assertTrue(plan.is_valid)

    def test_sp_03_shortest_geometric_vs_longer_alternative(self) -> None:
        planner = _build_diamond_test_planner()
        short_plan = planner.plan_route("J_START", "J_END", routing_mode=ROUTING_MODE_SHORTEST)
        planner.block_segment("Seg-Short")
        long_plan = planner.plan_route("J_START", "J_END", routing_mode=ROUTING_MODE_SHORTEST)
        self.assertLess(short_plan.raw_distance, long_plan.raw_distance)
        self.assertAlmostEqual(short_plan.raw_distance, 320.0, places=2)
        self.assertAlmostEqual(long_plan.raw_distance, _edge_weight_sum(planner, long_plan.node_path), places=3)

    def test_sp_04_shortest_geometric_route_blocked_by_obstacle(self) -> None:
        planner = _build_diamond_test_planner()
        # Place static physical obstacle directly blocking edge (J_SHORT_1 -> J_SHORT_2)
        planner.set_static_obstacles([("OBS_WALL", 260.0, 100.0, 0.0, 60.0, 40.0)])
        plan = planner.plan_route("J_START", "J_END", routing_mode=ROUTING_MODE_SHORTEST)
        self.assertNotIn("J_SHORT_1", plan.node_path)
        self.assertEqual(plan.node_path, ["J_START", "J_LONG_1", "J_END"])
        self.assertTrue(plan.is_valid)

    def test_sp_05_disconnected_road_graph_and_diagnostics(self) -> None:
        planner = _build_diamond_test_planner()
        with self.assertRaises(nx.NetworkXNoPath):
            planner.plan_route("ENTRANCE", "ISOLATED", routing_mode=ROUTING_MODE_SHORTEST)
        self.assertIsNotNone(planner.last_route_diagnostics)
        assert planner.last_route_diagnostics is not None
        self.assertFalse(planner.last_route_diagnostics.is_valid)
        self.assertEqual(planner.last_route_diagnostics.target_node, "ISOLATED")

    def test_sp_06_bad_source_node_snapping_avoids_bay_and_obstacle(self) -> None:
        planner = _build_diamond_test_planner()
        # Put obstacle blocking straight line from point to J_SHORT_1, point right next to BAY_MID
        planner.set_static_obstacles([("OBS_BAR", 230.0, 118.0, 0.0, 30.0, 30.0)])
        # Even near BAY_MID (260, 140), must NOT snap to BAY_MID parking_space node
        src, _ = planner.snap_point_to_road((258.0, 138.0), target_node="EXIT", prefer_reachable=True)
        self.assertNotEqual(src, "BAY_MID")
        self.assertNotEqual(src, "ISOLATED")
        self.assertEqual(planner.graph.nodes[src].get("node_type") != "parking_space", True)
        plan = planner.plan_point_route((258.0, 138.0), "EXIT", routing_mode=ROUTING_MODE_SHORTEST)
        self.assertTrue(plan.is_valid)

    def test_sp_07_bad_destination_node_snapping_prefers_accessible_road(self) -> None:
        planner = _build_diamond_test_planner()
        # Destination coordinate near S_TARGET (400, 160): road snapping avoids parking_space & isolated nodes
        dst, _ = planner.snap_point_to_road((402.0, 155.0), prefer_reachable=False)
        self.assertEqual(dst, "J_END")
        self.assertNotEqual(dst, "S_TARGET")

    def test_sp_08_congestion_aware_and_safest_choose_alternative(self) -> None:
        planner = _build_diamond_test_planner()
        planner.update_segment_loads({"Seg-Short": 1.0, "Seg-Long": 0.0, "Seg-Safe": 0.0})
        cong_plan = planner.plan_route("J_START", "J_END", routing_mode=ROUTING_MODE_CONGESTION)
        self.assertEqual(cong_plan.node_path, ["J_START", "J_LONG_1", "J_END"])
        # Safest mode also picks clean uncongested route and records routing_mode cleanly
        safe_plan = planner.plan_route("J_START", "J_END", routing_mode=ROUTING_MODE_SAFEST)
        self.assertEqual(safe_plan.routing_mode, ROUTING_MODE_SAFEST)
        self.assertTrue(safe_plan.is_valid)

    def test_sp_09_shortest_distance_ignores_congestion_penalties(self) -> None:
        planner = _build_diamond_test_planner()
        planner.update_segment_loads({"Seg-Short": 1.0, "Seg-Long": 0.0, "Seg-Safe": 0.0})
        short_plan = planner.plan_route("J_START", "J_END", routing_mode=ROUTING_MODE_SHORTEST)
        self.assertEqual(short_plan.node_path, ["J_START", "J_SHORT_1", "J_SHORT_2", "J_END"])
        self.assertAlmostEqual(short_plan.weighted_cost, short_plan.raw_distance, places=4)
        self.assertAlmostEqual(short_plan.congestion_penalty, 0.0, places=4)

        # Verify ParkingManager in shortest_distance mode preserves shortest route across updates
        pm = ParkingManager.from_aerial_facility(routing_mode=ROUTING_MODE_SHORTEST)
        pm.planner.update_segment_loads({"Lower-West": 10.0, "Lower-East": 10.0})
        pm.register_vehicle(1, source="CAM")
        v = pm.vehicles[1]
        self.assertAlmostEqual(v.route_cost, v.estimated_distance, places=2)
        for _ in range(40):
            pm.update_vehicles(0.05)
        self.assertEqual(pm.metrics.reroute_count, 0)

    def test_sp_10_dynamic_replanning_after_blockage_and_no_oscillation(self) -> None:
        pm = ParkingManager.from_aerial_facility(routing_mode=ROUTING_MODE_SHORTEST)
        a12_idx = next(
            i for i, s in enumerate([sl for sl in pm.slots if sl.status == "available"])
            if s.slot_id == "A12"
        )
        sid = _park_aerial_vehicle_at(pm, 2, a12_idx)
        ok, _ = pm.request_vehicle_exit(2)
        self.assertTrue(ok)
        v = pm.vehicles[2]
        for _ in range(3):
            pm.update_vehicles(0.05)

        # Block Lower-East ahead while vehicle is approaching on Lower-West -> must detour via Upper loop
        block_seg = "Lower-East"
        self.assertIn(block_seg, v.segment_ids)
        pm.toggle_road_blockage(block_seg)
        self.assertGreaterEqual(pm.reroute_count, 1)
        self.assertEqual(v.assigned_slot_id, sid)
        self.assertNotIn(block_seg, v.segment_ids)
        self.assertTrue(any(seg in ("Upper-West", "Upper-East") for seg in v.segment_ids if seg))

        # Repeated reroute check under unchanged topology must NOT oscillate
        rr_before = pm.reroute_count
        pm.reroute_affected_vehicles(force_congestion_check=True)
        self.assertEqual(pm.reroute_count, rr_before)

    # =========================================================================
    # SECTION 19: 9 DETERMINISTIC INDIVIDUAL VEHICLE EXIT TESTS
    # =========================================================================

    def test_exit_01_single_vehicle_request_completes(self) -> None:
        pm = ParkingManager.from_aerial_facility()
        sid = _park_aerial_vehicle_at(pm, 1, 0)
        avail_before = pm.available_count
        ok, _ = pm.request_vehicle_exit(1)
        self.assertTrue(ok)
        for _ in range(600):
            pm.update_vehicles(0.05)
            if 1 not in pm.vehicles:
                break
        self.assertNotIn(1, pm.vehicles)
        self.assertEqual(pm._slot_lookup[sid].status, "available")
        self.assertEqual(pm.available_count, avail_before + 1)

    def test_exit_02_select_v03_while_v01_v02_v04_remain_parked(self) -> None:
        pm = ParkingManager.from_aerial_facility()
        s1 = _park_aerial_vehicle_at(pm, 1, 0)
        s2 = _park_aerial_vehicle_at(pm, 2, 1)
        s3 = _park_aerial_vehicle_at(pm, 3, 7)
        s4 = _park_aerial_vehicle_at(pm, 4, 8)

        ok, _ = pm.request_vehicle_exit(3)
        self.assertTrue(ok)
        self.assertEqual(pm.vehicles[3].state, "exiting")
        for vid in (1, 2, 4):
            self.assertEqual(pm.vehicles[vid].state, "parked")
            self.assertEqual(pm.get_vehicle_lifecycle_label(pm.vehicles[vid]), "PARKED")

        for _ in range(600):
            pm.update_vehicles(0.05)
            if 3 not in pm.vehicles:
                break

        self.assertNotIn(3, pm.vehicles)
        self.assertEqual(pm._slot_lookup[s3].status, "available")
        for vid, sid in [(1, s1), (2, s2), (4, s4)]:
            self.assertIn(vid, pm.vehicles)
            self.assertEqual(pm.vehicles[vid].state, "parked")
            self.assertEqual(pm._slot_lookup[sid].vehicle_id, vid)
            self.assertEqual(pm._slot_lookup[sid].status, "occupied")

    def test_exit_03_different_rows_only_target_exits(self) -> None:
        pm = ParkingManager.from_aerial_facility()
        s_top = _park_aerial_vehicle_at(pm, 1, 0)
        avail_indices = [i for i, s in enumerate(pm.slots) if s.status == "available"]
        s_bot = pm.slots[avail_indices[-1]].slot_id
        # Park V02 at bottom row
        _park_aerial_vehicle_at(pm, 2, len([s for s in pm.slots if s.status == "available"]) - 1)

        ok, _ = pm.request_vehicle_exit(1)
        self.assertTrue(ok)
        for _ in range(700):
            pm.update_vehicles(0.05)
            if 1 not in pm.vehicles:
                break
        self.assertEqual(pm._slot_lookup[s_top].status, "available")
        self.assertIn(2, pm.vehicles)
        self.assertEqual(pm.vehicles[2].state, "parked")
        self.assertIsNotNone(s_bot)

    def test_exit_04_repeated_duplicate_exit_requests_safe(self) -> None:
        pm = ParkingManager.from_aerial_facility()
        _park_aerial_vehicle_at(pm, 3, 2)
        ok1, _ = pm.request_vehicle_exit(3)
        ok2, msg2 = pm.request_vehicle_exit(3)
        self.assertTrue(ok1)
        self.assertFalse(ok2)
        self.assertIn("already exiting", msg2.lower())
        self.assertEqual(pm.exit_queue_manager.queue_order.count(3), 1)

    def test_exit_05_cancel_exit_request_restores_cleanly(self) -> None:
        pm = ParkingManager.from_aerial_facility()
        s1 = _park_aerial_vehicle_at(pm, 1, 0)
        s2 = _park_aerial_vehicle_at(pm, 2, 1)
        pm.request_vehicle_exit(1)
        pm.request_vehicle_exit(2)
        # V02 is still staged in bay at t=0 -> cancel returns to PARKED cleanly
        ok_c, _ = pm.cancel_vehicle_exit(2)
        self.assertTrue(ok_c)
        self.assertEqual(pm.vehicles[2].state, "parked")
        self.assertFalse(pm.exit_queue_manager.is_enqueued(2))
        self.assertEqual(pm._slot_lookup[s2].vehicle_id, 2)
        self.assertEqual(pm._slot_lookup[s1].vehicle_id, 1)

    def test_exit_06_selecting_already_exiting_vehicle_in_ui_preserves_queue(self) -> None:
        sim = AerialParkingSimulator(use_webcam=False, headless=False)

        pm = sim.manager
        _park_aerial_vehicle_at(pm, 1, 0)
        _park_aerial_vehicle_at(pm, 2, 1)
        _park_aerial_vehicle_at(pm, 3, 7)
        sim.render()

        # Clicking V03 on map selects V03 WITHOUT exiting it!
        hbox3 = sim._vehicle_map_hitboxes[3]
        sim.handle_click(hbox3.center)
        self.assertEqual(sim.selected_vehicle_id, 3)
        self.assertEqual(pm.vehicles[3].state, "parked")

        # Explicit click on row EXIT button exits ONLY V03
        sim.render()
        sim.handle_click(sim._vehicle_exit_hitboxes[3].center)
        self.assertEqual(pm.vehicles[3].state, "exiting")
        self.assertEqual(pm.vehicles[1].state, "parked")
        self.assertEqual(pm.vehicles[2].state, "parked")

        # Calling request_vehicle_exit again for already exiting V03 rejects cleanly
        ok_dup, _ = pm.request_vehicle_exit(3)
        self.assertFalse(ok_dup)

    def test_exit_07_selecting_already_departed_vehicle_reports_departed(self) -> None:
        pm = ParkingManager.from_aerial_facility()
        _park_aerial_vehicle_at(pm, 3, -1)
        pm.request_vehicle_exit(3)
        for _ in range(500):
            pm.update_vehicles(0.05)
            if 3 not in pm.vehicles:
                break
        self.assertNotIn(3, pm.vehicles)
        ok_after, msg_after = pm.request_vehicle_exit(3)
        self.assertFalse(ok_after)
        self.assertIn("departed", msg_after.lower())

    def test_exit_08_slot_release_never_touches_static_or_other_slots(self) -> None:
        pm = ParkingManager.from_aerial_facility()
        static_occ = {s.slot_id for s in pm.slots if s.static_status == "occupied"}
        s1 = _park_aerial_vehicle_at(pm, 1, 0)
        s3 = _park_aerial_vehicle_at(pm, 3, -1)

        pm.request_vehicle_exit(3)
        for _ in range(500):
            pm.update_vehicles(0.05)
            if 3 not in pm.vehicles:
                break

        self.assertEqual(pm._slot_lookup[s3].status, "available")
        self.assertIsNone(pm._slot_lookup[s3].vehicle_id)
        self.assertEqual(pm._slot_lookup[s1].status, "occupied")
        self.assertEqual(pm._slot_lookup[s1].vehicle_id, 1)
        for st_id in static_occ:
            self.assertEqual(pm._slot_lookup[st_id].status, "occupied")
            self.assertEqual(pm._slot_lookup[st_id].occupancy_origin, "STATIC_PHOTO")
        ok_cons, issues = pm.validate_state_consistency()
        self.assertTrue(ok_cons, msg=str(issues))

    def test_exit_09_cv_departure_and_manual_exit_sync(self) -> None:
        pm = ParkingManager.from_aerial_facility()
        s3 = _park_aerial_vehicle_at(pm, 3, 2)
        s4 = _park_aerial_vehicle_at(pm, 4, 3)

        # CV confirms physical departure of V03 while V04 stays or exits manually
        ok_cv, _ = pm.confirm_cv_vehicle_exit(3, reached_exit_region=False)
        self.assertTrue(ok_cv)
        self.assertTrue(pm.exit_queue_manager.is_enqueued(3))
        # Second CV arrival at EXIT clears V03 cleanly once (never duplicate)
        ok_fin, _ = pm.confirm_cv_vehicle_exit(3, reached_exit_region=True)
        self.assertTrue(ok_fin)
        self.assertEqual(pm.metrics.total_vehicles_served, 1)
        self.assertFalse(pm.exit_queue_manager.is_enqueued(3))
        self.assertEqual(pm._slot_lookup[s3].status, "available")
        self.assertEqual(pm._slot_lookup[s4].vehicle_id, 4)

    # =========================================================================
    # SECTION 21: VISUAL DEMONSTRATIONS A, B, AND D
    # =========================================================================

    def test_visual_demonstrations_a_b_d_screenshots(self) -> None:
        config.EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

        # Demo A: Route Debug Graph Overlay showing alternative paths & shortest-distance selection
        sim_a = AerialParkingSimulator(use_webcam=False, headless=False)
        sim_a.manager.set_routing_mode(ROUTING_MODE_SHORTEST)
        sim_a.show_route_debug = True
        sim_a.manager.register_vehicle(7, source="CAM")
        sim_a.selected_vehicle_id = 7
        for _ in range(25):
            sim_a.step(0.05)
        sim_a.render()
        pygame.image.save(
            sim_a.screen, str(config.EVALUATION_DIR / "demo_a_shortest_vs_alternative.png")
        )

        # Demo B: Individual V03 Selection & Exit via VEHICLE MANAGEMENT while V01, V02, V04 stay parked
        sim_b = AerialParkingSimulator(use_webcam=False, headless=False)
        _park_aerial_vehicle_at(sim_b.manager, 1, 0)
        _park_aerial_vehicle_at(sim_b.manager, 2, 1)
        _park_aerial_vehicle_at(sim_b.manager, 3, -2)
        _park_aerial_vehicle_at(sim_b.manager, 4, -1)
        sim_b.render()
        sim_b.handle_click(sim_b._vehicle_map_hitboxes[3].center)
        sim_b.render()
        sim_b.handle_click(sim_b._btns["confirm_sel_exit"].center)
        for _ in range(45):
            sim_b.step(0.05)
        sim_b.render()
        pygame.image.save(
            sim_b.screen, str(config.EVALUATION_DIR / "demo_b_individual_v03_selected_and_exiting.png")
        )

        # Demo D: Blocked road segment detected & dynamically replanned via Upper perimeter
        sim_d = AerialParkingSimulator(use_webcam=False, headless=False)
        sim_d.show_route_debug = True
        a12_idx = next(
            i for i, s in enumerate([sl for sl in sim_d.manager.slots if sl.status == "available"])
            if s.slot_id == "A12"
        )
        _park_aerial_vehicle_at(sim_d.manager, 5, a12_idx)
        sim_d.manager.request_vehicle_exit(5)
        sim_d.selected_vehicle_id = 5
        for _ in range(15):
            sim_d.step(0.05)
        sim_d.manager.toggle_road_blockage("Lower-East")
        for _ in range(25):
            sim_d.step(0.05)
        sim_d.render()
        pygame.image.save(
            sim_d.screen, str(config.EVALUATION_DIR / "demo_d_dynamic_rerouting_blocked_road.png")
        )

        for fname in (
            "demo_a_shortest_vs_alternative.png",
            "demo_b_individual_v03_selected_and_exiting.png",
            "demo_d_dynamic_rerouting_blocked_road.png",
        ):
            self.assertTrue((config.EVALUATION_DIR / fname).exists())


if __name__ == "__main__":
    unittest.main()
