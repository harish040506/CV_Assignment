"""
Deterministic Exit Queue Management, Exclusive Conflict-Zone Reservation &
Deadlock-Free Multi-Vehicle Exit Validation Suite (12 Cases + 6-Car Visual Demo).
"""

import math
import os
import unittest

import cv2

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame  # noqa: E402

import config
from src.aerial_facility_simulator import AerialParkingSimulator
from src.collision_manager import _rect_obb_overlap, vehicles_overlap_obb
from src.exit_queue_manager import (
    EXIT_APPROACHING,
    EXIT_QUEUED,
    EXIT_READY,
    EXITING,
    _point_inside_any_slot,
)
from src.parking_manager import ParkingManager, Vehicle


def _park_cars_directly_in_bays(pm: ParkingManager, slot_ids: list) -> list:
    """Deterministically pre-park vehicles cleanly inside specific bays for reproducible exit tests."""
    vids = []
    for idx, sid in enumerate(slot_ids, start=1):
        slot = pm._slot_lookup[sid]
        self_vid = 10 + idx
        slot.status = "occupied"
        slot.vehicle_id = self_vid
        slot.occupancy_source = "live_cam"
        v = Vehicle(
            vehicle_id=self_vid,
            display_label=f"V{self_vid:02d}",
            source="CAM",
            assigned_slot_id=sid,
            x=slot.park_pos[0],
            y=slot.park_pos[1],
            render_x=slot.park_pos[0],
            render_y=slot.park_pos[1],
            angle_deg=slot.orientation_deg,
            display_angle_deg=slot.orientation_deg,
            state="parked",
            color=(56 + (idx * 27) % 190, 140 + (idx * 41) % 110, 240 - (idx * 23) % 150),
        )
        pm.vehicles[self_vid] = v
        pm.registration_order.append(self_vid)
        vids.append(self_vid)
    pm._recompute_traffic_loads()
    return vids


def _assert_zero_collisions_and_unique_zone(
    test: unittest.TestCase,
    pm: ParkingManager,
    tick: int,
) -> None:
    cm = pm.collision_manager
    eqm = pm.exit_queue_manager
    active = [v for v in pm.vehicles.values() if v.state != "parked" and not v.exit_holding_in_bay]

    # Exclusive Exit Conflict Zone invariant: at most 1 non-bay exiting vehicle inside zone
    in_zone_vids = [
        v.vehicle_id
        for v in active
        if v.state == "exiting" and eqm.is_inside_conflict_zone(v.x, v.y)
    ]
    if len(in_zone_vids) > 1:
        test.fail(f"Multiple vehicles inside exclusive Exit Conflict Zone at tick={tick}: {in_zone_vids}")

    # Unique queue positions invariant
    q_positions = [eqm.entries[vid].queue_position for vid in eqm.queue_order]
    test.assertEqual(len(q_positions), len(set(q_positions)), f"Duplicate queue positions at tick={tick}")

    # OBB non-overlap between active vehicles
    for i in range(len(active)):
        for j in range(i + 1, len(active)):
            test.assertFalse(
                vehicles_overlap_obb(
                    active[i].render_x,
                    active[i].render_y,
                    active[i].display_angle_deg,
                    active[j].render_x,
                    active[j].render_y,
                    active[j].display_angle_deg,
                    vehicle_length_px=cm.vehicle_length_px,
                    vehicle_width_px=cm.vehicle_width_px,
                ),
                f"Vehicle OBB overlap at tick={tick}: V{active[i].vehicle_id} vs V{active[j].vehicle_id}",
            )

    # Zero static CAR bay obstacle collisions
    for v in active:
        for obs_id, ox, oy, o_ang, o_len, o_wid in cm.static_obstacles:
            test.assertFalse(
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
                f"Static CAR collision ({obs_id}) by V{v.vehicle_id} at tick={tick}",
            )


class TestExitQueueTrafficManagement(unittest.TestCase):
    def test_01_queue_geometry_and_single_vehicle_exit(self) -> None:
        pm = ParkingManager.from_aerial_facility()
        eqm = pm.exit_queue_manager
        self.assertGreaterEqual(len(eqm.queue_slots), 2)
        # Verify geometry-derived holding positions never intersect any parking bay & maintain spacing
        for i, q1 in enumerate(eqm.queue_slots):
            self.assertFalse(_point_inside_any_slot(q1.anchor_pos, pm.slots, margin_px=2.0))
            for q2 in eqm.queue_slots[i + 1 :]:
                self.assertGreaterEqual(
                    math.hypot(q1.anchor_pos[0] - q2.anchor_pos[0], q1.anchor_pos[1] - q2.anchor_pos[1]),
                    eqm.slot_spacing_px * 0.85,
                )

        avail = [s.slot_id for s in pm.slots if s.status == "available"]
        vids = _park_cars_directly_in_bays(pm, [avail[0]])
        ok, _ = pm.request_vehicle_exit(vids[0])
        self.assertTrue(ok)
        self.assertEqual(eqm.reserved_vehicle_id, vids[0])
        self.assertEqual(pm.vehicles[vids[0]].exit_queue_state, EXITING)

        for tick in range(500):
            pm.update_vehicles(0.05)
            _assert_zero_collisions_and_unique_zone(self, pm, tick)
            if vids[0] not in pm.vehicles:
                break
        self.assertNotIn(vids[0], pm.vehicles)
        self.assertIsNone(eqm.reserved_vehicle_id)
        self.assertEqual(pm.metrics.total_vehicles_served, 1)

    def test_02_two_simultaneous_exits(self) -> None:
        pm = ParkingManager.from_aerial_facility()
        avail = [s.slot_id for s in pm.slots if s.status == "available"]
        vids = _park_cars_directly_in_bays(pm, [avail[0], avail[-1]])
        for vid in vids:
            self.assertTrue(pm.request_vehicle_exit(vid)[0])

        for tick in range(700):
            pm.update_vehicles(0.05)
            _assert_zero_collisions_and_unique_zone(self, pm, tick)
            if pm.metrics.total_vehicles_served == 2:
                break
        self.assertEqual(pm.metrics.total_vehicles_served, 2)
        self.assertEqual(pm.exit_queue_len, 0)

    def test_03_four_simultaneous_exits(self) -> None:
        pm = ParkingManager.from_aerial_facility()
        avail = [s.slot_id for s in pm.slots if s.status == "available"]
        chosen = [avail[0], avail[2], avail[-3], avail[-1]]
        vids = _park_cars_directly_in_bays(pm, chosen)
        for vid in vids:
            self.assertTrue(pm.request_vehicle_exit(vid)[0])

        for tick in range(1000):
            pm.update_vehicles(0.05)
            _assert_zero_collisions_and_unique_zone(self, pm, tick)
            if pm.metrics.total_vehicles_served == 4:
                break
        self.assertEqual(pm.metrics.total_vehicles_served, 4)
        self.assertEqual(pm.exit_queue_len, 0)

    def test_04_six_simultaneous_aerial_exits_and_visual_demo(self) -> None:
        sim = AerialParkingSimulator(use_webcam=False, headless=False)
        pm = sim.manager
        avail = [s.slot_id for s in pm.slots if s.status == "available"]
        self.assertGreaterEqual(len(avail), 6)
        # Pick 6 spread bays across both rows
        chosen = avail[:2] + avail[-4:]
        vids = _park_cars_directly_in_bays(pm, chosen)

        for vid in vids:
            ok, _ = pm.request_vehicle_exit(vid)
            self.assertTrue(ok)

        self.assertEqual(pm.exit_queue_len, 6)
        out_dir = config.EVALUATION_DIR
        out_dir.mkdir(parents=True, exist_ok=True)

        sim.render()
        pygame.image.save(sim.screen, str(out_dir / "demo_exit_6cars_queued.png"))

        saved_mid = False
        try:
            for tick in range(1400):
                sim.step(0.04)
                _assert_zero_collisions_and_unique_zone(self, pm, tick)

                if not saved_mid and pm.metrics.total_vehicles_served >= 2 and pm.exit_queue_len >= 2:
                    sim.render()
                    pygame.image.save(sim.screen, str(out_dir / "demo_exit_6cars_progression.png"))
                    saved_mid = True

                if pm.metrics.total_vehicles_served == 6 and pm.exit_queue_len == 0:
                    sim.render()
                    pygame.image.save(sim.screen, str(out_dir / "demo_exit_6cars_completed.png"))
                    break

            self.assertEqual(pm.metrics.total_vehicles_served, 6)
            self.assertEqual(pm.exit_queue_len, 0)
            self.assertIsNone(pm.exit_queue_manager.reserved_vehicle_id)
            for sid in chosen:
                self.assertEqual(pm._slot_lookup[sid].status, "available")
            self.assertTrue(saved_mid)
            self.assertTrue((out_dir / "demo_exit_6cars_completed.png").exists())
        finally:
            pygame.quit()

    def test_05_multi_branch_upper_lower_approaches(self) -> None:
        pm = ParkingManager.from_aerial_facility()
        # Pick 1 upper-left, 1 upper-right, 1 lower-left, 1 lower-right bay explicitly
        row0 = [s.slot_id for s in pm.slots if s.status == "available" and s.row == 0]
        row1 = [s.slot_id for s in pm.slots if s.status == "available" and s.row == 1]
        chosen = [row0[0], row0[-1], row1[0], row1[-1]]
        vids = _park_cars_directly_in_bays(pm, chosen)
        for vid in vids:
            self.assertTrue(pm.request_vehicle_exit(vid)[0])

        for tick in range(1000):
            pm.update_vehicles(0.05)
            _assert_zero_collisions_and_unique_zone(self, pm, tick)
            if pm.metrics.total_vehicles_served == 4:
                break
        self.assertEqual(pm.metrics.total_vehicles_served, 4)

    def test_06_blocked_exit_approach_rerouting_and_starvation_prevention(self) -> None:
        pm = ParkingManager.from_aerial_facility()
        row0 = [s.slot_id for s in pm.slots if s.status == "available" and s.row == 0]
        row1 = [s.slot_id for s in pm.slots if s.status == "available" and s.row == 1]
        # Vehicle 1 in Row 1 (Lower-East), Vehicle 2 in Row 0 (Upper-East -> East-Link)
        vids = _park_cars_directly_in_bays(pm, [row1[0], row0[-1]])
        pm.request_vehicle_exit(vids[0])
        pm.request_vehicle_exit(vids[1])

        # Advance 15 ticks then block Lower-East so V1 must reroute cleanly via West-Link -> Upper -> East-Link!
        for tick in range(15):
            pm.update_vehicles(0.05)
        pm.toggle_road_blockage("Lower-East")

        for tick in range(1200):
            pm.update_vehicles(0.05)
            _assert_zero_collisions_and_unique_zone(self, pm, tick)
            if pm.metrics.total_vehicles_served == 2:
                break
        self.assertEqual(pm.metrics.total_vehicles_served, 2)
        self.assertGreaterEqual(pm.metrics.reroute_count, 1)

    def test_07_temporary_obstruction_recovery_without_deadlock(self) -> None:
        pm = ParkingManager.from_aerial_facility()
        row1 = [s.slot_id for s in pm.slots if s.status == "available" and s.row == 1]
        vids = _park_cars_directly_in_bays(pm, [row1[0], row1[-1]])
        # Vehicle in front is moving slowly/obstructing on aisle; trailing vehicle also exits
        blocker = Vehicle(
            vehicle_id=99,
            display_label="V99",
            source="SIM",
            assigned_slot_id=row1[1],
            x=pm.exit_pos[0] - 180.0,
            y=pm.exit_pos[1],
            render_x=pm.exit_pos[0] - 180.0,
            render_y=pm.exit_pos[1] + pm.lane_offset_px,
            angle_deg=0.0,
            display_angle_deg=0.0,
            state="moving",
            waypoints=[pm._slot_lookup[row1[1]].park_pos],
            route_nodes=[row1[1]],
        )
        pm._slot_lookup[row1[1]].status = "reserved"
        pm._slot_lookup[row1[1]].vehicle_id = 99
        pm.vehicles[99] = blocker
        pm.registration_order.append(99)

        pm.request_vehicle_exit(vids[0])
        pm.request_vehicle_exit(vids[1])
        for tick in range(1000):
            pm.update_vehicles(0.05)
            _assert_zero_collisions_and_unique_zone(self, pm, tick)
            if pm.metrics.total_vehicles_served == 2:
                break
        self.assertEqual(pm.metrics.total_vehicles_served, 2)

    def test_08_cancelled_exit_request_releases_queue_and_promotes_next(self) -> None:
        pm = ParkingManager.from_aerial_facility()
        avail = [s.slot_id for s in pm.slots if s.status == "available"]
        vids = _park_cars_directly_in_bays(pm, avail[:3])
        for vid in vids:
            pm.request_vehicle_exit(vid)

        eqm = pm.exit_queue_manager
        ordered = list(eqm.queue_order)
        self.assertEqual(eqm.reserved_vehicle_id, ordered[0])
        ok_c, _ = pm.cancel_vehicle_exit(ordered[0])
        self.assertTrue(ok_c)
        # Immediately promoted next scheduled vehicle cleanly!
        self.assertEqual(eqm.reserved_vehicle_id, ordered[1])
        self.assertNotIn(ordered[0], eqm.entries)
        self.assertEqual(pm.exit_queue_len, 2)

        for tick in range(800):
            pm.update_vehicles(0.05)
            if pm.metrics.total_vehicles_served == 2:
                break
        self.assertEqual(pm.metrics.total_vehicles_served, 2)

    def test_09_vehicle_disappearing_during_exit_prevents_reservation_leak(self) -> None:
        pm = ParkingManager.from_aerial_facility()
        avail = [s.slot_id for s in pm.slots if s.status == "available"]
        vids = _park_cars_directly_in_bays(pm, avail[:2])
        pm.request_vehicle_exit(vids[0])
        pm.request_vehicle_exit(vids[1])
        ordered = list(pm.exit_queue_manager.queue_order)
        holder_vid, next_vid = ordered[0], ordered[1]
        holder_slot = pm.vehicles[holder_vid].assigned_slot_id
        self.assertEqual(pm.exit_queue_manager.reserved_vehicle_id, holder_vid)

        # Advance a few ticks while holder holds reservation, then remove holder mid-exit
        for _ in range(10):
            pm.update_vehicles(0.05)
        self.assertTrue(pm.remove_vehicle(holder_vid))
        self.assertEqual(pm._slot_lookup[holder_slot].status, "available")
        self.assertEqual(pm.exit_queue_manager.reserved_vehicle_id, next_vid)

        for tick in range(600):
            pm.update_vehicles(0.05)
            if pm.metrics.total_vehicles_served == 1:
                break
        self.assertEqual(pm.metrics.total_vehicles_served, 1)
        self.assertIsNone(pm.exit_queue_manager.reserved_vehicle_id)

    def test_10_repeated_duplicate_exit_requests_safe(self) -> None:
        pm = ParkingManager.from_aerial_facility()
        avail = [s.slot_id for s in pm.slots if s.status == "available"]
        vids = _park_cars_directly_in_bays(pm, [avail[0]])
        ok1, _ = pm.request_vehicle_exit(vids[0])
        ok2, _ = pm.request_vehicle_exit(vids[0])
        self.assertTrue(ok1)
        self.assertFalse(ok2)
        self.assertEqual(pm.exit_queue_len, 1)

    def test_11_reservation_transfer_and_queue_renumbering(self) -> None:
        pm = ParkingManager.from_aerial_facility()
        avail = [s.slot_id for s in pm.slots if s.status == "available"]
        vids = _park_cars_directly_in_bays(pm, avail[:4])
        for vid in vids:
            pm.request_vehicle_exit(vid)
        eqm = pm.exit_queue_manager
        ordered = list(eqm.queue_order)
        self.assertEqual([eqm.entries[v].queue_position for v in ordered], [1, 2, 3, 4])

        # Remove #1 -> #2,#3,#4 renumber to 1,2,3 and #2 gets zone reservation
        eqm.release_vehicle(ordered[0], completed=True)
        pm.vehicles.pop(ordered[0], None)
        eqm.schedule(pm.vehicles, pm.planner, now_s=1.0)
        self.assertEqual(eqm.reserved_vehicle_id, ordered[1])
        self.assertEqual([eqm.entries[v].queue_position for v in ordered[1:]], [1, 2, 3])

    def test_12_classic_mode1_simultaneous_exits_and_starvation_free(self) -> None:
        pm = ParkingManager(allocation_mode="intelligent")
        vids = _park_cars_directly_in_bays(pm, ["P1", "P2", "P6", "P7", "P11", "P12"])
        for vid in vids:
            self.assertTrue(pm.request_vehicle_exit(vid)[0])

        for tick in range(900):
            pm.update_vehicles(0.05)
            _assert_zero_collisions_and_unique_zone(self, pm, tick)
            if pm.metrics.total_vehicles_served == 6:
                break
        self.assertEqual(pm.metrics.total_vehicles_served, 6)
        self.assertEqual(pm.available_count, 12)
        self.assertEqual(pm.exit_queue_len, 0)


if __name__ == "__main__":
    unittest.main()
