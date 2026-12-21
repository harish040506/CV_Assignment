"""
Parking & Traffic Algorithm Benchmarking and Chart Generation Module.

Runs reproducible, identical-condition simulations comparing:
  - Baseline Approach: Nearest slot + unweighted shortest path
  - Intelligent Approach: 5-factor weighted cost + congestion-aware routing & rerouting

Evaluates all 6 traffic scenarios, exports JSON & CSV reports, and renders
comparison and time-series PNG charts using OpenCV + NumPy (no extra libraries).
"""

import csv
from datetime import datetime
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.cv_evaluation import run_full_evaluation
from src.parking_manager import (
    ALL_SCENARIOS,
    ParkingManager,
    SCENARIO_BLOCKAGE,
    SCENARIO_ENTRANCE_CONG,
    SCENARIO_EXIT_CONG,
    SCENARIO_NEARLY_FULL,
    SCENARIO_NORMAL,
    SCENARIO_PEAK,
)


def _run_scenario_trial(
    scenario_name: str,
    allocation_mode: str,
    duration_s: float = 36.0,
    dt: float = 0.05,
    trial_idx: int = 0,
    seed: int = 2026,
    use_aerial_facility: bool = False,
) -> Dict[str, object]:
    """Run one reproducible seeded simulation trial under identical Baseline vs Intelligent arrivals."""
    pm = (
        ParkingManager.from_aerial_facility(allocation_mode=allocation_mode)
        if use_aerial_facility
        else ParkingManager(allocation_mode=allocation_mode)
    )
    rng = np.random.default_rng(seed + trial_idx * 97)
    id_base = 201 if use_aerial_facility else 101

    def j_arr(base_t: float) -> float:
        if trial_idx == 0:
            return round(base_t, 2)
        return round(max(0.1, base_t + float(rng.uniform(-0.22, 0.22))), 2)

    def j_stay(base_stay: float) -> float:
        if trial_idx == 0:
            return round(base_stay, 2)
        return round(max(3.0, base_stay + float(rng.uniform(-0.6, 0.6))), 2)

    # Reproducible arrival schedule of (arrival_time_s, vehicle_id, stay_duration_s)
    if scenario_name == SCENARIO_PEAK:
        schedule = sorted((j_arr(0.4 + i * 1.1), id_base + i, j_stay(5.5)) for i in range(14))
    elif scenario_name == SCENARIO_ENTRANCE_CONG:
        schedule = sorted([
            (j_arr(0.2), id_base, j_stay(6.0)),
            (j_arr(0.3), id_base + 1, j_stay(6.0)),
            (j_arr(0.4), id_base + 2, j_stay(6.0)),
            (j_arr(0.5), id_base + 3, j_stay(6.0)),
            (j_arr(2.0), id_base + 4, j_stay(6.0)),
            (j_arr(3.5), id_base + 5, j_stay(6.0)),
        ])
    elif scenario_name == SCENARIO_EXIT_CONG:
        schedule = sorted((j_arr(0.3 + i * 0.7), id_base + i, j_stay(4.5)) for i in range(8))
    elif scenario_name == SCENARIO_BLOCKAGE:
        schedule = sorted((j_arr(0.4 + i * 1.4), id_base + i, j_stay(6.0)) for i in range(8))
    elif scenario_name == SCENARIO_NEARLY_FULL:
        pm.set_scenario(SCENARIO_NEARLY_FULL, spawn_if_empty=False)
        schedule = sorted((j_arr(0.5 + i * 2.5), 301 + i, j_stay(6.0)) for i in range(6))
    else:  # Normal
        schedule = sorted((j_arr(0.5 + i * 2.4), id_base + i, j_stay(6.5)) for i in range(8))

    # Avoid pre-blocking Road Blockage at t=0 so vehicles traverse road before closure
    if scenario_name == SCENARIO_BLOCKAGE:
        pm.scenario = SCENARIO_BLOCKAGE
    elif scenario_name not in (SCENARIO_NEARLY_FULL, SCENARIO_ENTRANCE_CONG):
        pm.set_scenario(scenario_name, spawn_if_empty=False)
    pm.auto_traffic_enabled = False

    block_seg = "Lower-West" if use_aerial_facility else "West-Lower"
    block_trigger_t = 1.8 if trial_idx == 0 else round(1.6 + float(rng.uniform(0.0, 0.5)), 2)
    steps = int(round(duration_s / dt))
    sched_idx = 0
    block_triggered = False

    for step in range(steps):
        sim_t = step * dt
        while sched_idx < len(schedule) and schedule[sched_idx][0] <= sim_t:
            _, vid, stay_s = schedule[sched_idx]
            pm.register_vehicle(vid, source="SIM", auto_stay_duration_s=stay_s)
            sched_idx += 1

        if scenario_name == SCENARIO_EXIT_CONG and abs(sim_t - 9.5) < dt * 0.6:
            pm.set_scenario(SCENARIO_EXIT_CONG, spawn_if_empty=False)

        if scenario_name == SCENARIO_BLOCKAGE and not block_triggered and sim_t >= block_trigger_t:
            block_triggered = True
            pm.planner.block_segment(block_seg)
            if allocation_mode == "intelligent":
                pm.reroute_affected_vehicles()

        for vid in list(pm.registration_order):
            v = pm.vehicles.get(vid)
            if v is not None and v.state == "parked" and v.auto_stay_duration_s is not None:
                if v.parked_elapsed_s >= v.auto_stay_duration_s:
                    pm.request_vehicle_exit(vid)

        pm.update_vehicles(dt)

    summary = pm.metrics.to_summary_dict()
    all_waits = list(pm.metrics.waiting_times_s) + [v.waiting_time_s for v in pm.vehicles.values()]
    all_waits += [max(0.0, pm.metrics.sim_elapsed_s - q[3]) for q in pm.entrance_queue]
    summary["uncensored_avg_waiting_time_s"] = round(
        sum(all_waits) / len(all_waits) if all_waits else 0.0, 2
    )
    summary["final_occupancy_pct"] = round(pm.occupancy_pct, 2)
    summary["time_series_s"] = list(pm.metrics.time_series_s)
    summary["occupancy_series_pct"] = list(pm.metrics.occupancy_series_pct)
    summary["congestion_series_pct"] = list(pm.metrics.congestion_series_pct)
    return summary


def _aggregate_trials(trials: List[Dict[str, object]]) -> Dict[str, object]:
    """Compute mean +/- std summary statistics across repeated trials."""
    rep = dict(trials[0])
    for key in (
        "total_allocated",
        "total_vehicles_served",
        "reroute_count",
        "avg_travel_distance_px",
        "avg_route_cost",
        "avg_travel_time_s",
        "avg_waiting_time_s",
        "uncensored_avg_waiting_time_s",
        "avg_congestion_pct",
        "throughput_per_min",
    ):
        vals = [float(t[key]) for t in trials]
        rep[key] = round(float(np.mean(vals)), 2)
        rep[f"{key}_std"] = round(float(np.std(vals)), 2)
    rep["num_trials"] = len(trials)
    return rep


def _draw_grouped_bar_chart(
    out_path: Path,
    title: str,
    y_label: str,
    labels: Sequence[str],
    baseline_vals: Sequence[float],
    intelligent_vals: Sequence[float],
) -> Path:
    """Render a clean grouped bar chart (Baseline vs Intelligent) using OpenCV."""
    w, h = 920, 480
    canvas = np.full((h, w, 3), (15, 23, 42), dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 80, 35, 68, 95
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    cv2.putText(canvas, title, (pad_l, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (241, 245, 249), 2, cv2.LINE_AA)
    cv2.putText(canvas, y_label, (14, pad_t + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (148, 163, 184), 1, cv2.LINE_AA)

    # Legend
    cv2.rectangle(canvas, (w - 300, 18), (w - 284, 34), (245, 158, 11), -1)
    cv2.putText(canvas, "Baseline", (w - 278, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (241, 245, 249), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (w - 175, 18), (w - 159, 34), (56, 189, 248), -1)
    cv2.putText(canvas, "Intelligent", (w - 153, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (241, 245, 249), 1, cv2.LINE_AA)

    max_val = max([1e-3, *baseline_vals, *intelligent_vals]) * 1.18
    for i in range(5):
        gy = pad_t + int(ph * i / 4.0)
        cv2.line(canvas, (pad_l, gy), (pad_l + pw, gy), (38, 52, 77), 1)
        tick_val = max_val * (1.0 - i / 4.0)
        cv2.putText(canvas, f"{tick_val:.1f}", (16, gy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (148, 163, 184), 1, cv2.LINE_AA)

    cv2.line(canvas, (pad_l, pad_t), (pad_l, pad_t + ph), (100, 116, 139), 2)
    cv2.line(canvas, (pad_l, pad_t + ph), (pad_l + pw, pad_t + ph), (100, 116, 139), 2)

    n = max(1, len(labels))
    group_w = pw / n
    bar_w = max(14, int(group_w * 0.28))

    for i, (lbl, bv, iv) in enumerate(zip(labels, baseline_vals, intelligent_vals)):
        gx = int(pad_l + i * group_w + group_w * 0.5)
        bh = int((bv / max_val) * ph)
        ih = int((iv / max_val) * ph)

        b_rect = (gx - bar_w - 3, pad_t + ph - bh, gx - 3, pad_t + ph)
        i_rect = (gx + 3, pad_t + ph - ih, gx + 3 + bar_w, pad_t + ph)
        cv2.rectangle(canvas, (b_rect[0], b_rect[1]), (b_rect[2], b_rect[3]), (11, 158, 245), -1)  # BGR amber
        cv2.rectangle(canvas, (i_rect[0], i_rect[1]), (i_rect[2], i_rect[3]), (248, 189, 56), -1)  # BGR cyan

        cv2.putText(canvas, f"{bv:.1f}", (b_rect[0], max(pad_t + 12, b_rect[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 220, 220), 1)
        cv2.putText(canvas, f"{iv:.1f}", (i_rect[0], max(pad_t + 12, i_rect[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 240, 255), 1)

        short_lbl = lbl.replace(" Congestion", " C.").replace("Road Blockage", "Blockage")
        cv2.putText(canvas, short_lbl, (gx - 42, pad_t + ph + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 215, 230), 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path


def _draw_timeseries_chart(
    out_path: Path,
    title: str,
    times: Sequence[float],
    series_a: Sequence[float],
    series_b: Sequence[float],
    label_a: str,
    label_b: str,
) -> Path:
    w, h = 920, 440
    canvas = np.full((h, w, 3), (15, 23, 42), dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 75, 35, 65, 65
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    cv2.putText(canvas, title, (pad_l, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (241, 245, 249), 2, cv2.LINE_AA)
    cv2.line(canvas, (w - 310, 26), (w - 285, 26), (94, 197, 34), 3)
    cv2.putText(canvas, label_a, (w - 278, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (241, 245, 249), 1)
    cv2.line(canvas, (w - 170, 26), (w - 145, 26), (11, 158, 245), 3)
    cv2.putText(canvas, label_b, (w - 138, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (241, 245, 249), 1)

    for i in range(5):
        gy = pad_t + int(ph * i / 4.0)
        cv2.line(canvas, (pad_l, gy), (pad_l + pw, gy), (38, 52, 77), 1)
        cv2.putText(canvas, f"{100 - i*25}%", (20, gy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (148, 163, 184), 1)

    cv2.line(canvas, (pad_l, pad_t), (pad_l, pad_t + ph), (100, 116, 139), 2)
    cv2.line(canvas, (pad_l, pad_t + ph), (pad_l + pw, pad_t + ph), (100, 116, 139), 2)

    if len(times) >= 2:
        max_t = max(1e-3, max(times))
        pts_a = np.array(
            [[pad_l + int((t / max_t) * pw), pad_t + ph - int((min(100.0, v) / 100.0) * ph)] for t, v in zip(times, series_a)],
            dtype=np.int32,
        )
        pts_b = np.array(
            [[pad_l + int((t / max_t) * pw), pad_t + ph - int((min(100.0, v) / 100.0) * ph)] for t, v in zip(times, series_b)],
            dtype=np.int32,
        )
        cv2.polylines(canvas, [pts_a], False, (94, 197, 34), 2, cv2.LINE_AA)
        cv2.polylines(canvas, [pts_b], False, (11, 158, 245), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Time (0 to {max_t:.0f}s)", (pad_l + pw // 2 - 45, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (148, 163, 184), 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path


def run_benchmark_suite(
    output_dir: Path = config.EVALUATION_DIR,
    charts_dir: Path = config.CHARTS_DIR,
    n_trials: int = 5,
) -> Dict[str, object]:
    """Run Baseline vs Intelligent benchmarks (multi-trial mean +/- std) & export charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    results_by_scenario: Dict[str, Dict[str, object]] = {}
    csv_rows: List[Tuple] = []

    for sc in ALL_SCENARIOS:
        base_trials = [
            _run_scenario_trial(sc, allocation_mode="baseline", trial_idx=t)
            for t in range(max(1, n_trials))
        ]
        intel_trials = [
            _run_scenario_trial(sc, allocation_mode="intelligent", trial_idx=t)
            for t in range(max(1, n_trials))
        ]
        base_res = _aggregate_trials(base_trials)
        intel_res = _aggregate_trials(intel_trials)
        results_by_scenario[sc] = {"baseline": base_res, "intelligent": intel_res}

        for mode_name, r in [("baseline", base_res), ("intelligent", intel_res)]:
            csv_rows.append((
                sc,
                mode_name,
                r["num_trials"],
                r["total_allocated"],
                r["total_vehicles_served"],
                r["avg_travel_distance_px"],
                r["avg_travel_distance_px_std"],
                r["avg_travel_time_s"],
                r["avg_waiting_time_s"],
                r["avg_waiting_time_s_std"],
                r["uncensored_avg_waiting_time_s"],
                r["avg_congestion_pct"],
                r["avg_congestion_pct_std"],
                r["avg_route_cost"],
                r["throughput_per_min"],
                r["reroute_count"],
            ))

    # Write JSON & CSV reports
    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "trials_per_scenario": max(1, n_trials),
        "scenarios": results_by_scenario,
    }
    json_path = output_dir / "benchmark_comparison.json"
    csv_path = output_dir / "benchmark_comparison.csv"
    ts_csv_path = output_dir / "scenario_timeseries.csv"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "scenario", "mode", "trials", "allocated", "served", "avg_distance_px",
            "distance_std_px", "avg_travel_time_s", "avg_waiting_time_s",
            "wait_std_s", "uncensored_wait_s", "avg_congestion_pct",
            "congestion_std_pct", "avg_route_cost", "throughput_per_min", "reroutes",
        ])
        w.writerows(csv_rows)

    peak_intel = results_by_scenario[SCENARIO_PEAK]["intelligent"]
    with ts_csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["time_s", "occupancy_pct", "congestion_pct"])
        for t, o, c in zip(
            peak_intel["time_series_s"],
            peak_intel["occupancy_series_pct"],
            peak_intel["congestion_series_pct"],
        ):
            w.writerow([t, o, c])

    # Generate comparison charts from actual measurements
    labels = list(ALL_SCENARIOS)
    c1 = _draw_grouped_bar_chart(
        charts_dir / "waiting_time_comparison.png",
        "Average Waiting Time: Baseline vs Intelligent",
        "Wait (s)",
        labels,
        [results_by_scenario[s]["baseline"]["avg_waiting_time_s"] for s in labels],
        [results_by_scenario[s]["intelligent"]["avg_waiting_time_s"] for s in labels],
    )
    c2 = _draw_grouped_bar_chart(
        charts_dir / "travel_distance_comparison.png",
        "Average Travel Distance: Baseline vs Intelligent",
        "Dist (px)",
        labels,
        [results_by_scenario[s]["baseline"]["avg_travel_distance_px"] for s in labels],
        [results_by_scenario[s]["intelligent"]["avg_travel_distance_px"] for s in labels],
    )
    c3 = _draw_grouped_bar_chart(
        charts_dir / "congestion_comparison.png",
        "Average Traffic Congestion: Baseline vs Intelligent",
        "Cong (%)",
        labels,
        [results_by_scenario[s]["baseline"]["avg_congestion_pct"] for s in labels],
        [results_by_scenario[s]["intelligent"]["avg_congestion_pct"] for s in labels],
    )
    c4 = _draw_timeseries_chart(
        charts_dir / "peak_timeseries_density_occupancy.png",
        "Peak-Hour Traffic Density & Parking Occupancy Over Time (Intelligent)",
        peak_intel["time_series_s"],
        peak_intel["occupancy_series_pct"],
        peak_intel["congestion_series_pct"],
        "Occupancy %",
        "Congestion %",
    )

    # Also run CV evaluation and export CV performance chart
    cv_rep = run_full_evaluation(output_dir=output_dir)
    stages = cv_rep["pipeline_performance"]["stages_ms"]
    c5 = _draw_grouped_bar_chart(
        charts_dir / "cv_stage_latency.png",
        "Computer Vision Pipeline Stage Latencies (1280x720)",
        "Time (ms)",
        ["Preproc", "Detect", "Pose", "Motion", "Track", "Occ"],
        [0.0] * 6,
        [
            stages["preprocess_ms"],
            stages["aruco_detect_ms"],
            stages["pose_estimation_ms"],
            stages["motion_analysis_ms"],
            stages["tracking_ms"],
            stages["occupancy_ms"],
        ],
    )

    print("\n" + "=" * 86)
    print(f"  PARKING & TRAFFIC BENCHMARK SUMMARY (N={max(1, n_trials)} TRIALS MEAN +/- STD)")
    print("=" * 86)
    for sc in labels:
        b = results_by_scenario[sc]["baseline"]
        i = results_by_scenario[sc]["intelligent"]
        print(
            f"  {sc:<19} | Base Wait:{b['avg_waiting_time_s']:>4.2f}+-{b['avg_waiting_time_s_std']:<4.2f}s Cong:{b['avg_congestion_pct']:>4.1f}% Srv:{b['total_vehicles_served']:>4.1f} "
            f"| Intel Wait:{i['avg_waiting_time_s']:>4.2f}+-{i['avg_waiting_time_s_std']:<4.2f}s Cong:{i['avg_congestion_pct']:>4.1f}% Srv:{i['total_vehicles_served']:>4.1f} Rr:{i['reroute_count']:.1f}"
        )
    print("-" * 86)
    print(f"  Reports : {json_path}, {csv_path}, {ts_csv_path}")
    print(f"  Charts  : {c1.name}, {c2.name}, {c3.name}, {c4.name}, {c5.name} in {charts_dir}")
    print("=" * 72)

    return report


def run_aerial_benchmark_suite(
    output_dir: Path = config.EVALUATION_DIR,
    charts_dir: Path = config.CHARTS_DIR,
    n_trials: int = 3,
) -> Dict[str, object]:
    """Run Baseline vs Intelligent traffic benchmark on the Mode 2 Aerial Facility layout."""
    output_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)
    if not config.PARKING_LAYOUT_FILE.exists() or not config.ROAD_NETWORK_FILE.exists():
        return {"available": False, "reason": "Aerial facility JSONs missing."}

    results_by_sc: Dict[str, Dict[str, object]] = {}
    rows: List[Tuple] = []
    for sc in ALL_SCENARIOS:
        b_trials = [_run_scenario_trial(sc, "baseline", trial_idx=t, use_aerial_facility=True) for t in range(max(1, n_trials))]
        i_trials = [_run_scenario_trial(sc, "intelligent", trial_idx=t, use_aerial_facility=True) for t in range(max(1, n_trials))]
        b_res = _aggregate_trials(b_trials)
        i_res = _aggregate_trials(i_trials)
        results_by_sc[sc] = {"baseline": b_res, "intelligent": i_res}
        for mode_name, r in [("baseline", b_res), ("intelligent", i_res)]:
            rows.append((
                sc, mode_name, r["num_trials"], r["total_allocated"], r["total_vehicles_served"],
                r["avg_travel_distance_px"], r["avg_waiting_time_s"], r["uncensored_avg_waiting_time_s"],
                r["avg_congestion_pct"], r["avg_route_cost"], r["throughput_per_min"], r["reroute_count"],
            ))

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "facility_mode": "aerial_extracted_aoi",
        "trials_per_scenario": max(1, n_trials),
        "scenarios": results_by_sc,
    }
    json_p = output_dir / "aerial_benchmark_comparison.json"
    csv_p = output_dir / "aerial_benchmark_comparison.csv"
    json_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with csv_p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "scenario", "mode", "trials", "allocated", "served", "avg_distance_px",
            "avg_waiting_time_s", "uncensored_wait_s", "avg_congestion_pct",
            "avg_route_cost", "throughput_per_min", "reroutes",
        ])
        w.writerows(rows)

    labels = list(ALL_SCENARIOS)
    _draw_grouped_bar_chart(
        charts_dir / "aerial_waiting_time_comparison.png",
        "Aerial Digital Twin Waiting Time: Baseline vs Intelligent",
        "Wait (s)",
        labels,
        [results_by_sc[s]["baseline"]["uncensored_avg_waiting_time_s"] for s in labels],
        [results_by_sc[s]["intelligent"]["uncensored_avg_waiting_time_s"] for s in labels],
    )
    _draw_grouped_bar_chart(
        charts_dir / "aerial_congestion_comparison.png",
        "Aerial Digital Twin Congestion: Baseline vs Intelligent",
        "Cong (%)",
        labels,
        [results_by_sc[s]["baseline"]["avg_congestion_pct"] for s in labels],
        [results_by_sc[s]["intelligent"]["avg_congestion_pct"] for s in labels],
    )

    print("\n" + "=" * 86)
    print(f"  AERIAL DIGITAL TWIN BENCHMARK SUMMARY (N={max(1, n_trials)} TRIALS MEAN +/- STD)")
    print("=" * 86)
    for sc in labels:
        b = results_by_sc[sc]["baseline"]
        i = results_by_sc[sc]["intelligent"]
        print(
            f"  {sc:<19} | Base UncensWait:{b['uncensored_avg_waiting_time_s']:>5.2f}s Cong:{b['avg_congestion_pct']:>4.1f}% "
            f"| Intel UncensWait:{i['uncensored_avg_waiting_time_s']:>5.2f}s Cong:{i['avg_congestion_pct']:>4.1f}% Rr:{i['reroute_count']:.1f}"
        )
    print(f"  Saved : {json_p.name}, {csv_p.name} + aerial_*.png charts")
    return report


if __name__ == "__main__":
    run_benchmark_suite()
    run_aerial_benchmark_suite()
