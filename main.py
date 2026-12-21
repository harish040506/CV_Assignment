"""
Main Application Entry Point — Integrated Dual-Mode Smart Parking & Traffic Digital Twin.

Provides a clean 5-option user menu:
  1. Classic Smart Parking Simulator
  2. Aerial Digital Twin — Automatic Mode
  3. Computer Vision Monitoring
  4. Evaluation & Performance Reports
  5. Exit

Also supports direct non-interactive automation via CLI flags:
  --run {classic-sim, aerial-sim, cv-monitor, cv-eval, benchmark, export-reports}
  --video PATH
  --no-webcam
"""

import argparse
from pathlib import Path
from typing import Callable, List, Optional

import config
from src.aerial_pipeline import launch_aerial_digital_twin_auto, resolve_video_source
from src.cv_evaluation import run_full_evaluation
from src.cv_monitor import run_cv_monitor_demo
from src.evaluation import run_aerial_benchmark_suite, run_benchmark_suite
from src.simulator import run_simulation


def _safe_run(fn: Callable[[], object], label: str = "Operation") -> None:
    """Execute a launcher operation cleanly and surface readable errors."""
    try:
        fn()
    except (RuntimeError, FileNotFoundError, ValueError, OSError) as exc:
        print(f"\n[{label.upper()} ERROR] {exc}")


def print_menu() -> None:
    """Display the polished 5-option main application menu."""
    print("\n" + "=" * 64)
    print("  SMART PARKING & TRAFFIC MANAGEMENT DIGITAL TWIN")
    print("=" * 64)
    print("  1. Classic Smart Parking Simulator")
    print("  2. Aerial Digital Twin — Automatic Mode")
    print("  3. Computer Vision Monitoring")
    print("  4. Evaluation & Performance Reports")
    print("  5. Exit")
    print("-" * 64)


def _list_exported_report_files(eval_dir: Path = config.EVALUATION_DIR) -> List[Path]:
    if not eval_dir.exists():
        return []
    files = [
        p
        for p in sorted(eval_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in {".json", ".csv", ".png"}
    ]
    return files


def export_all_reports_and_charts() -> List[Path]:
    """Generate/refresh all CV & Traffic evaluation JSON/CSV reports and PNG charts."""
    print("\n[EXPORT] Generating Full CV Evaluation reports...")
    run_full_evaluation(output_dir=config.EVALUATION_DIR)
    print("\n[EXPORT] Generating Classic & Aerial Traffic Benchmarks + Charts...")
    run_benchmark_suite(output_dir=config.EVALUATION_DIR)
    run_aerial_benchmark_suite(output_dir=config.EVALUATION_DIR)

    files = _list_exported_report_files(config.EVALUATION_DIR)
    print(f"\n[EXPORT COMPLETE] {len(files)} file(s) ready in {config.EVALUATION_DIR}:")
    for p in files:
        print(f"  - {p.relative_to(config.EVALUATION_DIR)}")
    return files


def handle_classic_simulator(
    no_webcam: bool = False,
    allow_prompt: bool = True,
    input_fn: Callable[[str], str] = input,
) -> None:
    """Launch Mode 1 Classic 12-Slot Simulator with graceful webcam fallback."""
    print("\n[CLASSIC SIMULATOR] Checking camera availability...")
    video_res = resolve_video_source(
        camera_index=config.CAMERA_INDEX,
        video_path=None,
        no_webcam=no_webcam,
        allow_prompt=allow_prompt,
        input_fn=input_fn,
    )
    if not video_res.proceed:
        print("  Classic simulator launch cancelled.")
        return
    print(f"  Mode: {video_res.mode_label}")
    run_simulation(camera_index=config.CAMERA_INDEX, use_webcam=video_res.use_webcam)


def handle_aerial_automatic(
    video_path: Optional[Path] = None,
    no_webcam: bool = False,
    allow_prompt: bool = True,
    interactive_workflow: bool = True,
    input_fn: Callable[[str], str] = input,
) -> None:
    """Run automated/interactive stages [1/8]..[8/8] and launch Aerial Digital Twin."""
    launch_aerial_digital_twin_auto(
        camera_index=config.CAMERA_INDEX,
        video_path=video_path,
        no_webcam=no_webcam,
        allow_prompt=allow_prompt,
        launch_simulator=True,
        interactive_workflow=interactive_workflow,
        input_fn=input_fn,
    )


def handle_evaluation_reports_menu(input_fn: Callable[[str], str] = input) -> None:
    """Submenu grouping CV evaluation, traffic benchmarks, and report/chart exports."""
    while True:
        print("\n" + "-" * 64)
        print("  EVALUATION & PERFORMANCE REPORTS")
        print("-" * 64)
        print("  1. Full CV Evaluation")
        print("  2. Traffic Benchmarks (Classic & Aerial)")
        print("  3. Export Reports & Charts")
        print("  4. Back to Main Menu")
        print("-" * 64)
        try:
            sub = input_fn("Select report action (1-4): ").strip()
        except (EOFError, KeyboardInterrupt):
            return

        if sub == "1":
            _safe_run(run_full_evaluation, "CV Evaluation")
        elif sub == "2":
            _safe_run(lambda: (run_benchmark_suite(), run_aerial_benchmark_suite()), "Benchmarks")
        elif sub == "3":
            _safe_run(export_all_reports_and_charts, "Export Reports")
        elif sub == "4":
            return
        else:
            print("Invalid selection. Please enter a number from 1 to 4.")


def _run_direct_command(
    cmd: str,
    video_path: Optional[Path],
    no_webcam: bool,
) -> None:
    mapping = {
        "classic-sim": lambda: handle_classic_simulator(no_webcam=no_webcam, allow_prompt=False),
        "aerial-sim": lambda: handle_aerial_automatic(
            video_path=video_path,
            no_webcam=no_webcam,
            allow_prompt=False,
            interactive_workflow=False,
        ),
        "cv-monitor": run_cv_monitor_demo,
        "cv-eval": run_full_evaluation,
        "benchmark": lambda: (run_benchmark_suite(), run_aerial_benchmark_suite()),
        "export-reports": export_all_reports_and_charts,
    }
    if cmd not in mapping:
        raise ValueError(f"Unknown --run command '{cmd}'. Valid: {', '.join(sorted(mapping))}")
    mapping[cmd]()


def main(input_fn: Callable[[str], str] = input) -> None:
    parser = argparse.ArgumentParser(
        description="Vision-Based Smart Parking & Traffic Digital Twin"
    )
    parser.add_argument(
        "--run",
        type=str,
        default=None,
        help="Direct run command: classic-sim, aerial-sim, cv-monitor, cv-eval, benchmark, export-reports",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Optional video file path for Aerial Digital Twin vehicle tracking",
    )
    parser.add_argument(
        "--no-webcam",
        action="store_true",
        help="Disable physical webcam and use offline simulation mode",
    )
    args, _ = parser.parse_known_args()

    if args.run:
        _safe_run(lambda: _run_direct_command(args.run, args.video, args.no_webcam), args.run)
        return

    while True:
        print_menu()
        try:
            choice = input_fn("Select an option (1-5): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting application.")
            break

        if choice == "1":
            _safe_run(
                lambda: handle_classic_simulator(no_webcam=args.no_webcam, allow_prompt=True, input_fn=input_fn),
                "Classic Simulator",
            )
        elif choice == "2":
            _safe_run(
                lambda: handle_aerial_automatic(
                    video_path=args.video,
                    no_webcam=args.no_webcam,
                    allow_prompt=True,
                    interactive_workflow=True,
                    input_fn=input_fn,
                ),
                "Aerial Digital Twin",
            )
        elif choice == "3":
            _safe_run(run_cv_monitor_demo, "CV Monitor")
        elif choice == "4":
            handle_evaluation_reports_menu(input_fn=input_fn)
        elif choice == "5":
            print("Goodbye!")
            break
        else:
            print("Invalid selection. Please enter a number from 1 to 5.")


if __name__ == "__main__":
    main()
