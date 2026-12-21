# Vision-Based Smart Parking and Traffic Management System Using ArUco Markers

## 1. Project Overview

This dual-mode Python 3.10.11 Computer Vision and Traffic Simulation system pairs OpenCV (`opencv-contrib-python`), NumPy, NetworkX, and Pygame across two independent operating modes:

- **Mode 1 — Classic 12-Slot Simulator (`src/simulator.py`):** Preserved 12-bay parking simulator with live ArUco webcam detection, chessboard calibration, 3D pose estimation, homography mapping, optical flow, MOG2 foreground segmentation, Kalman tracking, and multi-factor congestion routing.
- **Mode 2 — Aerial-Image-Based Digital Twin (`src/aerial_facility_simulator.py`):** Uses a real high-resolution aerial parking photograph (**Wikimedia Commons `File:Aerial view of an empty car parking lot.jpg` by Gabriel Picard, `CC BY-SA 4.0`**) as the live simulation background, embedding four `DICT_4X4_50` reference markers (`IDs 40–43`) to detect and extract the parking Area of Interest (AOI), detecting 68 individual parking bays (`A01–A68`) and driving aisles strictly inside the AOI via classical CV, verifying geometry through an interactive annotator, constructing a directed NetworkX road network, identifying vehicles using separate ArUco IDs (`0–39`), and simulating signalized collision-free navigation with dynamic rerouting and benchmarking.

## 2. Problem Statement

Conventional parking management assigns slots sequentially without accounting for live visual sensing, road geometry, traffic signal delays, or dynamic route congestion. This project integrates real-time camera-based marker localization, tracking, and occupancy sensing with multi-factor congestion-aware slot allocation and graph-based routing.

## 3. Project Objectives

1. Generate and detect unique `DICT_4X4_50` ArUco markers representing vehicles under varied lighting, scales, and orientations.
2. Perform chessboard camera calibration (with undistortion visualization) and estimate 6-DoF 3D marker poses.
3. Map camera pixels to facility coordinates and generate bird's-eye views using validated planar homographies.
4. Analyze frame motion using Lucas–Kanade optical flow and MOG2 background subtraction.
5. Track multiple vehicles across frames using Kalman filtering with temporary occlusion recovery.
6. Detect parking bay occupancy from projected ROIs with temporal consistency validation.
7. Allocate optimal slots using a 5-factor weighted normalized cost function and route vehicles through signalized intersections with collision avoidance and dynamic rerouting.
8. Benchmark CV modules and Baseline vs. Intelligent traffic performance with exportable JSON/CSV reports and PNG charts.

## 4. System Architecture

```text
CV_Assignment/
├── config.py                         # Centralized paths, ID ranges, weights, physics
├── main.py                           # Polished 5-option Launcher + direct --run CLI flags
├── requirements.txt
├── README.md
├── assets/
│   ├── aerial/                       # Real aerial photo, ArUco-tagged copy, extracted AOI & metadata
│   ├── calibration/                  # camera_calibration.json & spatial_homography.json
│   ├── facility_data/                # aoi_config, parking_layout, road_network, facility_metadata, GT
│   └── markers/
│       ├── vehicle_00..11.png        # Preserved legacy Mode 1 vehicle markers
│       ├── facility/                 # Dedicated AOI corner reference markers (IDs 40–43)
│       └── vehicles/                 # Organized unique vehicle identification markers (IDs 0–39)
├── backups/
│   ├── pre_ultimate_checkpoint/      # Verified pre-enhancement checkpoint (32 files)
│   ├── pre_audit_checkpoint/         # Pre-audit checkpoint (46 files)
│   └── pre_aerial_checkpoint/        # Verified pre-aerial Mode 2 checkpoint (47 files)
├── evaluation_results/               # Mode 1 + Mode 2 JSON/CSV reports & PNG charts
├── tests/                            # test_cv_pipeline.py, test_traffic_and_benchmark.py,
│                                     # test_audit_validation.py, test_aerial_mode2.py
└── src/
    ├── aerial_pipeline.py            # Automated 8-stage Aerial orchestrator, caching & webcam fallback
    ├── aerial_image_manager.py       # Aerial image import, validation & license/provenance tracking
    ├── aoi_detector.py               # 4-marker AOI embedding, grayscale ArUco detect & AOI extraction
    ├── parking_space_detector.py     # Top-Hat/CLAHE/Canny/Hough bay + road + static occupancy CV
    ├── facility_data_manager.py      # Structured JSON persistence & NetworkX builder
    ├── facility_annotator.py         # Interactive bay polygon add/edit/delete & road annotator
    ├── vehicle_marker_manager.py     # Role separation (facility 40–43 vs vehicles 0–39)
    ├── aerial_facility_simulator.py  # Mode 2 Aerial-Image Pygame Digital Twin
    ├── cv_monitor.py                 # 6-tab CV Pipeline Monitor (Tabs 0–5)
    ├── marker_generator.py & marker_detector.py
    ├── camera_calibration.py & pose_estimator.py & spatial_mapper.py
    ├── motion_analyzer.py & vehicle_tracker.py & occupancy_detector.py
    ├── path_planner.py & parking_manager.py & collision_manager.py
    ├── traffic_signal.py & simulation_metrics.py & simulator.py
    └── cv_evaluation.py & evaluation.py
```

## 5. Technologies Used

- **Python 3.10.11**
- **OpenCV (`opencv-contrib-python` 4.14.0.94):** ArUco generation/detection, CLAHE/bilateral/adaptive preprocessing, chessboard calibration & undistortion, `solvePnP`, `findHomography`, `warpPerspective`, `calcOpticalFlowPyrLK`, `createBackgroundSubtractorMOG2`, `KalmanFilter`, Canny edge analysis, and benchmark chart rendering.
- **NumPy (2.2.6):** Matrix operations and numeric evaluation.
- **NetworkX (3.4.2):** Road network modeling (`Graph`), blockage subgraph filtering (`subgraph_view`), and weighted shortest paths.
- **Pygame (2.6.1):** Interactive 2D digital twin facility simulation and dashboard.

## 6. Computer Vision Pipeline

```text
Webcam Acquisition → Preprocessing → ArUco Detection & Corner Refinement
  → Camera Calibration / Undistortion → 3D Pose Estimation (solvePnP)
  → Homography Spatial Mapping & BEV → Optical Flow & MOG2 Foreground Mask
  → Kalman Multi-Marker Tracking → ROI Occupancy Detection
  → ParkingManager & NetworkX Traffic Simulation
```

## 7. ArUco Detection (`src/marker_detector.py`)

Uses `cv2.aruco.DICT_4X4_50` with `CORNER_REFINE_SUBPIX` and `cv2.cornerSubPix()`, extracting all 4 corners and centroid `(cx, cy)` for multiple markers per frame. Deduplicates multiple candidates per ID, tracks consecutive-frame observation stability (`0–100%`, explicitly labelled as temporal stability rather than fabricated confidence), and falls back to raw grayscale under challenging glare.

## 8. Image Preprocessing (`src/marker_detector.py`)

`PreprocessConfig` supports `none`, `grayscale`, `gaussian`, `bilateral`, `clahe`, and `adaptive` (Gaussian adaptive thresholding). Live detector and simulator support `[P]` mode cycling and `[V]` side-by-side Original vs. Processed comparison.

## 9. Camera Calibration (`src/camera_calibration.py`)

Detects `9×6` internal chessboard corners, refines via `cv2.cornerSubPix()`, estimates camera intrinsics and distortion via `cv2.calibrateCamera()`, validates focal lengths and RMS pixel reprojection error, persists parameters to `assets/calibration/camera_calibration.json`, and displays an Original vs. Undistorted (`cv2.undistort`) comparison.

## 10. Pose Estimation (`src/pose_estimator.py`)

Uses calibrated intrinsics, distortion coefficients, and `PHYSICAL_MARKER_SIZE_M` with `cv2.solvePnP()` (`SOLVEPNP_IPPE_SQUARE`) to estimate `rvec`, `tvec`, camera-relative `(X, Y, Z)` meters, Euclidean distance, and `(roll, pitch, yaw)` Euler angles, drawing 3D XYZ axes (`cv2.drawFrameAxes()`). Without valid calibration, metric 3D distances are intentionally withheld.

## 11. Perspective Transformation (`src/spatial_mapper.py`)

Estimates planar homographies (`cv2.findHomography` with RANSAC) from 4 clicked webcam points or 4 designated corner anchor markers (`IDs 40, 41, 42, 43`), validates non-collinearity/determinant/condition number/reprojection error, and generates a `440×320` bird's-eye view via `cv2.warpPerspective()`.

## 12. Spatial Mapping (`src/spatial_mapper.py`)

Transforms camera pixel coordinates into 2D facility coordinates (`camera_to_facility`) and projects facility slot rectangles back into camera ROI polygons (`facility_to_camera`), keeping camera, BEV, and facility coordinates cleanly separated.

## 13. Optical Flow (`src/motion_analyzer.py`)

Uses Shi–Tomasi corners (`cv2.goodFeaturesToTrack`) and Lucas–Kanade optical flow (`cv2.calcOpticalFlowPyrLK`) with outlier rejection (`<= 120 px/frame`) to visualize motion vectors, compute mean motion magnitude and direction, and compare local optical-flow displacement against ArUco marker center displacement.

## 14. Background Subtraction (`src/motion_analyzer.py`)

Applies `cv2.createBackgroundSubtractorMOG2(detectShadows=True)`, thresholds shadow pixels out, runs morphological opening and closing, filters contours (`>= 600 px²` and `<= 65%` frame area to ignore global lighting jumps), and visualizes moving-region bounding boxes.

## 15. Multi-Marker Tracking (`src/vehicle_tracker.py`)

Maintains a 4-state `[x, y, vx, vy]` `cv2.KalmanFilter` per marker ID, storing trajectory trails, estimating heading and speed (`m/s` when spatial scale is configured, else `px/s`), detecting stationary vehicles, classifying `ENTRANCE`/`EXIT`/`FACILITY` regions, predicting across brief occlusions (`TRACKER_MAX_MISSING_FRAMES = 15`), recovering tracks without duplicating vehicles, and removing stale tracks.

## 16. Parking Occupancy Detection (`src/occupancy_detector.py`)

Evaluates projected slot ROIs (`P1`–`P12`) using ArUco marker presence as the primary signal alongside separately evaluated Canny edge density and MOG2 foreground mask ratios. Requires `OCCUPANCY_CONFIRM_FRAMES = 4` consistent frames to confirm `"occupied"` or `"available"`, keeping unmapped/unsettled slots `"unknown"`.

## 17. Intelligent Parking Allocation (`src/parking_manager.py`, `src/path_planner.py`)

Evaluates every reachable available bay using a normalized 5-factor cost function:
$$C(s) = w_1 \hat{D}(s) + w_2 \hat{T}(s) + w_3 \hat{G}(s) + w_4 \hat{R}(s) + w_5 \hat{A}(s)$$
combining route distance ($D$), estimated travel time ($T$), congestion cost ($G$), turn count ($R$), and slot accessibility/priority ($A$) with configurable weights in `config.py`.

## 18. Congestion-Aware Routing (`src/path_planner.py`)

Models the 12-bay facility as a 33-node NetworkX graph across 9 tracked road segments (`West-Lower`, `West-Upper`, `North-West`, `North-East`, `Middle-West`, `Middle-East`, `South-Lane`, `East-Upper`, `East-Lower`). Edge costs scale dynamically by live segment congestion and exclude blocked roads via `nx.subgraph_view`, dynamically rerouting affected vehicles on blockages or major congestion changes.

## 19. Traffic Simulation (`src/parking_manager.py`, `src/simulator.py`)

Simulates vehicles in right-hand lanes (`LANE_OFFSET_PX = 14 px`) across all 12 lifecycle stages (`Arrival -> ID -> Request -> Allocation -> Route -> Navigation -> Parking -> Stay -> Exit Request -> Exit Route -> Departure -> Slot Release`), supporting 6 traffic scenarios (`Normal`, `Peak-Hour`, `Entrance Congestion`, `Exit Congestion`, `Road Blockage`, `Nearly Full`), entrance/exit queues, and optional synthetic `SIM` arrivals.

## 20. Collision Avoidance (`src/collision_manager.py`)

Enforces following distance deceleration (`SAFE_FOLLOW_DISTANCE_PX = 66 px`), emergency stopping (`EMERGENCY_STOP_DISTANCE_PX = 50 px`), right-hand lane separation for opposing vehicles, and deterministic priority tie-breaking at intersections so vehicles do not overlap or pass through one another.

## 21. Traffic Signal Management (`src/traffic_signal.py`)

Operates staggered two-phase (`NS` vs `EW`) traffic signals (`GREEN 5.0s`, `YELLOW 1.2s`, `ALL_RED 0.5s`) at the 4 major intersections (`W_S`, `W_M`, `E_S`, `E_M`) with stop-line compliance and perpendicular box-clearance checks to prevent intersection gridlock.

## 22. Experimental Evaluation (`src/cv_evaluation.py`, `src/evaluation.py`)

- `cv_evaluation.py` measures ArUco detection across lighting/distance/orientation/partial shadow/multi-marker, calibration reprojection error, pose stability, homography mapping error, tracking continuity/recovery, occupancy Precision/Recall/F1, and per-stage latency/FPS.
- `evaluation.py` benchmarks **Baseline** (nearest slot, unweighted routing) vs. **Intelligent** (5-factor cost, congestion-weighted routing, dynamic rerouting) across all 6 scenarios, exporting JSON/CSV reports and 5 PNG charts in `evaluation_results/charts/`.

## 23. Installation

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 24. Execution & 5-Option Launcher (PowerShell Commands)

```powershell
# Interactive 5-Option Application Launcher
.\.venv\Scripts\python.exe main.py

# Direct CLI Shortcuts (Non-Interactive)
.\.venv\Scripts\python.exe main.py --run classic-sim
.\.venv\Scripts\python.exe main.py --run aerial-sim
.\.venv\Scripts\python.exe main.py --run aerial-sim --no-webcam
.\.venv\Scripts\python.exe main.py --run aerial-sim --video path\to\video.mp4
.\.venv\Scripts\python.exe main.py --run cv-monitor
.\.venv\Scripts\python.exe main.py --run cv-eval
.\.venv\Scripts\python.exe main.py --run benchmark
.\.venv\Scripts\python.exe main.py --run export-reports

# Full Automated Test Suite
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Main Menu Options

1. **Classic Smart Parking Simulator** — Launches Mode 1 (12-slot facility) with automatic prompt/fallback to Offline Simulation Mode if no webcam is available.
2. **Aerial Digital Twin — Automatic Mode** — Guides per-launch photo selection and visible ArUco AOI localization:
   - **Per-Launch Photo Selection (`1–4`):** Use previously loaded photograph (or re-run AOI/CV stages), enter a new image path, browse via OS file picker dialog, or cancel. New selections display a resolution/suitability preview, snapshot previous facility configurations into `assets/facility_data/preserved_configurations/`, and clear stale AOI/layout/road files so old layouts are never silently reused.
   - **Workflow A (Physical ArUco Markers):** Detects `DICT_4X4_50` reference IDs `40–43` directly in the untouched original photograph, warns explicitly on incomplete marker sets (`< 4/4`), and extracts the AOI without modifying the original photo (`orthographic_crop` or `perspective_warp`).
   - **Workflow B (Interactive Boundary + Embedded Markers):** Displays an interactive 4-corner quadrilateral selector with corner handles, live cropped preview, **Confirm**, and **Redo** controls; generates IDs `40–43`; embeds them on a separate copy (`parking_facility_aruco.jpg`); runs OpenCV ArUco detection on that copy; and maps coordinates accurately into the AOI and Pygame canvas.
   - **6-Stage Visible CV Process & Bay Review:** Displays (1) Original Photo, (2) Selected Boundary, (3) ArUco-Marked Image + Workflow Badge, (4) Detection Output (`4/4` boxes/corners/IDs), (5) Extracted AOI, and (6) Detected Parking Spaces & Road Network, letting the user choose **[1] Accept automatically detected parking spaces** or **[2] Open annotation editor**.
   - **Automatic Continuation & Webcam Fallback:** Builds the NetworkX road graph and `ParkingManager`, checks live camera readiness cleanly (offering Offline Simulation Mode or accepting `--video PATH` / `--no-webcam`), and launches the Aerial Digital Twin.
3. **Computer Vision Monitoring** — Opens the 6-tab (`0–5`) CV Pipeline Monitor (falls back cleanly to Aerial + Offline CV preview if no camera is available).
4. **Evaluation & Performance Reports** — Submenu for (1) Full CV Evaluation, (2) Traffic Benchmarks (Classic & Aerial), and (3) Exporting JSON/CSV reports & PNG charts in `evaluation_results/`.
5. **Exit** — Closes the application cleanly.

## 25. Webcam Setup (Windows 11)

1. **Permissions:** Open *Windows Settings → Privacy & security → Camera* and enable **Camera access**, **Let apps access your camera**, and **Let desktop apps access your camera** (for Python / VS Code / Terminal). Close Zoom, Teams, Camera app, or browser tabs holding the webcam before launching.
2. **Camera Selection:** `config.py` defaults to `CAMERA_INDEX = 0` (`open_webcam()` tries `cv2.CAP_DSHOW` first on Windows 11 and falls back cleanly). To select an external USB webcam instead of the built-in laptop camera, update `CAMERA_INDEX = 1` (or test standalone via `python src/marker_detector.py --camera 1`).

## 26. Physical Marker Arrangement & Size

1. Generate the 12 vehicle markers (`vehicle_00.png`–`vehicle_11.png`) in `assets/markers/` (and optionally corner anchor markers `40, 41, 42, 43` via `python src/marker_generator.py --ids 40 41 42 43`).
2. Print markers on matte paper (or display on a smartphone screen at medium brightness to avoid specular glare) and **always preserve the outer 40 px white quiet zone**.
3. **Physical Size (`PHYSICAL_MARKER_SIZE_M`):** Default edge length of the printed *black square border* is **`0.05 m` (`5.0 cm`)** in `config.py`. Measure your printed marker with a ruler and update `PHYSICAL_MARKER_SIZE_M` if it differs before validating 3D pose distances.

## 27. Calibration, Positioning & Parking ROI Procedure (Windows 11)

1. **Chessboard Calibration (Standalone Tool):** If physical metric poses (`m`) are needed, capture `9×6` inner-corner (10×7 squares) checkerboard images via `.\.venv\Scripts\python.exe -m src.camera_calibration` (`0.025 m` squares in `config.py`) to save `assets/calibration/camera_calibration.json` (verify RMS reprojection error `< 2.0 px`).
2. **Camera Positioning:** Fix the laptop/USB webcam at a rigid elevated oblique or overhead angle covering a flat desk surface representing the parking lot (`0.5 m`–`1.0 m` above/across the mat, good ambient lighting without harsh shadows). Do not refocus or move the mount after ROI/homography setup.
3. **Parking ROI / Homography Configuration (Inside Mode 1 `[H]`):** Place the four corner reference markers (`40=TL, 41=TR, 42=BR, 43=BL`) at the surface perimeter and press `[A]`, or click the 4 corners clockwise (`TL → TR → BR → BL`) on the live preview and press `[S]` to save `assets/calibration/spatial_homography.json`. Once saved, all 12 bays (`P1`–`P12`) project automatically as live camera ROI polygons.

## 28. End-to-End Physical Demonstration Procedure

1. Launch `.\.venv\Scripts\python.exe main.py` from `D:\Project\CV_Assignment` in VS Code PowerShell.
2. Select **Option 2 (`Aerial Digital Twin — Automatic Mode`)** for the full automated pipeline (`[1/8]`–`[8/8]`) and digital twin launch (or **Option 1** for the classic 12-slot simulator, or **Option 3** for the 6-tab CV Monitor). If no webcam is present, confirm Offline Simulation Mode (`Y`) or launch with `--video path\to\video.mp4`.
3. Hold vehicle marker `00` steady at entrance view for `5` frames (`MARKER_CONFIRM_FRAMES`) to register `[CAM] V00`.
4. Briefly occlude `00` with your hand (`< 15` frames) and uncover it to verify `VehicleTracker` recovery without duplicate vehicle registration.
5. Click a road segment on the map to block it mid-route and observe NetworkX rerouting; toggle scenarios (`[1-6]` / `[S]`) or `[N]`/`[A]` synthetic traffic; click a parked vehicle or press `[E]` to release its slot cleanly.
6. Run **Option 4 (`Evaluation & Performance Reports`)** to execute CV evaluations, traffic benchmarks, and export JSON/CSV/chart deliverables into `evaluation_results/`.
   - *Note:* Hardware-dependent live webcam validation steps must be executed directly on the target Windows 11 machine; automated tests verify logic using synthetic scenes and scripted OpenCV frame streams.

## 29. Known Limitations

- **Physical Calibration & Homography:** Metric 3D pose distances (`m`) and speeds (`m/s`) require running chessboard calibration (`src/camera_calibration.py`), and Mode 1 camera-to-facility spatial mapping / ROI occupancy require 4-point homography setup (`[H]` inside Simulator). Without them, those outputs are explicitly marked unavailable / `"unknown"`.
- **Marker-Based Recognition:** Vehicle identification and primary slot occupancy rely on `DICT_4X4_50` ArUco markers rather than general appearance-based car classification.
- **Simulated Vehicle Dynamics:** Vehicle movement inside both facilities runs on deterministic NetworkX road graphs driven by live webcam / test-video registrations, CV observations, and scenario controllers.
- **Aerial Photograph Attribution:** Aerial photography originates from Wikimedia Commons `File:Aerial view of an empty car parking lot.jpg` (author: Gabriel Picard, license: `CC BY-SA 4.0`). Digitally embedded corner reference markers (`IDs 40–43`) extract/rectify the AOI and are explicitly distinct from physical webcam chessboard calibration (`camera_calibration.py`).
