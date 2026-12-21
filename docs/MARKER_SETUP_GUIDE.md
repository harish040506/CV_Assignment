# ArUco Marker System & Physical Setup Guide (`DICT_4X4_50`)

## 1. Marker ID Allocation Table
| ID Range | Category | Output Folder | Role & Orientation |
|---|---|---|---|
| `0–39` | Vehicle Identifiers | `assets/markers/vehicles/` & `assets/markers/` | One unique ID per physical/webcam vehicle (`V00`–`V39`). Mount top edge facing vehicle forward travel direction (adjust `config.MARKER_MOUNTING_OFFSET_DEG` if rotated). |
| `40–43` | Facility AOI References | `assets/markers/facility/` | Required only for live overhead webcam auto-homography (`40=TL`, `41=TR`, `42=BR`, `43=BL`). Ordinary Aerial Mode 2 uploads never require physical markers in the photo. |
| `44` | Entrance Checkpoint | `assets/markers/landmarks/` | Optional physical checkpoint marker near the facility `ENTRANCE` portal (`ENTRANCE` node). |
| `45` | Exit Checkpoint | `assets/markers/landmarks/` | Optional physical checkpoint marker near the `EXIT` portal confirming outward departure crossings. |
| `46` | Central Junction | `assets/markers/landmarks/` | Optional landmark for central aisle / corridor traffic monitoring (`S_MID` / central link). |
| `47` | West Junction | `assets/markers/landmarks/` | Optional landmark for West perimeter junction monitoring (`W_S` / `W_M` / `W_N`). |
| `48` | East Junction | `assets/markers/landmarks/` | Optional landmark for East perimeter junction monitoring (`E_S` / `E_M` / `E_N`). |
| `49` | Exit Merge Zone | `assets/markers/landmarks/` | Optional spatial monitor at the narrow exit approach merge (`E_S` -> `EXIT`). Advisory only: `ExitQueueManager` remains sole reservation authority. |

> **Important:** Landmark markers `44–49` and physical AOI references `40–43` are **completely optional** for simulation-only operation and aerial photograph upload workflows.

---

## 2. Printing Markers
1. Run `python src/marker_generator.py --include-all` to generate individual PNG files and the combined `assets/markers/printable_marker_sheet.png`.
2. Print on matte white paper (avoid glossy laminations that create glare under overhead lighting).
3. Preserve the full white quiet-zone margin around every black border; trimming into the quiet zone degrades corner detection.
4. Recommended square black-border side length: **5.0 cm (`0.05 m`)** matching `config.PHYSICAL_MARKER_SIZE_M = 0.05`. Measure printed side length and update `PHYSICAL_MARKER_SIZE_M` if scaled.

## 3. Mounting Instructions
- **Vehicle Markers (0–39):** Attach flat on the top/roof of each model vehicle, oriented so the top edge (`TL -> TR`) aligns with forward travel (`0°` mount offset). If mounted sideways (`90°` CW/CCW), set `config.MARKER_MOUNTING_OFFSET_DEG`.
- **AOI Reference Markers (40–43):** Place upright (top edge pointing North/up) at the four exterior corners of the tabletop facility boundary (`40` Top-Left, `41` Top-Right, `42` Bottom-Right, `43` Bottom-Left) matching `assets/facility_data/landmarks_config.json`.
- **Entrance / Exit Checkpoints (44, 45):** Mount flat beside the entrance apron (`ID 44`) and exit apron (`ID 45`). Crossings require temporal displacement across the zone in the valid portal direction (single-frame visibility alone never registers entry/exit).
- **Junctions & Exit Merge Zone (46, 47, 48, 49):** Mount beside their mapped corridor junctions (`landmarks_config.json`). Never assign IDs 40–49 to moving vehicles.

## 4. Camera Setup & Calibration Validation
1. Mount the webcam rigidly above the testbed with diffuse lighting so markers subtend at least **24–32 px** side length in the frame (`POSE_MIN_PIXEL_SIZE = 16 px`).
2. Keep **no manual calibration prompts** in normal Aerial usage: when all 4 corners `40–43` are visible in the camera view, `SpatialMapper` estimates, validates (`reprojection_error <= 15 px`, `cond < 1e6`), and caches the camera-to-AOI homography automatically.
3. For metric 3D `solvePnP` pose estimation, run chessboard calibration once (`src/camera_calibration.py`) with a `9×6` inner-corner chessboard (`2.5 cm` squares).
4. If camera references `40–43` are unavailable, the CV system continues tracking smoothly in camera coordinates without fabricating AOI coordinates or interrupting the simulation.

## 5. Physical Testing Procedure
1. Launch Aerial Mode (`python main.py --run aerial-sim`), select or upload an aerial photograph, or run offline (`--no-webcam`) without physical markers.
2. When using a physical camera rig, hold markers `40–43` steady until `CAL:OK` turns green in the header (`AUTO-CAL LOCKED`).
3. Introduce vehicle marker `V03` (`ID 3`) at Entrance (`ID 44`), steer into its allocated bay (`e.g., A12`), align within `±25°` (`mod 180°`), keep stationary for `>= 0.25 s` + 5 consecutive reliable frames -> state reaches `CV_PARKED_VERIFIED`.
4. Drive out past Exit Merge (`ID 49`) and across Exit (`ID 45`) after `ExitQueueManager` clearance -> state records `PHYSICALLY_EXIT_VERIFIED` and releases only that bay.
