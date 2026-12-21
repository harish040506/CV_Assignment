"""
Shared configuration settings for the Vision-Based Smart Parking and Traffic
Management Digital Twin.
"""

from pathlib import Path
import cv2

# Base project paths
BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
MARKERS_DIR = ASSETS_DIR / "markers"
CALIBRATION_DIR = ASSETS_DIR / "calibration"
CALIBRATION_FILE = CALIBRATION_DIR / "camera_calibration.json"
SPATIAL_CONFIG_FILE = CALIBRATION_DIR / "spatial_homography.json"
EVALUATION_DIR = BASE_DIR / "evaluation_results"
CHARTS_DIR = EVALUATION_DIR / "charts"

# Aerial photograph, extracted AOI, and structured facility data paths (Mode 2)
AERIAL_DIR = ASSETS_DIR / "aerial"
AERIAL_ORIGINAL_FILE = AERIAL_DIR / "parking_facility_original.jpg"
AERIAL_ARUCO_FILE = AERIAL_DIR / "parking_facility_aruco.jpg"
AERIAL_AOI_FILE = AERIAL_DIR / "parking_facility_aoi.jpg"
AERIAL_SOURCE_META_FILE = AERIAL_DIR / "source_metadata.json"

FACILITY_MARKERS_DIR = MARKERS_DIR / "facility"
VEHICLE_MARKERS_DIR = MARKERS_DIR / "vehicles"
LANDMARK_MARKERS_DIR = MARKERS_DIR / "landmarks"

FACILITY_DATA_DIR = ASSETS_DIR / "facility_data"
AOI_CONFIG_FILE = FACILITY_DATA_DIR / "aoi_config.json"
PARKING_LAYOUT_FILE = FACILITY_DATA_DIR / "parking_layout.json"
ROAD_NETWORK_FILE = FACILITY_DATA_DIR / "road_network.json"
FACILITY_META_FILE = FACILITY_DATA_DIR / "facility_metadata.json"
LANDMARKS_CONFIG_FILE = FACILITY_DATA_DIR / "landmarks_config.json"
MANUAL_GROUND_TRUTH_FILE = FACILITY_DATA_DIR / "manual_ground_truth.json"

# ArUco marker configuration (DICT_4X4_50 supports IDs 0 through 49)
ARUCO_DICT_NAME = cv2.aruco.DICT_4X4_50
DEFAULT_NUM_MARKERS = 35
MARKER_SIZE_PX = 300
MARKER_BORDER_PX = 40  # White quiet zone around marker for reliable webcam detection

# Separated marker role ranges (prevents reference & landmark IDs colliding with vehicles)
VEHICLE_MARKER_ID_MIN = 0
VEHICLE_MARKER_ID_MAX = 39
DEFAULT_VEHICLE_MARKER_IDS = tuple(range(0, DEFAULT_NUM_MARKERS))  # 0-34 default generated vehicles
RESERVED_VEHICLE_MARKER_IDS = tuple(range(DEFAULT_NUM_MARKERS, VEHICLE_MARKER_ID_MAX + 1))  # 35-39 reserved expansion
REFERENCE_MARKER_IDS = (40, 41, 42, 43)  # (TL, TR, BR, BL) AOI boundary corners
LANDMARK_ENTRANCE_ID = 44
LANDMARK_EXIT_ID = 45
LANDMARK_CENTRAL_JUNC_ID = 46
LANDMARK_WEST_JUNC_ID = 47
LANDMARK_EAST_JUNC_ID = 48
LANDMARK_EXIT_MERGE_ID = 49
LANDMARK_MARKER_IDS = (
    LANDMARK_ENTRANCE_ID,
    LANDMARK_EXIT_ID,
    LANDMARK_CENTRAL_JUNC_ID,
    LANDMARK_WEST_JUNC_ID,
    LANDMARK_EAST_JUNC_ID,
    LANDMARK_EXIT_MERGE_ID,
)

# Physical marker, mounting & pose reliability defaults
PHYSICAL_MARKER_SIZE_M = 0.05     # 5.0 cm marker side length
MARKER_MOUNTING_OFFSET_DEG = 0.0  # Clockwise/CCW mount offset added to raw marker heading
POSE_MIN_PIXEL_SIZE = 16.0        # Minimum side length (px) for reliable orientation estimation
POSE_MIN_ASPECT_RATIO = 0.35      # Minimum short/long side ratio before perspective warning
POSE_MAX_ANGLE_JUMP_DEG = 85.0    # Per-frame jump threshold flagged as low-reliability jitter
POSE_HEADING_EMA_ALPHA = 0.45     # Temporal circular smoothing factor
CHESSBOARD_SIZE = (9, 6)          # Internal corners (cols, rows)
CHESSBOARD_SQUARE_SIZE_M = 0.025  # 2.5 cm chessboard square

# Webcam detection & preprocessing settings
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
WINDOW_TITLE = "Smart Parking - ArUco Vehicle Detector (Press 'q' to quit)"
PREPROCESS_DEFAULT_MODE = "clahe"  # "none", "grayscale", "gaussian", "bilateral", "clahe", "adaptive"

# Webcam registration stabilization (prevents false detections on startup)
CAMERA_WARMUP_SECONDS = 1.0
MARKER_CONFIRM_FRAMES = 5
STABILITY_WINDOW_FRAMES = 10

# Reference anchor marker IDs already reserved above (outside vehicle IDs 0-39)
AOI_MARKER_EMBED_SIZE_PX = 48
AOI_MARKER_QUIET_ZONE_PX = 5
AOI_DEFAULT_NORM_BOX = (256.0 / 1920.0, 62.0 / 1279.0, 1660.0 / 1920.0, 1196.0 / 1279.0)

# Multi-marker tracking, motion analysis & occupancy detection settings
TRACKER_MAX_MISSING_FRAMES = 15
TRACKER_STATIONARY_SPEED_PX = 4.0
TRACKER_STATIONARY_CONFIRM_FRAMES = 5
TRACKER_CONFIRM_FRAMES = 3
TRACKER_HISTORY_LEN = 30
OCCUPANCY_CONFIRM_FRAMES = 4
OCCUPANCY_EDGE_THRESHOLD = 0.06
OCCUPANCY_FG_THRESHOLD = 0.12

# Spatial camera-to-AOI calibration & multi-condition CV parking verification
CALIBRATION_VERSION = 1
SPATIAL_AOI_CONFIG_FILE = CALIBRATION_DIR / "aerial_camera_homography.json"
SPATIAL_MAX_REPROJ_ERR_PX = 15.0
PARKING_ORIENTATION_TOL_DEG = 25.0
PARKING_VERIFY_CONFIRM_FRAMES = 5
PARKING_VERIFY_MIN_CONTAINMENT = 0.70
PARKING_VERIFY_MAX_CENTER_ERR_PX = 26.0
PARKING_VERIFY_MAX_ADJACENT_OVERLAP = 0.10
PARKING_VERIFY_MIN_STATIONARY_SEC = 0.25
PARKING_POST_VERIFY_MOVE_TOL_PX = 14.0
CV_EXIT_CONFIRM_FRAMES = 5
CV_EXIT_REGION_RADIUS_PX = 85.0

# ArUco checkpoint, junction monitoring & trajectory analysis thresholds
CHECKPOINT_RADIUS_PX = 55.0
CHECKPOINT_MIN_DIRECTION_DOT = 0.25
JUNCTION_MONITOR_RADIUS_PX = 68.0
PROLONGED_JUNCTION_STOP_SEC = 4.0
ROUTE_DEVIATION_MAX_PX = 75.0
ROUTE_DEVIATION_CONFIRM_FRAMES = 4
WRONG_WAY_DOT_THRESHOLD = -0.35
WRONG_WAY_CONFIRM_FRAMES = 4

# Intelligent multi-factor allocation weights:
# C(s) = w1*D(s) + w2*T(s) + w3*G(s) + w4*R(s) + w5*A(s)
ALLOCATION_WEIGHTS = {
    "distance": 0.25,       # w1: normalized route distance
    "travel_time": 0.20,    # w2: normalized estimated travel time
    "congestion": 0.30,     # w3: normalized route congestion
    "turns": 0.15,          # w4: normalized route complexity (turns)
    "accessibility": 0.10,  # w5: normalized slot accessibility & priority penalty
}

# Virtual Parking Simulator settings (Pygame)
SIM_WINDOW_TITLE = "Vision-Based Smart Parking & Traffic Management Digital Twin"
SIM_WINDOW_WIDTH = 1280
SIM_WINDOW_HEIGHT = 720
SIM_HEADER_HEIGHT = 54
SIM_FACILITY_WIDTH = 840
SIM_DASHBOARD_WIDTH = SIM_WINDOW_WIDTH - SIM_FACILITY_WIDTH
SIM_FPS = 60

# Parking layout, lane geometry & traffic control
TOTAL_PARKING_SLOTS = 12
VEHICLE_LENGTH_PX = 54.0
VEHICLE_WIDTH_PX = 30.0
VEHICLE_SPEED_PX_PER_SEC = 140.0
SAFE_FOLLOW_DISTANCE_PX = 82.0
EMERGENCY_STOP_DISTANCE_PX = 60.0
LANE_OFFSET_PX = 17.0
SEGMENT_CAPACITY = 2.5
CONGESTION_WEIGHT_ALPHA = 2.5

# Traffic signal phase timings (seconds)
SIGNAL_GREEN_SEC = 5.0
SIGNAL_YELLOW_SEC = 1.2
SIGNAL_ALL_RED_SEC = 0.5

ENTRANCE_POS = (86.0, 646.0)
EXIT_POS = (766.0, 646.0)

# Mode 2 (Aerial Digital Twin) image-space physics parameters
AERIAL_VEHICLE_LENGTH_PX = 76.0
AERIAL_VEHICLE_WIDTH_PX = 42.0
AERIAL_VEHICLE_SPEED_PX = 165.0
AERIAL_SAFE_FOLLOW_PX = 104.0
AERIAL_EMERGENCY_STOP_PX = 82.0
AERIAL_LANE_OFFSET_PX = 24.0
AERIAL_SEGMENT_CAPACITY = 3.0
