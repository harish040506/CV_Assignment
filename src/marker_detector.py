"""
Webcam-Based ArUco Vehicle Marker Detector & Preprocessing Module.

Implements configurable image preprocessing (grayscale conversion, Gaussian /
bilateral noise reduction, CLAHE contrast enhancement, adaptive thresholding),
DICT_4X4_50 multi-marker detection with multi-pass resilience for tilted or
varied-lighting markers, subpixel corner refinement, center localization,
consecutive-frame stability tracking, and original-vs-processed comparison.
"""

import argparse
from dataclasses import dataclass
import math
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

PREPROCESS_MODES: Tuple[str, ...] = (
    "none",
    "grayscale",
    "gaussian",
    "bilateral",
    "clahe",
    "adaptive",
)


@dataclass
class PreprocessConfig:
    """Configurable preprocessing pipeline settings for ArUco detection."""

    mode: str = config.PREPROCESS_DEFAULT_MODE
    blur_kernel: int = 3
    clahe_clip_limit: float = 2.0
    clahe_tile_size: int = 8
    adaptive_block_size: int = 15
    adaptive_c: int = 4
    refine_corners: bool = True


@dataclass
class MarkerDetection:
    """Detailed observation of a single detected ArUco marker."""

    marker_id: int
    corners: np.ndarray          # Shape (4, 2), float32 (TL, TR, BR, BL)
    center: Tuple[float, float]  # Exact centroid (cx, cy) in image pixels
    consecutive_frames: int
    stability: float             # Consecutive-frame stability in [0.0, 1.0]
    angle_deg: float = 0.0       # 2D image-plane forward heading in [-180, 180)
    heading_valid: bool = True   # True when corners form a non-degenerate quad


def normalize_angle_deg(angle_deg: float) -> float:
    """Wrap any angle cleanly into [-180.0, 180.0)."""
    a = (float(angle_deg) + 180.0) % 360.0 - 180.0
    return a


def angular_diff_deg(a_deg: float, b_deg: float) -> float:
    """Signed smallest angular difference (b - a) normalized into [-180, 180)."""
    return ((float(b_deg) - float(a_deg) + 180.0) % 360.0) - 180.0


def angular_diff_mod180(a_deg: float, b_deg: float) -> float:
    """Absolute minimum axis-alignment error in [0, 90] modulo 180 deg."""
    d_same = abs(angular_diff_deg(a_deg, b_deg))
    d_opp = abs(angular_diff_deg(a_deg, float(b_deg) + 180.0))
    return min(d_same, d_opp)


def compute_marker_heading_2d_deg(corners: np.ndarray) -> Tuple[float, bool]:
    """
    Compute 2D image-plane forward heading directly from ArUco corners (TL, TR, BR, BL).
    Uses the bottom-edge-midpoint -> top-edge-midpoint axis so an upright marker points
    +90 deg (image-Y up, matching stall orientation convention) and handles wraparound.
    """
    pts = np.asarray(corners, dtype=np.float32).reshape((4, 2))
    top_mid = 0.5 * (pts[0] + pts[1])
    bot_mid = 0.5 * (pts[3] + pts[2])
    dx = float(top_mid[0] - bot_mid[0])
    dy = float(top_mid[1] - bot_mid[1])
    if math.hypot(dx, dy) < 1e-3:
        return 0.0, False
    # Screen Y increases downward -> negate dy for standard CCW orientation convention
    return normalize_angle_deg(math.degrees(math.atan2(-dy, dx))), True


@dataclass
class DetectionResult:
    """Full output of preprocessing + ArUco detection for one frame."""

    annotated_frame: np.ndarray
    processed_gray: np.ndarray
    detections: List[MarkerDetection]
    detected_ids: List[int]
    preprocess_mode: str
    preprocess_ms: float
    detect_ms: float
    total_ms: float


def preprocess_frame(frame: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """
    Apply grayscale conversion, noise reduction, contrast enhancement, and/or
    adaptive thresholding according to PreprocessConfig.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame.copy()

    mode = cfg.mode.lower()
    if mode in ("none", "grayscale"):
        return gray

    k = cfg.blur_kernel if cfg.blur_kernel % 2 == 1 else cfg.blur_kernel + 1
    if mode == "bilateral":
        denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=40, sigmaSpace=40)
    else:
        denoised = cv2.GaussianBlur(gray, (k, k), 0) if k >= 3 else gray

    if mode in ("gaussian", "bilateral"):
        return denoised

    clahe = cv2.createCLAHE(
        clipLimit=cfg.clahe_clip_limit,
        tileGridSize=(cfg.clahe_tile_size, cfg.clahe_tile_size),
    )
    enhanced = clahe.apply(denoised)

    if mode == "clahe":
        return enhanced

    if mode == "adaptive":
        block = cfg.adaptive_block_size if cfg.adaptive_block_size % 2 == 1 else cfg.adaptive_block_size + 1
        return cv2.adaptiveThreshold(
            enhanced,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            max(3, block),
            cfg.adaptive_c,
        )

    return enhanced


def build_comparison_view(
    original_bgr: np.ndarray, processed_gray: np.ndarray, mode_label: str
) -> np.ndarray:
    """Create a labeled side-by-side Original vs Preprocessed comparison image."""
    proc_bgr = cv2.cvtColor(processed_gray, cv2.COLOR_GRAY2BGR)
    h, w = original_bgr.shape[:2]
    if proc_bgr.shape[:2] != (h, w):
        proc_bgr = cv2.resize(proc_bgr, (w, h))

    left = original_bgr.copy()
    right = proc_bgr

    for img, title in [(left, "Original Frame"), (right, f"Processed ({mode_label})")]:
        cv2.rectangle(img, (8, 8), (290, 36), (15, 20, 30), -1)
        cv2.putText(img, title, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 230, 255), 2, cv2.LINE_AA)

    return np.hstack([left, right])


class VehicleMarkerDetector:
    """Detects ArUco markers, refines corners, computes centers, and tracks stability."""

    def __init__(
        self,
        dict_name: int = config.ARUCO_DICT_NAME,
        preprocess_config: Optional[PreprocessConfig] = None,
    ) -> None:
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(dict_name)
        self.detector_params = cv2.aruco.DetectorParameters()
        self.detector_params.minMarkerPerimeterRate = 0.045
        self.detector_params.errorCorrectionRate = 0.45
        self.detector_params.perspectiveRemovePixelPerCell = 6
        self.detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.detector_params)
        self.preprocess_config = preprocess_config or PreprocessConfig()

        # Consecutive-frame stability tracking (no fabricated confidence scores)
        self._consecutive_counts: Dict[int, int] = {}

    def reset_stability(self) -> None:
        self._consecutive_counts.clear()

    def detect_detailed(
        self,
        frame: np.ndarray,
        preprocess_config: Optional[PreprocessConfig] = None,
    ) -> DetectionResult:
        """
        Preprocess a BGR frame, detect DICT_4X4_50 markers, refine corners,
        compute centers & consecutive-frame stability, and annotate the frame.
        """
        cfg = preprocess_config or self.preprocess_config
        t0 = time.perf_counter()
        processed = preprocess_frame(frame, cfg)
        t1 = time.perf_counter()

        corners, ids, _rejected = self.detector.detectMarkers(processed)
        raw_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame

        # Multi-pass fallback under challenging lighting/glare if primary pass found nothing
        if (ids is None or len(ids) == 0) and cfg.mode != "grayscale":
            corners_g, ids_g, _ = self.detector.detectMarkers(raw_gray)
            if ids_g is not None and len(ids_g) > 0:
                corners, ids = corners_g, ids_g

        t2 = time.perf_counter()
        annotated = frame.copy()
        detections_by_id: Dict[int, MarkerDetection] = {}

        if ids is not None and len(ids) > 0:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.01)

            # Deduplicate same ID within a single frame by keeping largest perimeter
            best_per_id: Dict[int, Tuple[float, np.ndarray]] = {}
            for marker_corners, raw_id in zip(corners, ids.flatten()):
                vid = int(raw_id)
                pts = marker_corners.reshape((4, 2)).astype(np.float32)
                perim = float(cv2.arcLength(pts, True))
                if vid not in best_per_id or perim > best_per_id[vid][0]:
                    best_per_id[vid] = (perim, pts)

            seen_this_frame: Set[int] = set(best_per_id.keys())
            for vid in list(self._consecutive_counts.keys()):
                if vid not in seen_this_frame:
                    del self._consecutive_counts[vid]

            for vid in sorted(best_per_id.keys()):
                _, pts = best_per_id[vid]
                if cfg.refine_corners and raw_gray.ndim == 2:
                    refined = cv2.cornerSubPix(
                        raw_gray,
                        pts.reshape(-1, 1, 2),
                        winSize=(5, 5),
                        zeroZone=(-1, -1),
                        criteria=criteria,
                    )
                    pts = refined.reshape((4, 2))

                cx = float(np.mean(pts[:, 0]))
                cy = float(np.mean(pts[:, 1]))
                heading_deg, heading_ok = compute_marker_heading_2d_deg(pts)

                consec = self._consecutive_counts.get(vid, 0) + 1
                self._consecutive_counts[vid] = consec
                stability = min(1.0, consec / float(config.STABILITY_WINDOW_FRAMES))

                detections_by_id[vid] = MarkerDetection(
                    marker_id=vid,
                    corners=pts,
                    center=(cx, cy),
                    consecutive_frames=consec,
                    stability=stability,
                    angle_deg=heading_deg,
                    heading_valid=heading_ok,
                )

                # Draw polygon boundary, 4 corner points, center crosshair, 2D heading arrow, and ID+coords
                int_pts = np.round(pts).astype(int)
                cv2.polylines(annotated, [int_pts], True, (0, 220, 120), 2, cv2.LINE_AA)
                for c_idx, (px, py) in enumerate(int_pts):
                    corner_col = (0, 165, 255) if c_idx == 0 else (255, 200, 0)
                    cv2.circle(annotated, (int(px), int(py)), 4, corner_col, -1, cv2.LINE_AA)

                icx, icy = int(round(cx)), int(round(cy))
                cv2.circle(annotated, (icx, icy), 5, (0, 255, 255), -1, cv2.LINE_AA)
                cv2.drawMarker(annotated, (icx, icy), (0, 0, 0), cv2.MARKER_CROSS, 12, 1)
                if heading_ok:
                    rad_h = math.radians(heading_deg)
                    hx = int(round(cx + 22.0 * math.cos(rad_h)))
                    hy = int(round(cy - 22.0 * math.sin(rad_h)))
                    cv2.arrowedLine(annotated, (icx, icy), (hx, hy), (255, 190, 40), 2, tipLength=0.35)

                label = f"ID:{vid:02d} ({icx},{icy}) {heading_deg:+.0f}d Stab:{int(stability * 100)}%"
                label_pos = (max(10, int_pts[0][0]), max(25, int_pts[0][1] - 10))
                cv2.putText(annotated, label, label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(annotated, label, label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 130), 2, cv2.LINE_AA)
        else:
            self._consecutive_counts.clear()

        detections = [detections_by_id[k] for k in sorted(detections_by_id.keys())]
        detected_ids = [d.marker_id for d in detections]

        return DetectionResult(
            annotated_frame=annotated,
            processed_gray=processed,
            detections=detections,
            detected_ids=detected_ids,
            preprocess_mode=cfg.mode,
            preprocess_ms=(t1 - t0) * 1000.0,
            detect_ms=(t2 - t1) * 1000.0,
            total_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def detect(self, frame: np.ndarray) -> Tuple[np.ndarray, List[int]]:
        """Backward-compatible wrapper returning (annotated_frame, sorted_detected_ids)."""
        res = self.detect_detailed(frame)
        return res.annotated_frame, res.detected_ids


def open_webcam(
    camera_index: int = config.CAMERA_INDEX,
    width: int = config.FRAME_WIDTH,
    height: int = config.FRAME_HEIGHT,
) -> cv2.VideoCapture:
    """Open the laptop webcam with Windows-friendly backend fallback."""
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(camera_index)
    else:
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam at index {camera_index}. "
            "Check that no other app is using the camera and permissions are enabled."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def draw_hud(
    frame: np.ndarray,
    visible_ids: List[int],
    registered_ids: Set[int],
    mode: str,
    side_by_side: bool,
) -> None:
    """Draw status banner at the top of the webcam window."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], 68), (15, 20, 30), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    visible_text = ", ".join(f"{vid:02d}" for vid in visible_ids) if visible_ids else "None"
    reg_text = ", ".join(f"{vid:02d}" for vid in sorted(registered_ids)) if registered_ids else "None"

    cv2.putText(
        frame,
        f"Visible: {visible_text}  |  Registered ({len(registered_ids)}): {reg_text}  |  Preproc: {mode.upper()}",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"[P] Cycle Preprocess  |  [V] Side-by-Side ({'ON' if side_by_side else 'OFF'})  |  [R] Reset  |  [Q] Quit",
        (12, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (160, 225, 255),
        1,
        cv2.LINE_AA,
    )


def run_webcam_detector(
    camera_index: int = config.CAMERA_INDEX,
    on_vehicle_registered: Optional[Callable[[int], None]] = None,
) -> Set[int]:
    """Start the real-time webcam ArUco detector with preprocessing comparison."""
    mode_idx = PREPROCESS_MODES.index(config.PREPROCESS_DEFAULT_MODE)
    prep_cfg = PreprocessConfig(mode=PREPROCESS_MODES[mode_idx])
    detector = VehicleMarkerDetector(preprocess_config=prep_cfg)
    registered_vehicles: Set[int] = set()
    side_by_side = False

    cap = open_webcam(camera_index=camera_index)
    print("Webcam detector started. Press [P] cycle preprocessing, [V] Original vs Processed, [R] reset, [Q] quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Warning: Failed to grab frame from webcam.")
                break

            res = detector.detect_detailed(frame, prep_cfg)
            for det in res.detections:
                if det.marker_id not in registered_vehicles:
                    registered_vehicles.add(det.marker_id)
                    c0 = det.corners[0]
                    print(
                        f"[REGISTERED] Vehicle ID {det.marker_id:02d} "
                        f"center=({det.center[0]:.1f},{det.center[1]:.1f}) "
                        f"TL=({c0[0]:.1f},{c0[1]:.1f})"
                    )
                    if on_vehicle_registered is not None:
                        on_vehicle_registered(det.marker_id)

            display_frame = res.annotated_frame
            if side_by_side:
                display_frame = build_comparison_view(frame, res.processed_gray, prep_cfg.mode)
                display_frame = cv2.resize(display_frame, (1280, 400))

            draw_hud(display_frame, res.detected_ids, registered_vehicles, prep_cfg.mode, side_by_side)
            cv2.imshow(config.WINDOW_TITLE, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            elif key == ord("r"):
                registered_vehicles.clear()
                detector.reset_stability()
                print("[RESET] Cleared registered vehicles list.")
            elif key == ord("p"):
                mode_idx = (mode_idx + 1) % len(PREPROCESS_MODES)
                prep_cfg.mode = PREPROCESS_MODES[mode_idx]
                print(f"[PREPROCESS] Switched mode to: {prep_cfg.mode}")
            elif key == ord("v"):
                side_by_side = not side_by_side
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return registered_vehicles


def run_image_check(image_path: Path, show_window: bool = True) -> List[int]:
    """Detect ArUco markers in a single image file (offline verification)."""
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise FileNotFoundError(f"Could not read image file: {image_path}")

    detector = VehicleMarkerDetector()
    res = detector.detect_detailed(frame)

    if res.detected_ids:
        print(f"Detected Vehicle ID(s) in {image_path.name}: {res.detected_ids}")
        for d in res.detections:
            print(f"  ID {d.marker_id:02d} -> center=({d.center[0]:.1f}, {d.center[1]:.1f}), stability={d.stability:.2f}")
    else:
        print(f"No ArUco markers detected in {image_path.name}.")

    if show_window:
        cv2.imshow("Image Marker Check (Press any key to close)", res.annotated_frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return res.detected_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect vehicle ArUco markers (DICT_4X4_50) with configurable preprocessing."
    )
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--mode", choices=PREPROCESS_MODES, default=config.PREPROCESS_DEFAULT_MODE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.image is not None:
        run_image_check(args.image, show_window=not args.no_gui)
    else:
        run_webcam_detector(camera_index=args.camera)


if __name__ == "__main__":
    main()
