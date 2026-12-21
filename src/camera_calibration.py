"""
Chessboard-Based Camera Calibration Module.

Acquires chessboard frames (live webcam or image folder), detects and refines
internal chessboard corners with subpixel accuracy, estimates the camera
intrinsic matrix and distortion coefficients, computes RMS reprojection error,
validates calibration quality, and saves/loads calibration parameters.
"""

from dataclasses import dataclass
from datetime import datetime
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.marker_detector import open_webcam


@dataclass
class CalibrationResult:
    """Validated camera intrinsic and distortion calibration parameters."""

    camera_matrix: np.ndarray       # Shape (3, 3), float64
    dist_coeffs: np.ndarray         # Shape (1, N) or (N,), float64
    reprojection_error: float       # Mean RMS reprojection error in pixels
    image_size: Tuple[int, int]     # (width, height)
    board_size: Tuple[int, int]     # (cols, rows) internal corners
    square_size_m: float
    num_images: int
    calibrated_at: str


class CameraCalibrator:
    """Performs chessboard camera calibration and parameter persistence."""

    def __init__(
        self,
        board_size: Tuple[int, int] = config.CHESSBOARD_SIZE,
        square_size_m: float = config.CHESSBOARD_SQUARE_SIZE_M,
    ) -> None:
        self.board_size = board_size
        self.square_size_m = square_size_m

    @staticmethod
    def build_object_points(
        board_size: Tuple[int, int], square_size_m: float
    ) -> np.ndarray:
        """Build 3D planar chessboard corner coordinates (Z=0) in meters."""
        cols, rows = board_size
        objp = np.zeros((rows * cols, 3), dtype=np.float32)
        objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
        objp *= float(square_size_m)
        return objp

    def detect_chessboard_corners(
        self, frame: np.ndarray
    ) -> Tuple[bool, Optional[np.ndarray], np.ndarray]:
        """
        Detect chessboard corners in a BGR or grayscale frame and refine them
        to subpixel accuracy via cv2.cornerSubPix().
        """
        vis = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame

        flags = (
            cv2.CALIB_CB_ADAPTIVE_THRESH
            | cv2.CALIB_CB_NORMALIZE_IMAGE
            | cv2.CALIB_CB_FAST_CHECK
        )
        found, corners = cv2.findChessboardCorners(gray, self.board_size, flags)

        if not found or corners is None:
            return False, None, vis

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        cv2.drawChessboardCorners(vis, self.board_size, refined, found)
        return True, refined, vis

    @staticmethod
    def compute_reprojection_error(
        obj_points: Sequence[np.ndarray],
        img_points: Sequence[np.ndarray],
        rvecs: Sequence[np.ndarray],
        tvecs: Sequence[np.ndarray],
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
    ) -> float:
        """Compute mean RMS reprojection error (in pixels) across all views."""
        total_sq_error = 0.0
        total_points = 0
        for objp, imgp, rvec, tvec in zip(obj_points, img_points, rvecs, tvecs):
            projected, _ = cv2.projectPoints(objp, rvec, tvec, camera_matrix, dist_coeffs)
            err = cv2.norm(imgp, projected, cv2.NORM_L2)
            total_sq_error += err * err
            total_points += len(objp)
        if total_points == 0:
            return float("inf")
        return float(np.sqrt(total_sq_error / total_points))

    @staticmethod
    def validate_calibration(result: CalibrationResult) -> Tuple[bool, str]:
        """Validate matrix shapes, focal lengths, and reprojection error."""
        if result.camera_matrix.shape != (3, 3):
            return False, f"Invalid camera matrix shape: {result.camera_matrix.shape}"
        if not np.all(np.isfinite(result.camera_matrix)) or not np.all(np.isfinite(result.dist_coeffs)):
            return False, "Calibration matrices contain non-finite values."

        fx = float(result.camera_matrix[0, 0])
        fy = float(result.camera_matrix[1, 1])
        if fx <= 0 or fy <= 0:
            return False, f"Invalid focal lengths: fx={fx:.2f}, fy={fy:.2f}"
        if not np.isfinite(result.reprojection_error) or result.reprojection_error > 5.0:
            return False, f"Reprojection error too high ({result.reprojection_error:.3f} px)."

        return True, f"Valid calibration (RMS reprojection error = {result.reprojection_error:.3f} px)"

    def calibrate_from_images(
        self,
        images: Sequence[np.ndarray],
        min_views: int = 3,
    ) -> CalibrationResult:
        """Calibrate camera intrinsics from a sequence of chessboard frames."""
        if not images:
            raise ValueError("No images provided for camera calibration.")

        objp_template = self.build_object_points(self.board_size, self.square_size_m)
        obj_points: List[np.ndarray] = []
        img_points: List[np.ndarray] = []
        image_size: Optional[Tuple[int, int]] = None

        for frame in images:
            h, w = frame.shape[:2]
            if image_size is None:
                image_size = (w, h)
            elif image_size != (w, h):
                raise ValueError(f"Inconsistent image sizes in calibration set: {image_size} vs {(w, h)}")

            found, corners, _ = self.detect_chessboard_corners(frame)
            if found and corners is not None:
                obj_points.append(objp_template)
                img_points.append(corners)

        if len(obj_points) < min_views or image_size is None:
            raise RuntimeError(
                f"Calibration failed: found valid chessboard in {len(obj_points)} image(s), "
                f"but at least {min_views} distinct views are required."
            )

        rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
            obj_points, img_points, image_size, None, None
        )
        reproj_err = self.compute_reprojection_error(
            obj_points, img_points, rvecs, tvecs, camera_matrix, dist_coeffs
        )

        result = CalibrationResult(
            camera_matrix=np.asarray(camera_matrix, dtype=np.float64),
            dist_coeffs=np.asarray(dist_coeffs, dtype=np.float64),
            reprojection_error=float(reproj_err if np.isfinite(reproj_err) else rms),
            image_size=image_size,
            board_size=self.board_size,
            square_size_m=self.square_size_m,
            num_images=len(obj_points),
            calibrated_at=datetime.now().isoformat(timespec="seconds"),
        )

        ok, msg = self.validate_calibration(result)
        if not ok:
            raise RuntimeError(f"Calibration validation failed: {msg}")
        return result


def undistort_frame(frame: np.ndarray, calibration: CalibrationResult) -> np.ndarray:
    """Apply camera matrix and distortion coefficients to undistort an image."""
    h, w = frame.shape[:2]
    new_mtx, roi = cv2.getOptimalNewCameraMatrix(
        calibration.camera_matrix,
        calibration.dist_coeffs,
        (w, h),
        alpha=1.0,
        newImgSize=(w, h),
    )
    undistorted = cv2.undistort(
        frame, calibration.camera_matrix, calibration.dist_coeffs, None, new_mtx
    )
    x, y, rw, rh = roi
    if rw > 0 and rh > 0:
        undistorted = undistorted[y : y + rh, x : x + rw]
        undistorted = cv2.resize(undistorted, (w, h))
    return undistorted


def build_undistort_comparison(
    frame: np.ndarray, calibration: CalibrationResult
) -> np.ndarray:
    """Build a side-by-side Original vs Undistorted comparison image."""
    undist = undistort_frame(frame, calibration)
    left = frame.copy()
    right = undist.copy()
    for img, lbl in [(left, "Original (Distorted)"), (right, "Undistorted (Calibrated)")]:
        cv2.rectangle(img, (8, 8), (275, 36), (15, 20, 30), -1)
        cv2.putText(img, lbl, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 230, 255), 2, cv2.LINE_AA)
    return np.hstack([left, right])


def save_calibration(
    result: CalibrationResult, path: Path = config.CALIBRATION_FILE
) -> Path:
    """Save CalibrationResult to JSON on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "camera_matrix": result.camera_matrix.tolist(),
        "dist_coeffs": result.dist_coeffs.tolist(),
        "reprojection_error": float(result.reprojection_error),
        "image_size": list(result.image_size),
        "board_size": list(result.board_size),
        "square_size_m": float(result.square_size_m),
        "num_images": int(result.num_images),
        "calibrated_at": result.calibrated_at,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_calibration(path: Path = config.CALIBRATION_FILE) -> Optional[CalibrationResult]:
    """Load saved CalibrationResult from disk, or return None if missing/invalid."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        result = CalibrationResult(
            camera_matrix=np.asarray(data["camera_matrix"], dtype=np.float64),
            dist_coeffs=np.asarray(data["dist_coeffs"], dtype=np.float64),
            reprojection_error=float(data["reprojection_error"]),
            image_size=(int(data["image_size"][0]), int(data["image_size"][1])),
            board_size=(int(data["board_size"][0]), int(data["board_size"][1])),
            square_size_m=float(data["square_size_m"]),
            num_images=int(data["num_images"]),
            calibrated_at=str(data.get("calibrated_at", "")),
        )
        ok, _ = CameraCalibrator.validate_calibration(result)
        return result if ok else None
    except Exception:
        return None


def run_interactive_calibration(
    camera_index: int = config.CAMERA_INDEX,
    board_size: Tuple[int, int] = config.CHESSBOARD_SIZE,
    square_size_m: float = config.CHESSBOARD_SQUARE_SIZE_M,
    target_views: int = 12,
    save_path: Path = config.CALIBRATION_FILE,
) -> Optional[CalibrationResult]:
    """
    Interactive webcam chessboard calibration utility.

    Instructions:
    - Print or display a standard 9x6 internal-corner chessboard pattern.
    - Hold it at different angles, tilts, and distances in front of the webcam.
    - Press [SPACE] or [C] whenever corners turn colored to capture a view.
    - Capture at least 8 views (12 recommended), then press [ENTER] to calibrate,
      or [Q] / [ESC] to cancel.
    """
    calibrator = CameraCalibrator(board_size=board_size, square_size_m=square_size_m)
    captured_frames: List[np.ndarray] = []

    print("\n--- Camera Calibration Utility ---")
    print(f"Expected chessboard internal corners: {board_size[0]}x{board_size[1]} (square={square_size_m*100:.1f} cm)")
    print("Controls: [SPACE / C] Capture valid frame | [ENTER] Run calibration | [Q / ESC] Cancel")

    cap = open_webcam(camera_index=camera_index)
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Warning: Failed to grab webcam frame.")
                break

            found, _corners, vis = calibrator.detect_chessboard_corners(frame)
            status_col = (0, 230, 120) if found else (0, 140, 255)
            status_txt = "Chessboard DETECTED - Press SPACE/C to capture" if found else "Searching for chessboard..."

            cv2.rectangle(vis, (0, 0), (vis.shape[1], 68), (15, 20, 30), -1)
            cv2.putText(
                vis,
                f"Captured: {len(captured_frames)}/{target_views}  |  {status_txt}",
                (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                status_col,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                vis,
                "[SPACE/C] Capture   [ENTER] Calibrate (min 6 views)   [Q] Cancel",
                (14, 54),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (200, 220, 240),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow("Camera Calibration - Chessboard Capture", vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                print("Calibration cancelled.")
                return None
            elif key in (ord(" "), ord("c")):
                if found:
                    captured_frames.append(frame.copy())
                    print(f"[CALIB] Captured view {len(captured_frames)}/{target_views}")
                else:
                    print("[CALIB] Chessboard not detected in current frame; move closer or reduce glare.")
            elif key in (13, 10):  # Enter
                if len(captured_frames) < 6:
                    print(f"[CALIB] Need at least 6 valid captures (currently {len(captured_frames)}).")
                else:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if len(captured_frames) < 6:
        print("Insufficient chessboard views captured. Calibration aborted.")
        return None

    try:
        result = calibrator.calibrate_from_images(captured_frames, min_views=6)
        save_calibration(result, save_path)
        print(f"\n[CALIBRATION SUCCESS] Saved to: {save_path}")
        print(f"  Images used:        {result.num_images}")
        print(f"  Reprojection Error: {result.reprojection_error:.4f} px")
        print(f"  Focal Lengths:      fx={result.camera_matrix[0,0]:.2f}, fy={result.camera_matrix[1,1]:.2f}")
        print(f"  Principal Point:    cx={result.camera_matrix[0,2]:.2f}, cy={result.camera_matrix[1,2]:.2f}")

        # Show undistorted visualization preview briefly on screen
        if captured_frames:
            comp = build_undistort_comparison(captured_frames[-1], result)
            comp_resized = cv2.resize(comp, (1280, 420))
            cv2.putText(
                comp_resized,
                "Press any key to finish calibration...",
                (16, 405),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 160),
                2,
            )
            cv2.imshow("Calibration Undistortion Check", comp_resized)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return result
    except Exception as exc:
        print(f"\n[CALIBRATION FAILED] {exc}")
        return None


if __name__ == "__main__":
    run_interactive_calibration()
