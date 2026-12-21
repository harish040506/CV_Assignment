"""
Optical Flow & Background Subtraction Motion Analysis Module.

Implements two classical Computer Vision motion pipelines:
  1. Lucas-Kanade sparse optical flow (Shi-Tomasi corners + calcOpticalFlowPyrLK)
     for motion vector visualization, magnitude/direction estimation, and
     comparison against tracked ArUco marker displacements.
  2. MOG2 background subtraction + morphological noise filtering + contour
     filtering for foreground moving-region detection without false identity
     claims or global lighting-flip false positives.
"""

from dataclasses import dataclass, field
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.marker_detector import MarkerDetection


@dataclass
class MotionAnalysisResult:
    """Per-frame optical flow and background-subtraction analysis outputs."""

    flow_points_prev: np.ndarray
    flow_points_curr: np.ndarray
    mean_magnitude_px: float
    mean_direction_deg: Optional[float]
    num_flow_features: int
    foreground_mask: np.ndarray
    moving_regions: List[Tuple[int, int, int, int]]
    foreground_ratio: float
    flow_vis: np.ndarray
    marker_flow_comparisons: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    elapsed_ms: float = 0.0


class MotionAnalyzer:
    """Combines Lucas-Kanade optical flow and MOG2 foreground segmentation."""

    def __init__(
        self,
        max_corners: int = 150,
        min_contour_area: int = 600,
        redetect_interval: int = 12,
    ) -> None:
        self.max_corners = max_corners
        self.min_contour_area = min_contour_area
        self.redetect_interval = redetect_interval

        self._prev_gray: Optional[np.ndarray] = None
        self._prev_pts: Optional[np.ndarray] = None
        self._frame_count: int = 0
        self._prev_marker_centers: Dict[int, Tuple[float, float]] = {}

        self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=28, detectShadows=True
        )
        self._morph_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._morph_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_pts = None
        self._frame_count = 0
        self._prev_marker_centers.clear()
        self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=28, detectShadows=True
        )

    def _detect_features(self, gray: np.ndarray) -> Optional[np.ndarray]:
        return cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_corners,
            qualityLevel=0.04,
            minDistance=12,
            blockSize=7,
        )

    def analyze(
        self,
        frame: np.ndarray,
        detections: Optional[List[MarkerDetection]] = None,
        learning_rate: Optional[float] = None,
    ) -> MotionAnalysisResult:
        """
        Run Lucas-Kanade optical flow and MOG2 background subtraction on frame.
        """
        t0 = time.perf_counter()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame.copy()
        blur_gray = cv2.GaussianBlur(gray, (5, 5), 0)
        h, w = gray.shape[:2]
        frame_area = float(h * w)

        # 1. Background Subtraction (MOG2) + Morphological Filtering
        # Fast initial learning during first 8 frames, then slow adaptation so stopped vehicles stay visible
        lr = (-1.0 if self._frame_count < 8 else 0.002) if learning_rate is None else float(learning_rate)
        raw_fg = self._bg_subtractor.apply(blur_gray, learningRate=lr)
        # Keep confident foreground only (value 255; shadow pixels are 127)
        _, fg_binary = cv2.threshold(raw_fg, 250, 255, cv2.THRESH_BINARY)
        fg_clean = cv2.morphologyEx(fg_binary, cv2.MORPH_OPEN, self._morph_open)
        fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, self._morph_close)

        contours, _ = cv2.findContours(fg_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        moving_regions: List[Tuple[int, int, int, int]] = []
        valid_fg_area = 0.0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_contour_area:
                continue
            # Reject global auto-exposure / lighting jumps covering >65% of the view
            if area > 0.65 * frame_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            moving_regions.append((int(x), int(y), int(bw), int(bh)))
            valid_fg_area += area

        # If global illumination jump occurred, clear unstable mask regions
        if len(contours) > 0 and valid_fg_area == 0.0 and cv2.countNonZero(fg_clean) > 0.65 * frame_area:
            fg_clean[:] = 0

        fg_ratio = valid_fg_area / max(1.0, frame_area)

        # 2. Lucas-Kanade Optical Flow
        good_prev = np.zeros((0, 2), dtype=np.float32)
        good_curr = np.zeros((0, 2), dtype=np.float32)
        mean_mag = 0.0
        mean_dir: Optional[float] = None

        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            if (
                self._prev_pts is None
                or len(self._prev_pts) < 15
                or self._frame_count % self.redetect_interval == 0
            ):
                self._prev_pts = self._detect_features(self._prev_gray)

            if self._prev_pts is not None and len(self._prev_pts) > 0:
                next_pts, status, _err = cv2.calcOpticalFlowPyrLK(
                    self._prev_gray,
                    gray,
                    self._prev_pts,
                    None,
                    winSize=(15, 15),
                    maxLevel=2,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
                )
                if next_pts is not None and status is not None:
                    mask_ok = status.flatten() == 1
                    p0 = self._prev_pts[mask_ok].reshape(-1, 2)
                    p1 = next_pts[mask_ok].reshape(-1, 2)

                    if len(p0) > 0:
                        diffs = p1 - p0
                        mags = np.linalg.norm(diffs, axis=1)
                        # Reject extreme outlier jumps (>120 px/frame)
                        inlier = mags <= 120.0
                        good_prev = p0[inlier]
                        good_curr = p1[inlier]
                        inlier_mags = mags[inlier]
                        inlier_diffs = diffs[inlier]

                        if len(inlier_mags) > 0:
                            active = inlier_mags >= 0.4
                            mean_mag = float(np.mean(inlier_mags))
                            if np.any(active):
                                avg_dx = float(np.mean(inlier_diffs[active, 0]))
                                avg_dy = float(np.mean(inlier_diffs[active, 1]))
                                if math.hypot(avg_dx, avg_dy) >= 0.4:
                                    mean_dir = math.degrees(math.atan2(avg_dy, avg_dx))

                        self._prev_pts = good_curr.reshape(-1, 1, 2) if len(good_curr) > 0 else None
        else:
            self._prev_pts = self._detect_features(gray)

        # 3. Compare optical flow displacement inside each marker ROI with ArUco displacement
        comparisons: Dict[int, Tuple[float, float]] = {}
        if detections:
            for det in detections:
                prev_c = self._prev_marker_centers.get(det.marker_id)
                marker_disp = (
                    math.hypot(det.center[0] - prev_c[0], det.center[1] - prev_c[1])
                    if prev_c is not None
                    else 0.0
                )
                self._prev_marker_centers[det.marker_id] = det.center

                local_flow_disp = 0.0
                if len(good_prev) > 0:
                    x0, y0 = np.min(det.corners, axis=0) - 10.0
                    x1, y1 = np.max(det.corners, axis=0) + 10.0
                    inside = (
                        (good_curr[:, 0] >= x0)
                        & (good_curr[:, 0] <= x1)
                        & (good_curr[:, 1] >= y0)
                        & (good_curr[:, 1] <= y1)
                    )
                    if np.any(inside):
                        local_mags = np.linalg.norm(good_curr[inside] - good_prev[inside], axis=1)
                        local_flow_disp = float(np.mean(local_mags))
                comparisons[det.marker_id] = (marker_disp, local_flow_disp)

        # 4. Build optical-flow & contour visualization frame
        vis = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        for rx, ry, rw, rh in moving_regions:
            cv2.rectangle(vis, (rx, ry), (rx + rw, ry + rh), (255, 165, 30), 2)

        for p0, p1 in zip(good_prev, good_curr):
            x0, y0 = int(round(p0[0])), int(round(p0[1]))
            x1, y1 = int(round(p1[0])), int(round(p1[1]))
            cv2.circle(vis, (x1, y1), 2, (0, 235, 140), -1)
            if math.hypot(x1 - x0, y1 - y0) >= 0.8:
                cv2.arrowedLine(vis, (x0, y0), (x1, y1), (0, 255, 220), 1, tipLength=0.35)

        dir_txt = f"{mean_dir:.0f}deg" if mean_dir is not None else "--"
        hud = f"Flow: {len(good_curr)}pts | Mag:{mean_mag:.1f}px | Dir:{dir_txt} | FG Regions:{len(moving_regions)}"
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 30), (15, 20, 30), -1)
        cv2.putText(vis, hud, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 235, 200), 1, cv2.LINE_AA)

        self._prev_gray = gray
        self._frame_count += 1

        return MotionAnalysisResult(
            flow_points_prev=good_prev,
            flow_points_curr=good_curr,
            mean_magnitude_px=mean_mag,
            mean_direction_deg=mean_dir,
            num_flow_features=len(good_curr),
            foreground_mask=fg_clean,
            moving_regions=moving_regions,
            foreground_ratio=fg_ratio,
            flow_vis=vis,
            marker_flow_comparisons=comparisons,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
