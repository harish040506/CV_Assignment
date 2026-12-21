"""
Aerial Image Acquisition, Validation & Asset Management Module.

Manages importing real aerial parking facility photographs, validating image
resolution/format/suitability, preserving the original photograph unchanged,
and storing license & provenance metadata.
"""

from dataclasses import dataclass
from datetime import datetime
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


@dataclass
class AerialImageInfo:
    """Validated metadata for the loaded aerial parking photograph."""

    path: Path
    width: int
    height: int
    aspect_ratio: float
    sharpness_laplacian_var: float
    source_name: str
    license_name: str
    is_valid: bool
    message: str


def validate_aerial_image(image_path: Path) -> Tuple[bool, Optional[np.ndarray], str]:
    """Load an aerial image and check resolution and contrast suitability."""
    if not image_path.exists():
        return False, None, f"Aerial image not found at: {image_path}"
    img = cv2.imread(str(image_path))
    if img is None or img.size == 0:
        return False, None, f"Failed to decode image file: {image_path}"
    h, w = img.shape[:2]
    if w < 640 or h < 420:
        return False, img, f"Resolution too low ({w}x{h}); require >= 640x420 for individual stalls."
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if float(np.std(gray)) < 8.0:
        return False, img, "Image appears blank or near-uniform; cannot detect parking infrastructure."
    return True, img, f"Valid aerial photograph ({w}x{h})"


def import_aerial_image(
    source_path: Path,
    source_name: str = "User-imported aerial photograph",
    license_name: str = "User-provided / verify usage rights",
    source_url: str = "",
    dest_path: Path = config.AERIAL_ORIGINAL_FILE,
    meta_path: Path = config.AERIAL_SOURCE_META_FILE,
    max_width: int = 1920,
) -> AerialImageInfo:
    """
    Import and validate an external aerial parking image without altering the
    caller's original source file, storing a working original copy and provenance JSON.
    """
    ok, img, msg = validate_aerial_image(source_path)
    if not ok or img is None:
        raise ValueError(msg)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = img.shape[:2]

    if w > max_width:
        scale = max_width / float(w)
        working = cv2.resize(img, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(str(dest_path), working, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"Could not write aerial image to {dest_path}")
        wh, ww = working.shape[:2]
    else:
        if source_path.resolve() != dest_path.resolve():
            shutil.copy2(source_path, dest_path)
        ww, wh = w, h

    saved = cv2.imread(str(dest_path))
    assert saved is not None
    sharpness = float(cv2.Laplacian(cv2.cvtColor(saved, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())

    meta: Dict[str, object] = {
        "source_name": source_name,
        "source_url": source_url,
        "license": license_name,
        "imported_from": str(source_path),
        "imported_at": datetime.now().isoformat(timespec="seconds"),
        "original_source_dimensions": [int(w), int(h)],
        "working_original_dimensions": [int(ww), int(wh)],
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return AerialImageInfo(
        path=dest_path,
        width=ww,
        height=wh,
        aspect_ratio=round(ww / max(1.0, float(wh)), 4),
        sharpness_laplacian_var=round(sharpness, 2),
        source_name=source_name,
        license_name=license_name,
        is_valid=True,
        message=f"Imported aerial image {dest_path.name} ({ww}x{wh})",
    )


def get_aerial_image_info(
    original_path: Path = config.AERIAL_ORIGINAL_FILE,
    meta_path: Path = config.AERIAL_SOURCE_META_FILE,
) -> AerialImageInfo:
    """Inspect the active aerial original image and saved provenance metadata."""
    ok, img, msg = validate_aerial_image(original_path)
    src_name = "Unknown source"
    lic = "Unspecified"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            src_name = str(meta.get("source_name", src_name))
            lic = str(meta.get("license", lic))
        except Exception:
            pass

    if not ok or img is None:
        return AerialImageInfo(
            path=original_path,
            width=0,
            height=0,
            aspect_ratio=0.0,
            sharpness_laplacian_var=0.0,
            source_name=src_name,
            license_name=lic,
            is_valid=False,
            message=msg,
        )

    h, w = img.shape[:2]
    sharp = float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    return AerialImageInfo(
        path=original_path,
        width=w,
        height=h,
        aspect_ratio=round(w / max(1.0, float(h)), 4),
        sharpness_laplacian_var=round(sharp, 2),
        source_name=src_name,
        license_name=lic,
        is_valid=True,
        message=msg,
    )


def load_aerial_copy(path: Path = config.AERIAL_ORIGINAL_FILE) -> np.ndarray:
    """Load a copy of an aerial image for non-destructive processing."""
    ok, img, msg = validate_aerial_image(path)
    if not ok or img is None:
        raise FileNotFoundError(msg)
    return img.copy()


def browse_aerial_image_dialog() -> Optional[Path]:
    """Open a native OS file picker dialog to browse and select an aerial image."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        selected = filedialog.askopenfilename(
            title="Select Aerial Parking Photograph",
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"),
                ("All Files", "*.*"),
            ],
        )
        root.destroy()
        return Path(selected) if selected else None
    except Exception as exc:
        print(f"  [WARN] Native file browser unavailable ({exc}).")
        return None


def show_aerial_preview(
    image_bgr: np.ndarray,
    title: str = "Aerial Photograph Preview (Press ENTER/SPACE to Continue, Q/ESC to Cancel)",
    info_lines: Optional[Sequence[str]] = None,
) -> bool:
    """Display an image preview banner with dimensions & suitability; return True if confirmed."""
    h, w = image_bgr.shape[:2]
    max_w, max_h = 1100, 680
    scale = min(max_w / float(max(1, w)), max_h / float(max(1, h)), 1.0)
    disp_w, disp_h = max(320, int(round(w * scale))), max(220, int(round(h * scale)))
    resized = cv2.resize(image_bgr, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

    header_h = 68
    canvas = np.full((disp_h + header_h, disp_w, 3), (14, 21, 36), dtype=np.uint8)
    canvas[header_h:, :] = resized

    lines = list(info_lines) if info_lines else [
        f"Resolution: {w} x {h} px | Aspect Ratio: {w / max(1.0, float(h)):.2f}",
        "Suitability: Valid aerial image | Press [ENTER]/[SPACE] to confirm or [Q]/[ESC] to cancel",
    ]
    for idx, line in enumerate(lines[:2]):
        col = (0, 230, 255) if idx == 0 else (210, 224, 240)
        cv2.putText(canvas, line, (14, 26 + idx * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, col, 1, cv2.LINE_AA)

    cv2.imshow(title, canvas)
    try:
        while True:
            key = cv2.waitKey(25) & 0xFF
            if key in (ord("q"), 27):
                return False
            if key in (13, 10, 32, ord("c"), ord("y")):
                return True
            try:
                if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    return True
            except Exception:
                return True
    finally:
        cv2.destroyAllWindows()


def archive_facility_configuration(
    archive_root: Optional[Path] = None,
    files_to_save: Optional[Sequence[Path]] = None,
) -> Optional[Path]:
    """Snapshot previous aerial photo & facility JSONs so switching photos never loses them."""
    candidates: List[Path] = list(
        files_to_save
        if files_to_save is not None
        else (
            config.AERIAL_ORIGINAL_FILE,
            config.AERIAL_ARUCO_FILE,
            config.AERIAL_AOI_FILE,
            config.AERIAL_SOURCE_META_FILE,
            config.AOI_CONFIG_FILE,
            config.PARKING_LAYOUT_FILE,
            config.ROAD_NETWORK_FILE,
            config.FACILITY_META_FILE,
        )
    )
    existing = [p for p in candidates if p.exists() and p.is_file()]
    if not existing:
        return None
    root = archive_root or (config.FACILITY_DATA_DIR / "preserved_configurations")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
    snap_dir = root / f"snapshot_{stamp}"
    snap_dir.mkdir(parents=True, exist_ok=True)
    for src in existing:
        shutil.copy2(src, snap_dir / src.name)
    return snap_dir


def clear_derived_facility_files(
    derived_files: Optional[Sequence[Path]] = None,
) -> None:
    """Remove derived AOI/ArUco/layout/road artifacts so a new photo never reuses old data."""
    targets = list(
        derived_files
        if derived_files is not None
        else (
            config.AERIAL_ARUCO_FILE,
            config.AERIAL_AOI_FILE,
            config.AOI_CONFIG_FILE,
            config.PARKING_LAYOUT_FILE,
            config.ROAD_NETWORK_FILE,
            config.FACILITY_META_FILE,
        )
    )
    for p in targets:
        if p.exists() and p.is_file():
            p.unlink()
