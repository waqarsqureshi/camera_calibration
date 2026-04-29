# -*- coding: utf-8 -*-
"""
generate_charuco_intrinsic.py
==============================
Generates a printable ChArUco board for camera intrinsics calibration.

WHY ChArUco over plain checkerboard for intrinsics?
  - Only SOME markers need to be visible per frame (partial detection)
  - Enables close-up, tilted, and partially-cropped captures
  - More varied poses -> better focal length / distortion estimation
  - Sub-pixel corner accuracy (same as checkerboard inner corners)

Output per run:
  1. ChArUco board PDF  (exact paper size, clean page – no annotations)
  2. Corner world-coordinate exports  (JSON + CSV)  in OpenCV format

Usage
-----
    cd byv
    C:\\Users\\waqarsqureshi\\miniconda3\\envs\\shadow_removal\\python.exe generate_charuco_intrinsic.py ^
        --paper A1 --squares-x 9 --squares-y 6 --landscape --square-size 0.08

    C:\\Users\\waqarsqureshi\\miniconda3\\envs\\shadow_removal\\python.exe generate_charuco_intrinsic.py ^
        --paper A3 --squares-x 7 --squares-y 5 --landscape

Optional flags:
    --paper        A4 / A3 / A2 / A1 / A0         [default: A4]
    --squares-x    number of squares along width   [default: 9]
    --squares-y    number of squares along height  [default: 6]
    --square-size  force square size in metres      (auto-computed if omitted)
    --margin       white border in mm               [default: 10]
    --dpi          raster resolution for PDF embed  [default: 300]
    --aruco-dict   ArUco dictionary name            [default: DICT_5X5_250]
    --landscape    swap width/height for landscape orientation
    --output       output folder                    [default: ./calibration_pattern]

OpenCV calibration snippet
--------------------------
After capturing 15-25 images of the board from varied poses:

    import cv2, numpy as np, glob

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250)
    board = cv2.aruco.CharucoBoard(
        (squares_x, squares_y), square_size_m, square_size_m * 0.75, aruco_dict
    )
    detector = cv2.aruco.CharucoDetector(board)

    all_corners, all_ids, img_size = [], [], None
    for path in glob.glob("frames/*.jpg"):
        img = cv2.imread(path)
        img_size = img.shape[:2][::-1]
        charuco_corners, charuco_ids, _, _ = detector.detectBoard(img)
        if charuco_ids is not None and len(charuco_ids) >= 6:
            all_corners.append(charuco_corners)
            all_ids.append(charuco_ids)

    ret, K, dist, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
        all_corners, all_ids, board, img_size, None, None
    )
    print(f"RMS reprojection error: {ret:.4f} px")
    print("Camera matrix K:\\n", K)
    print("Distortion coeffs:", dist.ravel())

Dependencies
------------
    pip install opencv-contrib-python reportlab numpy

"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas as rl_canvas

# ---------------------------------------------------------------------------
# Paper sizes  (width x height in mm, portrait orientation)
# ---------------------------------------------------------------------------
PAPER_SIZES_MM: dict[str, Tuple[float, float]] = {
    "A4": (210.0, 297.0),
    "A3": (297.0, 420.0),
    "A2": (420.0, 594.0),
    "A1": (594.0, 841.0),
    "A0": (841.0, 1189.0),
}

# ---------------------------------------------------------------------------
# ArUco dictionary map
# ---------------------------------------------------------------------------
ARUCO_DICTS: dict[str, int] = {
    "DICT_4X4_50":         cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100":        cv2.aruco.DICT_4X4_100,
    "DICT_5X5_50":         cv2.aruco.DICT_5X5_50,
    "DICT_5X5_100":        cv2.aruco.DICT_5X5_100,
    "DICT_5X5_250":        cv2.aruco.DICT_5X5_250,
    "DICT_6X6_250":        cv2.aruco.DICT_6X6_250,
    "DICT_7X7_250":        cv2.aruco.DICT_7X7_250,
    "DICT_ARUCO_ORIGINAL": cv2.aruco.DICT_ARUCO_ORIGINAL,
}

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

class BoardConfig:
    """Holds all dimensions needed to render and export a ChArUco board."""

    def __init__(self, squares_x, squares_y, width_mm, height_mm,
                 margin_mm, dpi, aruco_dict_name, output_dir):
        self.squares_x       = squares_x       # total squares along width
        self.squares_y       = squares_y       # total squares along height
        self.width_mm        = width_mm        # physical page width in mm
        self.height_mm       = height_mm       # physical page height in mm
        self.margin_mm       = margin_mm       # white border in mm
        self.dpi             = dpi             # raster DPI for board image
        self.aruco_dict_name = aruco_dict_name
        self.output_dir      = output_dir

        # Auto-compute square size from usable area, centred on page
        usable_w = width_mm  - 2 * margin_mm
        usable_h = height_mm - 2 * margin_mm
        self._square_size_mm = min(usable_w / squares_x, usable_h / squares_y)

    # --- square_size_mm: readable and writable ----------------------------
    def get_square_size_mm(self):
        return self._square_size_mm

    def set_square_size_mm(self, val):
        self._square_size_mm = val

    square_size_mm = property(get_square_size_mm, set_square_size_mm)

    # --- derived values ---------------------------------------------------
    def get_square_size_m(self):
        return self._square_size_mm / 1000.0

    def get_marker_size_m(self):
        # Standard ratio: marker = 75% of square
        return self.get_square_size_m() * 0.75

    def get_inner_corners_x(self):
        return self.squares_x - 1

    def get_inner_corners_y(self):
        return self.squares_y - 1

    def get_pattern_w_mm(self):
        return self.squares_x * self._square_size_mm

    def get_pattern_h_mm(self):
        return self.squares_y * self._square_size_mm

    def get_offset_x_mm(self):
        return (self.width_mm - self.get_pattern_w_mm()) / 2.0

    def get_offset_y_mm(self):
        return (self.height_mm - self.get_pattern_h_mm()) / 2.0

    def get_stem(self):
        return (f"charuco_intrinsic_{self.width_mm:.0f}x{self.height_mm:.0f}mm_"
                f"{self.squares_x}x{self.squares_y}sq_{self.aruco_dict_name}")

    square_size_m   = property(get_square_size_m)
    marker_size_m   = property(get_marker_size_m)
    inner_corners_x = property(get_inner_corners_x)
    inner_corners_y = property(get_inner_corners_y)
    pattern_w_mm    = property(get_pattern_w_mm)
    pattern_h_mm    = property(get_pattern_h_mm)
    offset_x_mm     = property(get_offset_x_mm)
    offset_y_mm     = property(get_offset_y_mm)
    stem            = property(get_stem)


# ---------------------------------------------------------------------------
# 1.  ChArUco board raster image
# ---------------------------------------------------------------------------
#
# PSEUDOCODE – render_charuco_image
# ----------------------------------
# Step 1:  Load the ArUco dictionary by name
# Step 2:  Create CharucoBoard (try OpenCV >= 4.7 API, fall back to legacy)
#            square_size = cfg.square_size_m
#            marker_size = square_size * 0.75  (standard 75% ratio)
# Step 3:  Convert physical page dimensions + margin to pixels using DPI
#            px = mm / 25.4 * dpi
# Step 4:  Call board.generateImage() at the computed pixel size
# Step 5:  Ensure the image is greyscale (single channel) for clean PDF embed
# Step 6:  Return (board_object, image_array) – board needed for coordinate export
# ---------------------------------------------------------------------------

def render_charuco_image(cfg: BoardConfig) -> Tuple[object, np.ndarray]:
    """Render the ChArUco board and return (board, greyscale_image)."""
    # Step 1: Load ArUco dictionary
    dict_id = ARUCO_DICTS.get(cfg.aruco_dict_name)
    if dict_id is None:
        raise ValueError(
            f"Unknown ArUco dictionary '{cfg.aruco_dict_name}'. "
            f"Choose from: {list(ARUCO_DICTS)}"
        )
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)

    # Step 2: Create CharucoBoard – try OpenCV >= 4.7 API first, fall back to legacy
    sq_m = cfg.square_size_m
    mk_m = cfg.marker_size_m
    try:
        board = cv2.aruco.CharucoBoard(
            (cfg.squares_x, cfg.squares_y),
            sq_m, mk_m,
            aruco_dict,
        )
    except (AttributeError, TypeError):
        board = cv2.aruco.CharucoBoard_create(  # type: ignore[attr-defined]
            cfg.squares_x, cfg.squares_y,
            sq_m, mk_m,
            aruco_dict,
        )

    # Step 3: Compute pixel dimensions from physical size and DPI
    px_w      = int(round(cfg.width_mm  / 25.4 * cfg.dpi))
    px_h      = int(round(cfg.height_mm / 25.4 * cfg.dpi))
    margin_px = int(round(cfg.margin_mm / 25.4 * cfg.dpi))

    # Step 4: Rasterise the board
    img = board.generateImage((px_w, px_h), marginSize=margin_px, borderBits=1)

    # Step 5: Ensure greyscale (generateImage may return grey or RGB depending on version)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    return board, img


# ---------------------------------------------------------------------------
# 2.  PDF generation
# ---------------------------------------------------------------------------
#
# PSEUDOCODE – generate_charuco_pdf
# -----------------------------------
# Step 1:  Convert page size from mm to PDF points
# Step 2:  Create reportlab Canvas with exact page size
# Step 3:  Fill page white
# Step 4:  Encode greyscale image as PNG bytes -> wrap in BytesIO
# Step 5:  Draw image stretched to exact page dimensions
#          (the image was rendered at exactly this physical size, so no distortion)
# Step 6:  Call showPage() + save()
# ---------------------------------------------------------------------------

def generate_charuco_pdf(cfg: BoardConfig, img: np.ndarray, out_path: Path) -> None:
    """Write a PDF with the ChArUco board at exact physical page dimensions."""
    import PIL.Image as _pil
    # Large images at 300 DPI can exceed PIL's decompression-bomb limit.
    # Safe to disable here because the image was generated by us, not loaded
    # from an untrusted source.
    _pil.MAX_IMAGE_PIXELS = None

    from reportlab.lib.utils import ImageReader

    W_pt = cfg.width_mm  * mm
    H_pt = cfg.height_mm * mm

    c = rl_canvas.Canvas(str(out_path), pagesize=(W_pt, H_pt))

    # Step 3: White background
    c.setFillColorRGB(1, 1, 1)
    c.rect(0, 0, W_pt, H_pt, fill=1, stroke=0)

    # Step 4: Encode image to PNG bytes
    _, buf = cv2.imencode(".png", img)
    img_io = io.BytesIO(buf.tobytes())

    # Step 5: Draw at exact page size (1:1 physical mapping)
    c.drawImage(ImageReader(img_io), 0, 0, width=W_pt, height=H_pt)

    # Step 6: Finalise
    c.showPage()
    c.save()


# ---------------------------------------------------------------------------
# 3.  World coordinate export  (OpenCV ChArUco convention)
# ---------------------------------------------------------------------------
#
# PSEUDOCODE – export_coordinates
# --------------------------------
# ChArUco inner corners are the same as checkerboard inner corners.
# OpenCV numbers them left-to-right, top-to-bottom.
#
# Step 1:  FOR each row in inner_corners_y:
#            FOR each col in inner_corners_x:
#              world_X = col * square_size_m
#              world_Y = row * square_size_m
#              world_Z = 0.0
# Step 2:  Write JSON + CSV
# Step 3:  Return (json_path, csv_path)
# ---------------------------------------------------------------------------

def export_coordinates(cfg: BoardConfig, out_stem: Path) -> Tuple[Path, Path]:
    """Export ChArUco inner corner world coordinates in metres."""
    sq = cfg.square_size_m
    corners: List[dict] = []
    for row in range(cfg.inner_corners_y):
        for col in range(cfg.inner_corners_x):
            corners.append({
                "id":  row * cfg.inner_corners_x + col,
                "col": col,
                "row": row,
                "X_m": round(col * sq, 7),
                "Y_m": round(row * sq, 7),
                "Z_m": 0.0,
            })

    meta = {
        "pattern_type":    "ChArUco",
        "squares_x":       cfg.squares_x,
        "squares_y":       cfg.squares_y,
        "inner_corners_x": cfg.inner_corners_x,
        "inner_corners_y": cfg.inner_corners_y,
        "square_size_mm":  round(cfg.square_size_mm, 4),
        "square_size_m":   round(cfg.square_size_m,  7),
        "marker_size_m":   round(cfg.marker_size_m,  7),
        "aruco_dict":      cfg.aruco_dict_name,
        "total_inner_corners": len(corners),
        "total_markers":   (cfg.squares_x * cfg.squares_y) // 2,
        "corners": corners,
    }

    json_path = out_stem.with_suffix(".json")
    csv_path  = out_stem.with_suffix(".csv")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "col", "row", "X_m", "Y_m", "Z_m"])
        writer.writeheader()
        writer.writerows(corners)

    return json_path, csv_path


# ---------------------------------------------------------------------------
# 4.  Orchestration
# ---------------------------------------------------------------------------

def run(cfg: BoardConfig) -> None:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    stem      = cfg.output_dir / cfg.stem
    generated: List[Path] = []

    # Step 1: Render ChArUco board image
    print(f"[1/3] Rendering ChArUco board at {cfg.dpi} DPI ...")
    board_obj, img = render_charuco_image(cfg)
    px_h, px_w = img.shape[:2]
    size_mb = px_w * px_h / 1024 / 1024
    print(f"      Image: {px_w} x {px_h} px  ({size_mb:.1f} MB)")

    # Step 2: Generate PDF
    pdf_path = Path(str(stem) + ".pdf")
    print("[2/3] Generating PDF ...")
    generate_charuco_pdf(cfg, img, pdf_path)
    generated.append(pdf_path)

    # Step 3: Export world coordinates
    coord_stem = Path(str(stem) + "_corners")
    print("[3/3] Exporting world coordinates (JSON + CSV) ...")
    json_p, csv_p = export_coordinates(cfg, coord_stem)
    generated.extend([json_p, csv_p])

    # Summary
    sep = "=" * 62
    print(f"\n{sep}")
    print("  ChArUco INTRINSICS PATTERN — COMPLETE")
    print(sep)
    print(f"  Physical size   : {cfg.width_mm:.0f} mm x {cfg.height_mm:.0f} mm")
    print(f"  Grid            : {cfg.squares_x} x {cfg.squares_y} squares")
    print(f"  Square size     : {cfg.square_size_mm:.3f} mm  ({cfg.square_size_m * 100:.3f} cm)")
    print(f"  Marker size     : {cfg.marker_size_m * 1000:.3f} mm  (75% of square)")
    print(f"  Inner corners   : {cfg.inner_corners_x} x {cfg.inner_corners_y} "
          f"= {cfg.inner_corners_x * cfg.inner_corners_y} total")
    print(f"  ArUco markers   : {(cfg.squares_x * cfg.squares_y) // 2} "
          f"({cfg.aruco_dict_name})")
    print(f"  Render DPI      : {cfg.dpi}")
    print()
    print("  Output files:")
    for p in generated:
        size_kb = p.stat().st_size / 1024
        tag = p.suffix[1:].upper()
        print(f"    [{tag:<4}] {p.name:<60s}  {size_kb:>8.1f} KB")
    print()
    print("  OpenCV calibration snippet:")
    print(f"    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.{cfg.aruco_dict_name})")
    print(f"    board = cv2.aruco.CharucoBoard(")
    print(f"        ({cfg.squares_x}, {cfg.squares_y}),")
    print(f"        {cfg.square_size_m:.7f},  # square_size_m")
    print(f"        {cfg.marker_size_m:.7f},  # marker_size_m  (75% of square)")
    print(f"        aruco_dict")
    print(f"    )")
    print(sep)
    print()
    print("  Capture tips for intrinsics:")
    print("    - Take 15-25 images; board can be PARTIALLY visible in each frame")
    print("    - Vary: distance (near / mid / far), tilt (X / Y / diagonal), roll")
    print("    - Cover all corners of the camera frame across the image set")
    print("    - Need >= 6 inner corners visible per frame for stable detection")
    print(sep)


# ---------------------------------------------------------------------------
# 5.  CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate a ChArUco board PDF for camera intrinsics calibration.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--paper", type=str, default="A4",
                   choices=list(PAPER_SIZES_MM.keys()),
                   help="Paper size                            [default: A4]")
    p.add_argument("--landscape", action="store_true",
                   help="Landscape orientation (swap W/H)      [default: portrait]")
    p.add_argument("--squares-x", type=int, default=9,
                   help="Squares along width                   [default: 9]")
    p.add_argument("--squares-y", type=int, default=6,
                   help="Squares along height                  [default: 6]")
    p.add_argument("--square-size", type=float, default=None,
                   help="Force square size in metres           (auto-computed if omitted)")
    p.add_argument("--margin", type=float, default=10.0,
                   help="White border in mm                    [default: 10]")
    p.add_argument("--dpi", type=int, choices=[150, 300, 600], default=300,
                   help="Raster DPI for board image            [default: 300]")
    p.add_argument("--aruco-dict", type=str, default="DICT_5X5_250",
                   choices=list(ARUCO_DICTS.keys()),
                   help="ArUco dictionary                      [default: DICT_5X5_250]")
    p.add_argument("--output", type=Path, default=Path("calibration_pattern"),
                   help="Output folder                         [default: ./calibration_pattern]")
    return p


def main() -> None:
    parser = _build_parser()
    args   = parser.parse_args()

    width_mm, height_mm = PAPER_SIZES_MM[args.paper]
    if args.landscape:
        width_mm, height_mm = height_mm, width_mm

    cfg = BoardConfig(
        squares_x       = args.squares_x,
        squares_y       = args.squares_y,
        width_mm        = width_mm,
        height_mm       = height_mm,
        margin_mm       = args.margin,
        dpi             = args.dpi,
        aruco_dict_name = args.aruco_dict,
        output_dir      = args.output,
    )

    if args.square_size is not None:
        cfg.square_size_mm = args.square_size * 1000.0   # metres -> mm

    run(cfg)


if __name__ == "__main__":
    main()