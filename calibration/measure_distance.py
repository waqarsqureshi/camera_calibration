"""
Interactive distance measurement from a nadir image.

How it works:
1. Load one image.
2. Optionally undistort the image using a calibration JSON file.
3. Click two reference points with known real-world distance (in mm).
4. Click two measurement points.
5. Convert pixel distance to real-world distance using the reference scale.

Important assumptions:
- Camera is close to nadir (top-down view).
- Measured points are on the same flat plane.
- The same phone/camera setup is used as calibration capture.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for interactive measurement."""
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Measure distance between two clicked points.")
    parser.add_argument("--image", type=Path, required=True, help="Path to input image")
    parser.add_argument(
        "--calibration-json",
        type=Path,
        default=None,
        help="Optional path to charuco_calibration.json for undistortion",
    )
    parser.add_argument(
        "--reference-mm",
        type=float,
        required=True,
        help="Known real-world distance (mm) between first two clicked points",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir,
        help="Folder to save result JSON/TXT and annotated image",
    )
    return parser.parse_args()


def load_calibration(calibration_json: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load camera matrix and distortion coefficients from calibration JSON."""
    data = json.loads(calibration_json.read_text(encoding="utf-8"))
    camera_matrix = np.array(data["camera_matrix"], dtype=np.float64)
    dist_coeffs = np.array(data["dist_coeffs"], dtype=np.float64)
    return camera_matrix, dist_coeffs


def maybe_undistort(image: np.ndarray, calibration_json: Path | None) -> np.ndarray:
    """Return undistorted image if calibration is provided, otherwise original image."""
    if calibration_json is None:
        return image
    camera_matrix, dist_coeffs = load_calibration(calibration_json)
    return cv2.undistort(image, camera_matrix, dist_coeffs)


def distance_px(p1: tuple[int, int], p2: tuple[int, int]) -> float:
    """Compute Euclidean distance in pixels between two points."""
    return float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))


def pick_points_interactive(image: np.ndarray) -> list[tuple[int, int]]:
    """Collect 4 points from mouse clicks: 2 reference + 2 measurement points."""
    points: list[tuple[int, int]] = []
    view = image.copy()
    window = "Distance Measurement"

    messages = [
        "Click ref point 1",
        "Click ref point 2",
        "Click measure point 1",
        "Click measure point 2",
    ]

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN or len(points) >= 4:
            return
        points.append((x, y))
        cv2.circle(view, (x, y), 6, (0, 0, 255), -1)
        cv2.putText(
            view,
            str(len(points)),
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2,
            cv2.LINE_AA,
        )

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)

    while True:
        frame = view.copy()
        if len(points) < 4:
            cv2.putText(
                frame,
                messages[len(points)],
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                frame,
                "Press Enter to finish, R to reset, Esc to cancel",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        cv2.imshow(window, frame)
        key = cv2.waitKey(20) & 0xFF

        if key == 27:
            cv2.destroyAllWindows()
            raise RuntimeError("Measurement cancelled by user.")
        if key in (10, 13) and len(points) == 4:
            break
        if key in (ord("r"), ord("R")):
            points.clear()
            view = image.copy()

    cv2.destroyAllWindows()
    return points


def draw_result(
    image: np.ndarray,
    ref_p1: tuple[int, int],
    ref_p2: tuple[int, int],
    meas_p1: tuple[int, int],
    meas_p2: tuple[int, int],
    measured_mm: float,
) -> np.ndarray:
    """Draw selected lines and measured distance on output image."""
    out = image.copy()
    cv2.line(out, ref_p1, ref_p2, (255, 0, 0), 2)
    cv2.line(out, meas_p1, meas_p2, (0, 0, 255), 2)
    label = f"Distance: {measured_mm:.2f} mm ({measured_mm / 10.0:.2f} cm)"
    cv2.putText(out, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
    return out


def main() -> None:
    """Run the interactive measurement workflow and save outputs."""
    args = parse_args()
    if args.reference_mm <= 0:
        raise ValueError("--reference-mm must be greater than zero.")

    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {args.image}")

    processed = maybe_undistort(image, args.calibration_json)

    ref_p1, ref_p2, meas_p1, meas_p2 = pick_points_interactive(processed)
    ref_px = distance_px(ref_p1, ref_p2)
    meas_px = distance_px(meas_p1, meas_p2)
    if ref_px <= 0:
        raise RuntimeError("Reference points are identical. Pick two different points.")

    mm_per_px = args.reference_mm / ref_px
    measured_mm = meas_px * mm_per_px

    result = {
        "image": str(args.image),
        "calibration_json": None if args.calibration_json is None else str(args.calibration_json),
        "reference_distance_mm": args.reference_mm,
        "reference_points": [list(ref_p1), list(ref_p2)],
        "reference_distance_px": ref_px,
        "measurement_points": [list(meas_p1), list(meas_p2)],
        "measurement_distance_px": meas_px,
        "scale_mm_per_px": mm_per_px,
        "measured_distance_mm": measured_mm,
        "measured_distance_cm": measured_mm / 10.0,
        "measured_distance_m": measured_mm / 1000.0,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem
    json_path = args.output_dir / f"distance_result_{stem}.json"
    txt_path = args.output_dir / f"distance_result_{stem}.txt"
    image_path = args.output_dir / f"distance_result_{stem}.png"

    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    txt_path.write_text(
        "\n".join(
            [
                "Distance Measurement Result",
                "=" * 28,
                f"Image: {result['image']}",
                f"Reference distance: {result['reference_distance_mm']:.3f} mm",
                f"Reference pixel distance: {result['reference_distance_px']:.3f} px",
                f"Scale: {result['scale_mm_per_px']:.6f} mm/px",
                f"Measured pixel distance: {result['measurement_distance_px']:.3f} px",
                f"Measured distance: {result['measured_distance_mm']:.3f} mm",
                f"Measured distance: {result['measured_distance_cm']:.3f} cm",
                f"Measured distance: {result['measured_distance_m']:.6f} m",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    annotated = draw_result(processed, ref_p1, ref_p2, meas_p1, meas_p2, measured_mm)
    cv2.imwrite(str(image_path), annotated)

    print("Measurement complete")
    print(f"Measured distance: {measured_mm:.3f} mm ({measured_mm / 10.0:.3f} cm)")
    print(f"Saved to: {json_path}")
    print(f"Saved to: {txt_path}")
    print(f"Saved to: {image_path}")


if __name__ == "__main__":
    main()
