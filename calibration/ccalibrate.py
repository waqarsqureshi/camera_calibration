"""
ChArUco Calibration Pipeline

Algorithm steps:
1. Read input arguments (image folder, board geometry, marker dictionary, output path).
2. Collect all image files from the selected set folder.
3. Read camera image metadata (file info and EXIF) and build a metadata summary.
4. For each image:
	 - Load image and convert to grayscale.
	 - Detect ArUco markers.
	 - Interpolate ChArUco corners from detected markers.
	 - Keep only images that have enough detected ChArUco corners.
5. Run camera calibration using all accepted ChArUco corners.
6. Save calibration results and metadata reports as JSON and TXT files.

Pseudocode:
BEGIN
	args <- parse command line
	image_paths <- list images from args.images_dir using args.pattern
	metadata_report <- extract and summarize metadata for all image_paths

	board <- create CharucoBoard(args.squares_x, args.squares_y,
															 args.square_length, args.marker_length,
															 args.dictionary)
	observations <- empty list

	FOR each image_path in image_paths:
		image <- read image
		IF image is unreadable: continue
		gray <- convert image to grayscale
		markers <- detect ArUco markers in gray
		IF no markers: continue
		charuco <- interpolate ChArUco corners using markers and board
		IF detected corners < min threshold: continue
		add charuco corners/ids to observations
	END FOR

	IF observations are not enough:
		raise error

	result <- calibrate camera from observations
	attach metadata summary to result
	write result json + text
	write metadata json + text
END
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image


def parse_args() -> argparse.Namespace:
	"""Read command-line options and return all user settings."""
	script_dir = Path(__file__).resolve().parent

	parser = argparse.ArgumentParser(
		description="Calibrate a camera from ChArUco board images."
	)
	parser.add_argument(
		"--images-dir",
		type=Path,
		required=True,
		help="Folder containing calibration images for one capture set",
	)
	parser.add_argument(
		"--pattern",
		type=str,
		default="*.jpg",
		help="Glob pattern for images inside --images-dir (example: '*.png')",
	)
	parser.add_argument(
		"--squares-x",
		type=int,
		default=9,
		help="Number of chessboard squares in X direction",
	)
	parser.add_argument(
		"--squares-y",
		type=int,
		default=6,
		help="Number of chessboard squares in Y direction",
	)
	parser.add_argument(
		"--square-length",
		type=float,
		default=41.05,
		help="Square size in real-world units (default uses your board value)",
	)
	parser.add_argument(
		"--board-width-mm",
		type=float,
		default=369.6,
		help="Measured total board width across squares in mm (used for consistency check)",
	)
	parser.add_argument(
		"--marker-length",
		type=float,
		default=30.78,
		help="Aruco marker side length in same units as square-length (default: 30.78 mm)",
	)
	parser.add_argument(
		"--dictionary",
		type=str,
		default="DICT_5X5_250",
		help="OpenCV ArUco dictionary name, e.g. DICT_4X4_50 or DICT_5X5_250",
	)
	parser.add_argument(
		"--output",
		type=Path,
		default=None,
		help="Optional output JSON file path (default: calibration/output_folder_<input_folder_name>/charuco_calibration.json)",
	)
	parser.add_argument(
		"--min-corners",
		type=int,
		default=20,
		help="Minimum interpolated ChArUco corners per image to use it",
	)
	return parser.parse_args()


def get_aruco_dictionary(name: str) -> cv2.aruco.Dictionary:
	"""Load the requested ArUco dictionary from OpenCV by name."""
	if not hasattr(cv2.aruco, name):
		raise ValueError(f"Unknown ArUco dictionary: {name}")
	dictionary_id = getattr(cv2.aruco, name)
	return cv2.aruco.getPredefinedDictionary(dictionary_id)


def _to_json_safe(value: Any) -> Any:
	"""Convert EXIF values into JSON-friendly values (numbers, strings, lists)."""
	if isinstance(value, (str, int, float, bool)) or value is None:
		return value
	if isinstance(value, bytes):
		return value.decode("utf-8", errors="replace")
	if isinstance(value, tuple):
		if len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
			den = value[1]
			if den == 0:
				return str(value)
			return float(value[0]) / float(den)
		return [_to_json_safe(v) for v in value]
	if isinstance(value, list):
		return [_to_json_safe(v) for v in value]
	if isinstance(value, dict):
		return {str(k): _to_json_safe(v) for k, v in value.items()}
	return str(value)


def _extract_image_metadata(image_path: Path) -> dict[str, Any]:
	"""Read file info and EXIF metadata from one image."""
	info: dict[str, Any] = {
		"file_name": image_path.name,
		"file_path": str(image_path),
		"file_size_bytes": image_path.stat().st_size,
	}

	try:
		with Image.open(image_path) as img:
			info["format"] = img.format
			info["width"] = int(img.width)
			info["height"] = int(img.height)
			exif_data = img.getexif()

			exif_named: dict[str, Any] = {}
			for tag_id, value in exif_data.items():
				tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
				exif_named[str(tag_name)] = _to_json_safe(value)

			if exif_named:
				info["exif"] = exif_named
	except Exception as exc:
		info["metadata_error"] = str(exc)

	return info


def build_metadata_report(image_paths: list[Path]) -> dict[str, Any]:
	"""Build a full metadata report with per-image details and useful summary fields."""
	entries = [_extract_image_metadata(path) for path in image_paths]

	summary_fields = [
		"Make",
		"Model",
		"LensModel",
		"FocalLength",
		"FocalLengthIn35mmFilm",
		"ExposureTime",
		"FNumber",
		"ISOSpeedRatings",
		"PhotographicSensitivity",
		"DateTimeOriginal",
	]

	aggregated: dict[str, list[Any]] = {}
	for field in summary_fields:
		values: list[Any] = []
		for entry in entries:
			exif = entry.get("exif")
			if isinstance(exif, dict) and field in exif:
				values.append(exif[field])
		aggregated[field] = sorted({json.dumps(v, sort_keys=True): v for v in values}.values(), key=str)

	return {
		"generated_at_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
		"images_found": len(image_paths),
		"camera_metadata_summary": aggregated,
		"images": entries,
	}


def write_calibration_text(result: dict[str, Any], output_path: Path) -> None:
	"""Write a human-readable text report for calibration results."""
	lines = [
		"ChArUco Camera Calibration Report",
		"=" * 36,
		f"RMS reprojection error (pixels): {result['rms_reprojection_error']:.6f}",
		f"Images used/found: {result['images_used']} / {result['images_found']}",
		f"Image size: {result['image_size']['width']} x {result['image_size']['height']}",
		"",
		"Board settings:",
		f"- squares_x: {result['board']['squares_x']}",
		f"- squares_y: {result['board']['squares_y']}",
		f"- square_length: {result['board']['square_length']}",
		f"- marker_length: {result['board']['marker_length']}",
		f"- dictionary: {result['board']['dictionary']}",
		f"- board_width_mm_measured: {result['board']['board_width_mm_measured']}",
		f"- board_width_mm_from_square_length: {result['board']['board_width_mm_from_square_length']}",
		"",
		"Camera matrix:",
	]

	for row in result["camera_matrix"]:
		lines.append("  " + " ".join(f"{v:12.6f}" for v in row))

	lines.append("")
	lines.append("Distortion coefficients:")
	if result["dist_coeffs"]:
		flat_dist = np.array(result["dist_coeffs"]).ravel().tolist()
		lines.append("  " + " ".join(f"{v:12.6f}" for v in flat_dist))

	meta_summary = result.get("camera_metadata_summary", {})
	if meta_summary:
		lines.append("")
		lines.append("Camera metadata summary:")
		for key, vals in meta_summary.items():
			if vals:
				lines.append(f"- {key}: {vals}")

	output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_metadata_text(metadata_report: dict[str, Any], output_path: Path) -> None:
	"""Write a human-readable text report for image metadata."""
	lines = [
		"Camera Image Metadata Report",
		"=" * 30,
		f"Generated at (UTC): {metadata_report['generated_at_utc']}",
		f"Images found: {metadata_report['images_found']}",
		"",
		"Metadata summary:",
	]

	for key, vals in metadata_report["camera_metadata_summary"].items():
		lines.append(f"- {key}: {vals if vals else 'N/A'}")

	lines.append("")
	lines.append("Per-image details:")
	for entry in metadata_report["images"]:
		lines.append("")
		lines.append(f"[{entry['file_name']}]")
		lines.append(f"  path: {entry['file_path']}")
		lines.append(f"  size_bytes: {entry['file_size_bytes']}")
		lines.append(f"  format: {entry.get('format', 'unknown')}")
		lines.append(f"  width: {entry.get('width', 'unknown')}")
		lines.append(f"  height: {entry.get('height', 'unknown')}")
		if "metadata_error" in entry:
			lines.append(f"  metadata_error: {entry['metadata_error']}")

	output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def gather_image_paths(images_dir: Path, pattern: str) -> list[Path]:
	"""Find all calibration images in the provided folder."""
	if not images_dir.is_dir():
		raise FileNotFoundError(f"Image folder does not exist: {images_dir}")

	image_paths = sorted(images_dir.glob(pattern))
	if not image_paths:
		raise FileNotFoundError(
			f"No images found in {images_dir} matching pattern {pattern}"
		)
	return image_paths


def calibrate_from_charuco(args: argparse.Namespace, image_paths: list[Path]) -> dict:
	"""Run ChArUco detection across images and estimate camera intrinsics."""

	marker_length = args.marker_length
	expected_width_mm = args.square_length * args.squares_x
	if args.board_width_mm is not None:
		delta_mm = abs(expected_width_mm - args.board_width_mm)
		if delta_mm > 0.05:
			print(
				"Warning: board width mismatch. "
				f"squares_x * square_length = {expected_width_mm:.3f} mm, "
				f"measured board width = {args.board_width_mm:.3f} mm"
			)

	aruco_dict = get_aruco_dictionary(args.dictionary)
	board = cv2.aruco.CharucoBoard(
		(args.squares_x, args.squares_y),
		args.square_length,
		marker_length,
		aruco_dict,
	)
	detector_params = cv2.aruco.DetectorParameters()

	all_charuco_corners: list[np.ndarray] = []
	all_charuco_ids: list[np.ndarray] = []
	image_size: tuple[int, int] | None = None
	used_images = 0

	for image_path in image_paths:
		# Load each image from disk.
		image = cv2.imread(str(image_path))
		if image is None:
			print(f"Skipping unreadable image: {image_path}")
			continue

		# Convert to grayscale because marker detection works on intensity images.
		gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
		image_size = (gray.shape[1], gray.shape[0])

		# Detect ArUco markers first, then use them to recover ChArUco corners.
		corners, ids, _ = cv2.aruco.detectMarkers(
			gray,
			aruco_dict,
			parameters=detector_params,
		)

		if ids is None or len(ids) == 0:
			print(f"No markers detected: {image_path.name}")
			continue

		# Interpolate chessboard corners from detected marker corners.
		detected, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
			markerCorners=corners,
			markerIds=ids,
			image=gray,
			board=board,
		)

		# Keep only frames with enough corner observations for stable calibration.
		if detected is None or detected < args.min_corners:
			print(
				f"Not enough ChArUco corners ({0 if detected is None else int(detected)}): {image_path.name}"
			)
			continue

		all_charuco_corners.append(charuco_corners)
		all_charuco_ids.append(charuco_ids)
		used_images += 1

	if image_size is None or used_images < 3:
		raise RuntimeError(
			"Not enough valid images for calibration. "
			"Use more images with broad board angles/positions and clear focus."
		)

	# Solve for intrinsics and distortion that best explain all detected corners.
	rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
		charucoCorners=all_charuco_corners,
		charucoIds=all_charuco_ids,
		board=board,
		imageSize=image_size,
		cameraMatrix=None,
		distCoeffs=None,
	)

	return {
		"rms_reprojection_error": float(rms),
		"images_found": len(image_paths),
		"images_used": used_images,
		"image_size": {"width": image_size[0], "height": image_size[1]},
		"board": {
			"squares_x": args.squares_x,
			"squares_y": args.squares_y,
			"square_length": args.square_length,
			"marker_length": marker_length,
			"board_width_mm_measured": args.board_width_mm,
			"board_width_mm_from_square_length": expected_width_mm,
			"dictionary": args.dictionary,
		},
		"camera_matrix": camera_matrix.tolist(),
		"dist_coeffs": dist_coeffs.tolist(),
		"rvec_count": len(rvecs),
		"tvec_count": len(tvecs),
	}


def main() -> None:
	"""Run the full workflow: read settings, metadata, calibrate, and save reports."""
	args = parse_args()
	image_paths = gather_image_paths(args.images_dir, args.pattern)
	selected_images_dir = image_paths[0].parent
	metadata_report = build_metadata_report(image_paths)
	result = calibrate_from_charuco(args, image_paths)
	result["camera_metadata_summary"] = metadata_report["camera_metadata_summary"]
	result["images_dir_used"] = str(selected_images_dir)

	default_output_dir = Path(__file__).resolve().parent / f"output_folder_{selected_images_dir.name}"
	output_path = args.output or (default_output_dir / "charuco_calibration.json")

	output_path.parent.mkdir(parents=True, exist_ok=True)
	with output_path.open("w", encoding="utf-8") as f:
		json.dump(result, f, indent=2)

	calibration_text_path = output_path.with_suffix(".txt")
	metadata_json_path = output_path.with_name(output_path.stem + "_image_metadata.json")
	metadata_text_path = output_path.with_name(output_path.stem + "_image_metadata.txt")

	with metadata_json_path.open("w", encoding="utf-8") as f:
		json.dump(metadata_report, f, indent=2)

	# Save human-readable text reports in addition to JSON files.
	write_calibration_text(result, calibration_text_path)
	write_metadata_text(metadata_report, metadata_text_path)

	print("Calibration complete")
	print(f"Images used: {result['images_used']} / {result['images_found']}")
	print(f"RMS reprojection error: {result['rms_reprojection_error']:.6f}")
	print(f"Saved to: {output_path}")
	print(f"Saved to: {calibration_text_path}")
	print(f"Saved to: {metadata_json_path}")
	print(f"Saved to: {metadata_text_path}")


if __name__ == "__main__":
	main()
