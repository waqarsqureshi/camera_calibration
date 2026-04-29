from __future__ import annotations

import argparse
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

DEFAULT_INPUT = Path(r"\\DESKTOP-XENO\Xenobike\2025\Data\Xenobike gopro for checking 27.06.25\SD Card 1\DCIM\100GOPRO")
DEFAULT_OUTPUT = Path(".")
FOURCC_TARGETS = ("GPS9", "GPS5", "ACCL", "GYRO")


@dataclass
class ExtractionResult:
    source_file: Path
    used_file: Path
    generated_files: list[Path]
    warnings: list[str]


def find_gpmf_binary(explicit_path: str | None) -> Path:
    if explicit_path:
        binary_path = Path(explicit_path).expanduser().resolve()
        if not binary_path.exists():
            raise FileNotFoundError(f"GPMF parser binary not found: {binary_path}")
        return binary_path

    candidates = [
        shutil.which("gpmf-parser"),
        shutil.which("gpmf-parser.exe"),
        shutil.which("gpmfdemo"),
        shutil.which("gpmfdemo.exe"),
    ]
    for candidate in candidates:
        if candidate:
            return Path(candidate).resolve()

    raise FileNotFoundError(
        "Could not find `gpmf-parser`/`gpmfdemo` in PATH. "
        "Build the official GoPro SDK first (see README)."
    )


def build_official_sdk(sdk_root: Path, force: bool = False) -> Path:
    sdk_root = sdk_root.expanduser().resolve()
    if not sdk_root.exists():
        raise FileNotFoundError(f"SDK root does not exist: {sdk_root}")

    build_dir = sdk_root / "build"
    if force and build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run(["cmake", "-S", str(sdk_root), "-B", str(build_dir)], check=True)
    subprocess.run(["cmake", "--build", str(build_dir), "--config", "Release"], check=True)

    binary_candidates = [
        build_dir / "Release" / "gpmf-parser.exe",
        build_dir / "Release" / "gpmf-parser",
        build_dir / "gpmf-parser.exe",
        build_dir / "gpmf-parser",
        sdk_root / "demo" / "gpmfdemo.exe",
        sdk_root / "demo" / "gpmfdemo",
    ]
    for candidate in binary_candidates:
        if candidate.exists():
            return candidate.resolve()

    raise FileNotFoundError("Built SDK, but could not find parser executable.")


def discover_sources(input_path: Path, include_lrv: bool) -> list[Path]:
    input_path = input_path.expanduser()

    if input_path.is_file():
        return [input_path.resolve()]

    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    patterns = ["*.MP4", "*.mp4"]
    if include_lrv:
        patterns.extend(["*.LRV", "*.lrv"])

    files: list[Path] = []
    for pattern in patterns:
        files.extend(sorted(input_path.glob(pattern)))
    return [file.resolve() for file in files]


def run_parser(binary: Path, media_file: Path, fourcc: str) -> tuple[int, str, str]:
    cmd = [str(binary), str(media_file), "-a", f"-f{fourcc}"]
    completed = subprocess.run(cmd, capture_output=True, text=True)
    return completed.returncode, completed.stdout, completed.stderr


def has_no_gpmf_output(text: str) -> bool:
    lowered = text.lower()
    return "has no gpmf data" in lowered or "invalid mp4/mov" in lowered


def save_output(output_dir: Path, source_name: str, used_name: str, fourcc: str, text: str) -> Path:
    safe_stem = Path(source_name).stem
    used_stem = Path(used_name).stem
    file_name = f"{safe_stem}__from_{used_stem}__{fourcc}.txt"
    destination = output_dir / file_name
    destination.write_text(text, encoding="utf-8")
    return destination


def paired_lrv(mp4_path: Path) -> Path | None:
    upper = mp4_path.with_suffix(".LRV")
    lower = mp4_path.with_suffix(".lrv")
    if upper.exists():
        return upper.resolve()
    if lower.exists():
        return lower.resolve()
    return None


def extract_for_file(binary: Path, source_file: Path, output_dir: Path, use_lrv_fallback: bool) -> ExtractionResult:
    warnings: list[str] = []
    generated: list[Path] = []
    parse_target = source_file

    def collect_for(media_file: Path) -> tuple[bool, list[Path], list[str]]:
        local_outputs: list[Path] = []
        local_warnings: list[str] = []
        no_gpmf_counter = 0

        for fourcc in FOURCC_TARGETS:
            code, stdout, stderr = run_parser(binary, media_file, fourcc)
            combined = f"$ {' '.join([str(binary), str(media_file), '-a', f'-f{fourcc}'])}\n\n{stdout}"
            if stderr.strip():
                combined += f"\n[stderr]\n{stderr}\n"

            if code != 0 or has_no_gpmf_output(stdout + "\n" + stderr):
                no_gpmf_counter += 1
                local_warnings.append(
                    f"{media_file.name} did not return {fourcc} cleanly (code={code})."
                )

            out_file = save_output(output_dir, source_file.name, media_file.name, fourcc, combined)
            local_outputs.append(out_file)

        return no_gpmf_counter < len(FOURCC_TARGETS), local_outputs, local_warnings

    ok, outputs, warn = collect_for(parse_target)
    generated.extend(outputs)
    warnings.extend(warn)

    if not ok and use_lrv_fallback and source_file.suffix.lower() == ".mp4":
        fallback = paired_lrv(source_file)
        if fallback:
            warnings.append(f"Trying LRV fallback: {fallback.name}")
            parse_target = fallback
            ok2, outputs2, warn2 = collect_for(parse_target)
            generated.extend(outputs2)
            warnings.extend(warn2)
            if not ok2:
                warnings.append("LRV fallback also did not return clean telemetry output.")
        else:
            warnings.append("No matching LRV file found for fallback.")

    return ExtractionResult(
        source_file=source_file,
        used_file=parse_target,
        generated_files=generated,
        warnings=warnings,
    )


def print_summary(results: Iterable[ExtractionResult], output_dir: Path) -> None:
    print(f"\nExtraction complete. Output folder: {output_dir.resolve()}")
    for result in results:
        print(f"\nSource: {result.source_file}")
        print(f"Used:   {result.used_file}")
        print(f"Files:  {len(result.generated_files)}")
        for warning in result.warnings:
            print(f"  [warn] {warning}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract GoPro GPS + IMU telemetry using the official GoPro GPMF parser SDK output."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="MP4/LRV file or folder containing GoPro media files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Folder to write extracted telemetry text files.",
    )
    parser.add_argument(
        "--gpmf-bin",
        type=str,
        default=None,
        help="Path to built official parser binary (gpmf-parser or gpmfdemo).",
    )
    parser.add_argument(
        "--include-lrv",
        action="store_true",
        help="Also include .LRV files when input is a directory.",
    )
    parser.add_argument(
        "--lrv-fallback",
        action="store_true",
        help="If an MP4 has no telemetry, retry its matching .LRV file.",
    )
    parser.add_argument(
        "--sdk-root",
        type=Path,
        default=None,
        help="Path to a cloned official `gopro/gpmf-parser` SDK repository.",
    )
    parser.add_argument(
        "--build-sdk",
        action="store_true",
        help="Build the parser from `--sdk-root` using CMake before extraction.",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Delete existing SDK build dir before building.",
    )

    args = parser.parse_args()
    output_dir = args.output.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.build_sdk:
        if not args.sdk_root:
            raise ValueError("--build-sdk requires --sdk-root")
        binary = build_official_sdk(args.sdk_root, force=args.force_rebuild)
        print(f"Built SDK parser: {binary}")
    else:
        binary = find_gpmf_binary(args.gpmf_bin)

    sources = discover_sources(args.input, include_lrv=args.include_lrv)
    if not sources:
        raise FileNotFoundError(f"No matching media files found in: {args.input}")

    results: list[ExtractionResult] = []
    for source in sources:
        result = extract_for_file(
            binary=binary,
            source_file=source,
            output_dir=output_dir,
            use_lrv_fallback=args.lrv_fallback,
        )
        results.append(result)

    print_summary(results, output_dir)


if __name__ == "__main__":
    main()
