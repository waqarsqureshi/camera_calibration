# GoPro GPS + IMU Extractor (Official GPMF SDK)

Simple wrapper around the **official GoPro `gpmf-parser` SDK demo binary** to extract telemetry text for:
- `GPS9` (newer GPS format)
- `GPS5` (older GPS format)
- `ACCL` (accelerometer)
- `GYRO` (gyroscope)

It reads `.MP4` files and can optionally include/fallback to `.LRV` files.

## 1) Get official SDK

Clone the official parser once:

```powershell
git clone https://github.com/gopro/gpmf-parser.git
```

## 2) Build official parser (Windows)

```powershell
cmake -S .\gpmf-parser -B .\gpmf-parser\build
cmake --build .\gpmf-parser\build --config Release
```

Typical output binary path:
- `.\gpmf-parser\build\Release\gpmf-parser.exe`

## 3) Run extractor

From this folder (`gopro_gpmf_extractor`):

```powershell
python .\extract_gopro_telemetry.py --gpmf-bin ..\gpmf-parser\build\Release\gpmf-parser.exe --output . --lrv-fallback
```

This uses the default source path:
- `\\DESKTOP-XENO\Xenobike\2025\Data\Xenobike gopro for checking 27.06.25\SD Card 1\DCIM\100GOPRO`

### Custom input/output

```powershell
python .\extract_gopro_telemetry.py --gpmf-bin ..\gpmf-parser\build\Release\gpmf-parser.exe --input "\\DESKTOP-XENO\Xenobike\2025\Data\Xenobike gopro for checking 27.06.25\SD Card 1\DCIM\100GOPRO" --output . --lrv-fallback
```

### Single-file input (your case)

Use a full path to one `.MP4` (or `.LRV`) file:

```powershell
python .\extract_gopro_telemetry.py --gpmf-bin ..\gpmf-parser\build\Release\gpmf-parser.exe --input "\\DESKTOP-XENO\Xenobike\2025\Data\Xenobike gopro for checking 27.06.25\SD Card 1\DCIM\100GOPRO\GX010001.MP4" --output . --lrv-fallback
```

### Let the script build SDK for you

```powershell
python .\extract_gopro_telemetry.py --sdk-root ..\gpmf-parser --build-sdk --lrv-fallback
```

## Output

For each source media file, the script writes one text file per FourCC, e.g.:
- `GX010001__from_GX010001__GPS9.txt`
- `GX010001__from_GX010001__GPS5.txt`
- `GX010001__from_GX010001__ACCL.txt`
- `GX010001__from_GX010001__GYRO.txt`

Each file includes:
- the exact command used
- parser stdout
- stderr (if present)

This keeps extraction transparent and easy to debug.
