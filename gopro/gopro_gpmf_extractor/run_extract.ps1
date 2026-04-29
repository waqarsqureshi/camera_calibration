param(
    [string]$InputPath = "\\DESKTOP-XENO\Xenobike\2025\Data\Xenobike gopro for checking 27.06.25\SD Card 1\DCIM\100GOPRO",
    [string]$OutputPath = ".\output",
    [string]$SdkRoot = "..\gpmf-parser",
    [switch]$BuildSdk,
    [switch]$IncludeLrv,
    [switch]$LrvFallback = $true
)

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = "C:/Users/waqar/anaconda3/envs/ipsci/python.exe"
$Extractor = Join-Path $ScriptDir "extract_gopro_telemetry.py"

$ArgsList = @(
    $Extractor,
    "--input", $InputPath,
    "--output", $OutputPath
)

if ($BuildSdk) {
    $ArgsList += @("--sdk-root", (Join-Path $ScriptDir $SdkRoot), "--build-sdk")
} else {
    $GpmfBin = Join-Path $ScriptDir "..\gpmf-parser\build\Release\gpmf-parser.exe"
    $ArgsList += @("--gpmf-bin", $GpmfBin)
}

if ($IncludeLrv) {
    $ArgsList += "--include-lrv"
}

if ($LrvFallback) {
    $ArgsList += "--lrv-fallback"
}

& $PythonExe @ArgsList
