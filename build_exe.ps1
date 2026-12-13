$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "Building StemScribe.exe with PyInstaller..."
& .\.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean StemScribe.spec

# Ensure bundled ffmpeg binary is also reachable as ffmpeg.exe in _internal
$internalDir = Join-Path $PSScriptRoot "dist\StemScribe\_internal"
$ffBin = Get-ChildItem -Path $internalDir -Filter "ffmpeg-*.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
if ($ffBin -and -not (Test-Path (Join-Path $internalDir "ffmpeg.exe"))) {
    Copy-Item $ffBin.FullName (Join-Path $internalDir "ffmpeg.exe")
}

# Remove temporary build directory to conserve disk space
if (Test-Path (Join-Path $PSScriptRoot "build")) {
    Remove-Item -Recurse -Force (Join-Path $PSScriptRoot "build")
}

Write-Host "Build complete: $(Join-Path $PSScriptRoot 'dist\StemScribe\StemScribe.exe')"
