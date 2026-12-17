$ErrorActionPreference = "Stop"

$python = ".\.venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Create the Python 3.11 build environment and install requirements.txt first."
}

& $python -c "import demucs, panns_inference, torch, torchaudio"
if ($LASTEXITCODE -ne 0) {
    throw "Install all runtime dependencies from requirements.txt before building."
}

& $python -m PyInstaller `
    --noconfirm `
    --clean `
    --onefile `
    --windowed `
    --name StemSplit `
    --distpath dist `
    --workpath build\pyinstaller `
    --specpath build\pyinstaller `
    --collect-all demucs `
    --collect-all panns_inference `
    --collect-all torchaudio `
    --hidden-import stemsplit._demucs_helper `
    --add-data "stemsplit\logo.png;stemsplit" `
    --add-data "stemsplit\logo_dark.png;stemsplit" `
    stemsplit_launcher.py

if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller failed with exit code $LASTEXITCODE."
}
