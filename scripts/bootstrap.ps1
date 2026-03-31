$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "[FedHealth] Creating virtual environment..."
    python -m venv (Join-Path $ProjectRoot ".venv")
}

Write-Host "[FedHealth] Installing runtime dependencies..."
& $VenvPython -m pip install --upgrade pip
& $VenvPython -m pip install -r (Join-Path $ProjectRoot "requirements-runtime.txt")

if (Test-Path (Join-Path $ProjectRoot "requirements-dev.txt")) {
    Write-Host "[FedHealth] Installing dev dependencies..."
    & $VenvPython -m pip install -r (Join-Path $ProjectRoot "requirements-dev.txt")
}

Write-Host "[FedHealth] Bootstrap complete."
