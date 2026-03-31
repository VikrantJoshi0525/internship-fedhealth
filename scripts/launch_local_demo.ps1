$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment not found. Run scripts/bootstrap.ps1 first."
}

& $VenvPython (Join-Path $ProjectRoot "launcher.py") launch-all `
    --config (Join-Path $ProjectRoot "config.yaml") `
    --profile single_machine `
    --preset demo `
    --with-realtime `
    --with-demo-stream
