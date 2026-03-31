param(
    [Parameter(Mandatory = $true)]
    [int]$ClientId,

    [Parameter(Mandatory = $true)]
    [string]$Server
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment not found. Run scripts/bootstrap.ps1 first."
}

& $VenvPython (Join-Path $ProjectRoot "launcher.py") train-client `
    --config (Join-Path $ProjectRoot "config.yaml") `
    --profile lan_multi_machine `
    --client-id $ClientId `
    --server $Server
