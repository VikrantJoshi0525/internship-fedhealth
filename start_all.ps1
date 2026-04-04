# FedHealth - One-Command Launch Script (PowerShell)
# Starts: FL Server + Monitoring Dashboard + 3 Hospital Nodes

Write-Host ""
Write-Host "  ========================================" -ForegroundColor Cyan
Write-Host "   FedHealth Federated Learning System"     -ForegroundColor White
Write-Host "   Starting all components..."              -ForegroundColor Gray
Write-Host "  ========================================" -ForegroundColor Cyan
Write-Host ""

$venv = ".\.venv\Scripts\python.exe"

if (-not (Test-Path $venv)) {
    Write-Host "[ERROR] Virtual environment not found." -ForegroundColor Red
    Write-Host "  Run:  python -m venv .venv"
    Write-Host "  Then: .\.venv\Scripts\pip install -r requirements.txt"
    exit 1
}

Write-Host "[1/5] Starting FL Server (Flower)..." -ForegroundColor Yellow
$fl = Start-Process -NoNewWindow -PassThru -FilePath $venv -ArgumentList "server.py","--config","config.yaml" -RedirectStandardOutput "NUL"
Start-Sleep -Seconds 3

Write-Host "[2/5] Starting Monitoring Dashboard (Port 8000)..." -ForegroundColor Yellow
$dash = Start-Process -NoNewWindow -PassThru -FilePath $venv -ArgumentList "monitoring_server.py" -RedirectStandardOutput "NUL"
Start-Sleep -Seconds 2

Write-Host "[3/5] Starting Hospital Node 1 - City General (Port 8001)..." -ForegroundColor Yellow
$h1 = Start-Process -NoNewWindow -PassThru -FilePath $venv -ArgumentList "hospital_node.py","--config","config.yaml","--client-id","1","--server","127.0.0.1:8080"
Start-Sleep -Seconds 1

Write-Host "[4/5] Starting Hospital Node 2 - Westside Clinic (Port 8002)..." -ForegroundColor Yellow
$h2 = Start-Process -NoNewWindow -PassThru -FilePath $venv -ArgumentList "hospital_node.py","--config","config.yaml","--client-id","2","--server","127.0.0.1:8080"
Start-Sleep -Seconds 1

Write-Host "[5/5] Starting Hospital Node 3 - County Medical (Port 8003)..." -ForegroundColor Yellow
$h3 = Start-Process -NoNewWindow -PassThru -FilePath $venv -ArgumentList "hospital_node.py","--config","config.yaml","--client-id","3","--server","127.0.0.1:8080"

Write-Host ""
Write-Host "  ========================================" -ForegroundColor Green
Write-Host "   All components launched!" -ForegroundColor Green
Write-Host ""
Write-Host "   Central Dashboard:  http://127.0.0.1:8000" -ForegroundColor White
Write-Host "   City General:       http://127.0.0.1:8001" -ForegroundColor White
Write-Host "   Westside Clinic:    http://127.0.0.1:8002" -ForegroundColor White
Write-Host "   County Medical:     http://127.0.0.1:8003" -ForegroundColor White
Write-Host "  ========================================" -ForegroundColor Green
Write-Host ""
Write-Host "  Press Ctrl+C to stop. Waiting..." -ForegroundColor Gray

try {
    Wait-Process -Id $fl.Id
} finally {
    Write-Host "Cleaning up..."
    @($fl, $dash, $h1, $h2, $h3) | ForEach-Object {
        if ($_ -and -not $_.HasExited) { Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue }
    }
}
