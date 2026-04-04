@echo off
REM ============================================
REM  FedHealth - One-Command Launch Script
REM  Starts: FL Server + Monitoring Dashboard + 3 Hospital Nodes
REM ============================================
echo.
echo  ========================================
echo   FedHealth Federated Learning System
echo   Starting all components...
echo  ========================================
echo.

set VENV=.\.venv\Scripts\python.exe

REM Check venv exists
if not exist %VENV% (
    echo [ERROR] Virtual environment not found at .venv
    echo         Run: python -m venv .venv
    echo         Then: .\.venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

echo [1/5] Starting FL Server (Flower) ...
start /B "FL-Server" %VENV% server.py --config config.yaml >NUL 2>&1

timeout /t 2 /nobreak >NUL

echo [2/5] Starting Monitoring Dashboard (Port 8000) ...
start /B "Dashboard" %VENV% monitoring_server.py >NUL 2>&1

timeout /t 2 /nobreak >NUL

echo [3/5] Starting Hospital Node 1 - City General (Port 8001) ...
start /B "Hospital-1" %VENV% hospital_node.py --config config.yaml --client-id 1 --server 127.0.0.1:8080

timeout /t 1 /nobreak >NUL

echo [4/5] Starting Hospital Node 2 - Westside Clinic (Port 8002) ...
start /B "Hospital-2" %VENV% hospital_node.py --config config.yaml --client-id 2 --server 127.0.0.1:8080

timeout /t 1 /nobreak >NUL

echo [5/5] Starting Hospital Node 3 - County Medical (Port 8003) ...
start /B "Hospital-3" %VENV% hospital_node.py --config config.yaml --client-id 3 --server 127.0.0.1:8080

echo.
echo  ========================================
echo   All components launched!
echo.
echo   Central Dashboard:  http://127.0.0.1:8000
echo   City General:       http://127.0.0.1:8001
echo   Westside Clinic:    http://127.0.0.1:8002
echo   County Medical:     http://127.0.0.1:8003
echo  ========================================
echo.
echo  Press Ctrl+C to stop all servers.
echo.
pause
