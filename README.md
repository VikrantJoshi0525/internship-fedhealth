# FedHealth

FedHealth is a federated ECG arrhythmia detection project built for a strong student demo:
- ECG data stays local on each client node
- only model weights are shared with the server
- the dashboard shows training sessions, metrics, checkpoints, and alerts
- local inference can produce beat-level predictions and patient/session summaries

## What Changed In v1

This repo now supports:
- session-scoped runs under `./runs/<run_id>/`
- profile-aware config for `single_machine` and `lan_multi_machine`
- a unified launcher for training, monitoring, realtime serving, evaluation, and demo replay
- session-aware monitoring APIs and dashboard selection
- patient/session alert summaries on top of the existing 5-class beat classifier

## Project Structure

```text
FedHealth/
|-- launcher.py
|-- server.py
|-- client.py
|-- predict.py
|-- evaluate_best_model.py
|-- monitoring_server.py
|-- config.yaml
|-- requirements-runtime.txt
|-- requirements-dev.txt
|-- dashboard/
|-- realtime/
|-- utils/
|-- scripts/
`-- runs/
```

## Quick Start

### 1. Bootstrap the environment

```powershell
./scripts/bootstrap.ps1
```

### 2. Prepare the dataset

If `data/mitbih_train.csv` and `data/mitbih_test.csv` already exist:

```powershell
./.venv/Scripts/python.exe launcher.py prepare-data --profile single_machine
```

For a pure pipeline test without the real dataset:

```powershell
./.venv/Scripts/python.exe launcher.py prepare-data --synthetic --profile single_machine
```

### 3. Run the single-laptop training workflow

```powershell
./.venv/Scripts/python.exe launcher.py train-local --profile single_machine --preset demo
```

Artifacts are written to:

```text
runs/<run_id>/
|-- checkpoints/
|-- logs/
`-- manifests/
```

### 4. Start the monitoring dashboard

```powershell
./.venv/Scripts/python.exe launcher.py serve-monitoring --profile single_machine
```

Open:

```text
http://127.0.0.1:8000
```

### 5. Run realtime serving and demo replay

```powershell
./.venv/Scripts/python.exe launcher.py serve-realtime --profile single_machine
./.venv/Scripts/python.exe launcher.py demo-stream --duration 30
```

### 6. Evaluate the best model

```powershell
./.venv/Scripts/python.exe launcher.py evaluate --profile single_machine
```

## One Command Demo

For a Windows demo-oriented flow:

```powershell
./scripts/launch_local_demo.ps1
```

This launches:
- the monitoring server
- federated server + local clients
- realtime inference server
- demo ECG replay client

## LAN Multi-Machine Workflow

The same codebase can also run on a local network.

### Server machine

```powershell
./scripts/start_lan_server.ps1
```

### Client machine

```powershell
./scripts/start_lan_client.ps1 -ClientId 1 -Server 192.168.1.10:8080
```

### Notes for LAN mode

- open port `8080` for Flower
- open port `8000` for monitoring if you want remote dashboard access
- open port `8765` for realtime websocket access if needed
- use TLS if you want encrypted local-network transport

## Prediction CLI

Beat-level local inference:

```powershell
./.venv/Scripts/python.exe predict.py --mode beat --sample-index 0
```

Session-level local inference:

```powershell
./.venv/Scripts/python.exe predict.py --mode session --sample-index 0 --session-length 12
```

File-based local inference:

```powershell
./.venv/Scripts/python.exe predict.py --mode session --input-file ./my_session.npy --patient-id demo_patient
```

## Monitoring API

The dashboard uses these endpoints:
- `GET /api/health`
- `GET /api/sessions`
- `GET /api/summary?session_id=<id>`
- `GET /api/rounds?session_id=<id>`
- `GET /api/alerts?session_id=<id>`
- `GET /api/checkpoints?session_id=<id>`

If no `session_id` is passed, the newest session is used.

## Tests

Run:

```powershell
./.venv/Scripts/python.exe -m unittest discover -s tests
```

## Scope

Included in v1:
- federated learning with local-only ECG data
- single-machine demo flow
- LAN-ready multi-machine support
- patient/session summaries on top of beat predictions

Not included in v1:
- physical ECG hardware integration
- secure aggregation
- differential privacy
- hospital-grade deployment/compliance
