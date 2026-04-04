# FedHealth

Privacy-first federated ECG arrhythmia detection. Patient data never leaves the hospital boundary — only model weights are exchanged.

## Architecture

```text
┌─────────────────────────────────────────────────────┐
│                  CENTRAL SERVER                      │
│                                                      │
│  ┌──────────────┐   ┌───────────────────────────┐   │
│  │  FL Server    │   │  Monitoring Dashboard     │   │
│  │  (Flower)     │   │  Port 8000                │   │
│  │  Port 8080    │   │  - Global accuracy stats  │   │
│  │               │   │  - Hospital node status   │   │
│  │  Aggregates   │   │  - Retrain trigger        │   │
│  │  weights via  │   │  - NO patient data shown  │   │
│  │  FedAvg       │   │                           │   │
│  └──────┬────────┘   └───────────────────────────┘   │
│         │  Weights only (no patient data)             │
└─────────┼───────────────────────────────────────────-─┘
          │
    ┌─────┴──────┬──────────────┐
    ▼            ▼              ▼
┌────────┐  ┌────────┐  ┌────────────┐
│ Node 1 │  │ Node 2 │  │  Node 3    │
│ :8001  │  │ :8002  │  │  :8003     │
│        │  │        │  │            │
│ Local  │  │ Local  │  │ Local      │
│ ECG    │  │ ECG    │  │ ECG        │
│ + AI   │  │ + AI   │  │ + AI       │
│ + UI   │  │ + UI   │  │ + UI       │
└────────┘  └────────┘  └────────────┘
  City         Westside     County
  General      Clinic       Medical
```

Each hospital node:
- Generates/receives ECG signals locally
- Runs real-time arrhythmia inference using the shared FL model
- Hosts its own ICU-style monitoring dashboard
- Sends ONLY model weights to the central server (never patient data)

## Quick Start

### Prerequisites
- Python 3.10+
- pip

### 1. Setup Environment

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

### 2. Prepare Dataset

```powershell
.\.venv\Scripts\python.exe launcher.py prepare-data --profile single_machine
```

### 3. Launch Everything (One Command)

**Option A** — Launcher:
```powershell
.\.venv\Scripts\python.exe launcher.py launch-all --client-count 3
```

**Option B** — Batch file (double-click):
```
start_all.bat
```

**Option C** — PowerShell script:
```powershell
.\start_all.ps1
```

**Option D** — Docker Compose (Recommended for isolated environments):
```powershell
docker-compose up --build
```

### 4. Open the Dashboards

| Dashboard | URL | What It Shows |
|-----------|-----|---------------|
| **Central Orchestrator** | http://127.0.0.1:8000 | Global model stats, hospital node status, retrain controls |
| **City General Hospital** | http://127.0.0.1:8001 | Live ECG waveform, real-time AI predictions, incident log |
| **Westside Clinic** | http://127.0.0.1:8002 | Same — independent local monitor |
| **County Medical Center** | http://127.0.0.1:8003 | Same — independent local monitor |

### 5. Stop

Press `Ctrl+C` in the terminal.

## Project Structure

```text
FedHealth/
├── launcher.py              # Orchestrates all components
├── server.py                # Flower FL server (FedAvg aggregation)
├── client.py                # Flower FL client logic
├── hospital_node.py         # Hospital edge node (inference + local UI + FL client)
├── monitoring_server.py     # Central dashboard API
├── config.yaml              # Training configuration
├── start_all.bat            # One-click Windows launcher
├── start_all.ps1            # PowerShell launcher
├── dashboard/
│   ├── index.html           # Central orchestrator UI
│   ├── hospital_dash.html   # Hospital ICU monitor UI
│   └── static/
│       ├── app.js           # Central dashboard logic
│       └── styles.css       # Design system
├── models/
│   └── ecg_resnet.py        # ECGResNet classifier (5-class)
├── realtime/
│   ├── beat_detector.py     # R-peak detection from ECG signal
│   └── inference_engine.py  # Beat classification engine
├── utils/
│   ├── data_loader.py       # MIT-BIH data partitioning
│   └── runtime.py           # Config/session management
└── runs/                    # Training artifacts (per session)
```

## How Weight Exchange Works

1. **Central server** starts a Flower FL server on port 8080
2. **Hospital nodes** connect as Flower clients
3. Each node **trains locally** on its partition of ECG data
4. After local training, the node sends **only the model weights** (numpy arrays) to the server
5. The server **aggregates** weights using Federated Averaging (FedAvg)
6. The improved global model is sent back to all nodes
7. Nodes update their local inference engine with the new weights
8. This repeats for N training rounds

**No patient data, ECG signals, or inference results ever leave the hospital node.**

## Central Dashboard API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Server health check |
| `/api/sessions` | GET | List training sessions |
| `/api/summary` | GET | Global model accuracy + round count |
| `/api/rounds` | GET | Per-round training metrics |

## Hospital Node API (Local Only)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/ecg_stream` | GET | Latest raw ECG samples from signal generator |
| `/api/live_status` | GET | Current model prediction, confidence, heart rate |
| `/api/local_alerts` | GET | Timestamped incident log |
| `/api/meta` | GET | Hospital name and client ID |

## Tech Stack

- **ML**: PyTorch (ECGResNet), 5-class MIT-BIH arrhythmia classification
- **Federated Learning**: Flower (flwr)
- **Backend**: FastAPI + Uvicorn
- **Frontend**: Vanilla HTML/CSS/JS with HTML5 Canvas
- **Signal Processing**: Custom beat detection from synthetic ECG
