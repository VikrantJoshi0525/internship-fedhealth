# FedHealth: Theory & Architecture

This document explains the underlying theory, feature set, and internal file structure of the **FedHealth** project. For basic setup and running instructions, please see [README.md](./README.md).

## Architecture

```text
┌─────────────────────────────────────────────────────────────┐
│                    CENTRAL FL SERVER                        │
│  ┌─────────────────────────────────────────────────────┐    │
│  │  FedAvg Aggregation  │  Global Model Evaluation     │    │
│  │  Model Checkpointing │  Metrics Logging (CSV)       │    │
│  └─────────────────────────────────────────────────────┘    │
│              ▲ weights          │ global weights             │
└──────────────┼──────────────────┼───────────────────────────┘
               │    gRPC (TLS)    │
    ┌──────────┴─────┬────────────┴──────┬──────────┐
    ▼                ▼                   ▼          ▼
┌────────┐    ┌────────┐          ┌────────┐  ┌────────┐
│ECG     │    │ECG     │          │ECG     │  │ECG     │
│Machine │    │Machine │          │Machine │  │Machine │
│Client 1│    │Client 2│          │Client 3│  │Client N│
│        │    │        │          │        │  │        │
│Local   │    │Local   │          │Local   │  │Local   │
│ResNet  │    │ResNet  │          │ResNet  │  │ResNet  │
│Training│    │Training│          │Training│  │Training│
└────┬───┘    └────┬───┘          └────┬───┘  └────┬───┘
     │             │                   │            │
  Patient       Patient             Patient      Patient
  ECG Data      ECG Data            ECG Data     ECG Data
  (PRIVATE)     (PRIVATE)           (PRIVATE)    (PRIVATE)
```

### Key Features
- **Privacy-preserving**: Patient ECG data never leaves the local machine. Only model weights are communicated.
- **5-class arrhythmia detection**: Normal (N), Supraventricular (S), Ventricular (V), Fusion (F), Unknown (Q) — AAMI standard.
- **Compact 1D ResNet**: ~135K parameters (~0.5 MB), suitable for edge devices. 3 residual blocks with batch normalization.
- **Focal Loss**: Handles severe class imbalance in MIT-BIH (82.8% Normal, 0.7% Fusion) by down-weighting easy examples.
- **Real-time inference**: WebSocket server for live ECG streaming, R-peak detection, beat-by-beat classification in <5ms.
- **Non-IID data handling**: Dirichlet distribution partitioning simulates realistic hospital data heterogeneity.

## File Structure & MVC Pattern

The codebase is logically organized using an **MVC (Model-View-Controller)** pattern conceptually adapted for a Machine Learning application:

### Directory Tree
```text
FedHealth/
├── client.py                    # Flower FL client (runs on each ECG machine)
├── server.py                    # Flower FL server (central aggregation)
├── config.yaml                  # All hyperparameters and settings
├── requirements.txt             # Python dependencies
├── models/
│   ├── ecg_resnet.py            # Neural network architecture
│   └── losses.py                # Custom loss functions
├── utils/
│   ├── data_loader.py           # Data parsing & loader definitions
│   ├── metrics.py               # Evaluation logic
│   └── prepare_data.py          # Script to split dataset
├── realtime/
│   ├── ecg_stream.py            # Active streaming endpoints
│   ├── beat_detector.py         # Waveform processors
│   ├── inference_engine.py      # Connects stream to model
│   └── alert_manager.py         # Triggers for dashboard
└── ... (Docker, logs, checkpoints, certs)
```

### MVC Mapping

- **Model (`models/`, `utils/`)**: 
  Handles the data and business logic of our intelligence layer.
  - `models/ecg_resnet.py` and `losses.py` represent the core data state processing (weights, topologies, loss calculation).
  - `utils/data_loader.py` acts as the data access layer, loading from the local partitions into PyTorch models.

- **View (`realtime/` WebSockets, `logs/`)**: 
  Presents the data to the user/downstream systems.
  - `realtime/ecg_stream.py` pushes real-time telemetry back over WebSockets natively to dashboard frontends.
  - `realtime/alert_manager.py` structures alerts as final presentable view data.

- **Controller (`server.py`, `client.py`, `realtime/inference_engine.py`)**: 
  Coordinates interactions between the View and the Model.
  - `server.py` and `client.py` orchestrate multi-agent training pipelines by pushing logic into the `models/` components based on FL events.
  - `realtime/inference_engine.py` listens to the incoming streams, dispatches them to the `.pt` models, and routes outputs to the `alert_manager.py`.

## Model Details

**ECGResNet** — Compact 1D Residual CNN:
- Input: Single-lead ECG heartbeat, 187 samples (0.52s at 360Hz)
- Conv stem (1→32, k=7) → 3 residual blocks (32→32→64→128) → Global AvgPool → FC classifier
- ~135K trainable parameters, ~0.5 MB
- Batch normalization for FL stability under non-IID data
- Dropout (0.3/0.2) for regularization with small per-client datasets

**Expected performance** on MIT-BIH inter-patient split:
- Overall accuracy: 94–97%
- Macro F1: 82–88%
- V-class sensitivity: 93–96%

## Dataset

Uses the **MIT-BIH Arrhythmia Database** (Kaggle preprocessed):
- 87,554 training beats + 21,892 test beats
- 187 samples per beat, single-lead (MLII)
- 5 AAMI superclasses: N (82.8%), S (2.5%), V (6.6%), F (0.7%), Q (7.4%)
- Non-IID partitioned across clients via Dirichlet distribution (α=0.5)

## Real-Time Pipeline

```text
ECG Device → WebSocket → Circular Buffer → R-Peak Detection → Beat Extraction
                                                                      ↓
   Dashboard ← WebSocket ← Alert Manager ← Inference Engine ← Normalization
```

- Latency: <5ms inference per beat on CPU
- R-peak detection via NeuroKit2 (Hamilton/Pan-Tompkins)
- Confidence thresholding + consecutive-beat voting reduces false alarms
- Critical alerts (sustained V-class) broadcast to all connected dashboards

### WebSocket API

| Message Type | Direction | Description |
|---|---|---|
| Binary (float32[]) | Client → Server | Raw ECG samples |
| `{"type": "ecg_data", "samples": [...]}` | Client → Server | JSON-wrapped ECG data |
| `{"type": "beat_classification"}` | Server → Client | Per-beat classification result |
| `{"type": "arrhythmia_alert"}` | Server → Client | Clinical arrhythmia alert |
| `{"type": "status"}` | Client → Server | Request server status |
| `{"type": "reload_model"}` | Client → Server | Reload model after new FL round |
