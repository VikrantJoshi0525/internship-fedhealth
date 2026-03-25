# FedHealth — Federated ECG Arrhythmia Detection

A **real-time federated learning system** where multiple ECG machines (hospital/clinic nodes) train local arrhythmia detection models and share **only model weights** — never patient data — with a central server that aggregates them into a superior global model.

## Architecture

```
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

## Key Features

- **Privacy-preserving**: Patient ECG data never leaves the local machine. Only model weights are communicated
- **5-class arrhythmia detection**: Normal (N), Supraventricular (S), Ventricular (V), Fusion (F), Unknown (Q) — AAMI standard
- **Compact 1D ResNet**: ~135K parameters (~0.5 MB), suitable for edge devices. 3 residual blocks with batch normalization
- **Focal Loss**: Handles severe class imbalance in MIT-BIH (82.8% Normal, 0.7% Fusion) by down-weighting easy examples
- **Real-time inference**: WebSocket server for live ECG streaming, R-peak detection, beat-by-beat classification in <5ms
- **Non-IID data handling**: Dirichlet distribution partitioning simulates realistic hospital data heterogeneity
- **Server-side evaluation**: Global model evaluated on centralized test set (DS2) after each FL round
- **Model checkpointing**: Best model saved by macro-F1, per-round checkpoints with automatic cleanup
- **TLS encryption**: Optional gRPC-over-TLS for secure weight transmission
- **Docker deployment**: Full docker-compose setup for server + N clients

## Project Structure

```
FedHealth/
├── client.py                    # Flower FL client (runs on each ECG machine)
├── server.py                    # Flower FL server (central aggregation)
├── config.yaml                  # All hyperparameters and settings
├── requirements.txt             # Python dependencies
├── models/
│   ├── ecg_resnet.py            # 1D ResNet model (~135K params)
│   └── losses.py                # Focal Loss implementation
├── utils/
│   ├── data_loader.py           # MIT-BIH loading, Dirichlet partitioning
│   ├── metrics.py               # Accuracy, F1, confusion matrix, logging
│   └── prepare_data.py          # One-time data preparation script
├── realtime/
│   ├── ecg_stream.py            # WebSocket server for live ECG streaming
│   ├── beat_detector.py         # R-peak detection + beat extraction
│   ├── inference_engine.py      # Real-time beat classification
│   └── alert_manager.py         # Clinical alert generation
├── docker/
│   ├── Dockerfile.server        # Server container image
│   ├── Dockerfile.client        # Client container image
│   ├── client-entrypoint.sh     # Client startup with retry logic
│   └── docker-compose.yml       # Multi-container orchestration
├── certificates/
│   └── generate_certs.sh        # TLS certificate generation
├── checkpoints/                 # Saved model weights
├── logs/                        # Training metrics & alert logs
└── data/                        # Per-client partitions + test set
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Data

**Option A: With MIT-BIH dataset (recommended)**
1. Download from [Kaggle — ECG Heartbeat Categorization](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)
2. Place `mitbih_train.csv` and `mitbih_test.csv` in `./data/`
3. Run partitioning:

```bash
python utils/prepare_data.py --num-clients 5 --alpha 0.5
```

**Option B: Synthetic data (for testing the pipeline)**

```bash
python utils/prepare_data.py --synthetic --num-clients 5
```

### 3. Start Federated Training

**Terminal 1 — Server:**
```bash
python server.py
```

**Terminal 2, 3, 4 — Clients (one per terminal):**
```bash
python client.py --client-id 1
python client.py --client-id 2
python client.py --client-id 3
```

Training starts automatically when `min_clients` (default: 3) are connected.

### 4. Real-Time Inference (after training)

```bash
python -m realtime.ecg_stream
```

Connect via WebSocket (`ws://localhost:8765`) and send ECG samples.

### 5. Docker Deployment

```bash
# Prepare data first
python utils/prepare_data.py --num-clients 3

# Build and run
cd docker
docker compose up --build
```

## Configuration

All settings in `config.yaml`:

| Section | Key | Default | Description |
|---------|-----|---------|-------------|
| `federated.num_rounds` | — | 50 | Number of FL training rounds |
| `federated.min_clients` | — | 3 | Minimum clients before training starts |
| `training.local_epochs` | — | 3 | Epochs per client per FL round |
| `training.learning_rate` | — | 0.001 | Adam optimizer learning rate |
| `training.focal_loss_gamma` | — | 2.0 | Focal loss focusing parameter |
| `data.dirichlet_alpha` | — | 0.5 | Non-IID heterogeneity (lower = more skew) |
| `realtime.sampling_rate` | — | 360 | ECG sampling rate in Hz |
| `realtime.confidence_threshold` | — | 0.8 | Minimum confidence for arrhythmia alert |
| `realtime.consecutive_beats_alert` | — | 3 | Consecutive abnormal beats to trigger alarm |
| `tls.enabled` | — | false | Enable gRPC-over-TLS |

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

```
ECG Device → WebSocket → Circular Buffer → R-Peak Detection → Beat Extraction
                                                                      ↓
   Dashboard ← WebSocket ← Alert Manager ← Inference Engine ← Normalization
```

- Latency: <5ms inference per beat on CPU
- R-peak detection via NeuroKit2 (Hamilton/Pan-Tompkins)
- Confidence thresholding + consecutive-beat voting reduces false alarms
- Critical alerts (sustained V-class) broadcast to all connected dashboards

## WebSocket API

| Message Type | Direction | Description |
|---|---|---|
| Binary (float32[]) | Client → Server | Raw ECG samples |
| `{"type": "ecg_data", "samples": [...]}` | Client → Server | JSON-wrapped ECG data |
| `{"type": "beat_classification", ...}` | Server → Client | Per-beat classification result |
| `{"type": "arrhythmia_alert", ...}` | Server → Client | Clinical arrhythmia alert |
| `{"type": "status"}` | Client → Server | Request server status |
| `{"type": "reload_model"}` | Client → Server | Reload model after new FL round |

## License

For research and educational purposes.