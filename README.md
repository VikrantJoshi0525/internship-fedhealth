# FedHealth — Federated ECG Arrhythmia Detection

A **real-time federated learning system** where multiple ECG machines (hospital/clinic nodes) train local arrhythmia detection models and share **only model weights** — never patient data — with a central server that aggregates them into a superior global model.

> **Note:** For theoretical background, architecture, and detailed file structure (MVC pattern), please see [THEORY.md](./THEORY.md).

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
docker-compose up --build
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

## License

For research and educational purposes.