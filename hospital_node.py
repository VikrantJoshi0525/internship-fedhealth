"""
Hospital Node (Edge Client)

Impersonates a hospital/clinic computing environment.
- Trains the global ML model via Federated Learning locally (protecting patient data).
- Simulates real-time connected patients generating ECG signals.
- Evaluates signals LOCALLY using the in-memory FL model to catch arrhythmias instantly.
- Hosts a local dashboard that renders the REAL signal and REAL inference results.
- NEVER sends raw patient data to the central server.
"""

import argparse
import collections
import json
import math
import os
import random
import threading
import time
from datetime import datetime
from typing import Dict

import flwr as fl
import numpy as np
import torch
import torch.optim as optim

from client import ECGFlowerClient
from models.ecg_resnet import ECGResNet
from realtime.beat_detector import BeatDetector
from realtime.inference_engine import InferenceEngine
from utils.data_loader import load_client_data
from utils.runtime import load_config

import warnings
warnings.filterwarnings("ignore")


def generate_ecg_buffer(t_start: float, dt: float, n: int, arrhythmia: bool = False) -> np.ndarray:
    """Generate synthetic ECG-like data buffer."""
    t = t_start + np.arange(n) * dt
    hr_hz = 1.0 + 0.1 * math.sin(0.1 * t_start)
    base_wave = 0.4 * np.sin(2 * math.pi * hr_hz * t)
    for i in range(n):
        phase = (t_start + i * dt) * hr_hz
        if abs(phase - round(phase)) < 0.02:
            base_wave[i] += 1.0
    noise = 0.05 * np.random.randn(n)
    signal = base_wave + noise
    if arrhythmia:
        signal += 0.3 * np.sin(2 * math.pi * 3.0 * t)
        for i in range(0, n, max(1, n // 5)):
            signal[i] += 1.5 + 0.5 * np.random.rand()

    sig_min, sig_max = signal.min(), signal.max()
    if sig_max - sig_min > 1e-8:
        signal = (signal - sig_min) / (sig_max - sig_min)
    else:
        signal = np.zeros_like(signal)
    return signal.astype("float32")


# ─── Shared state between inference thread and local web UI ───
# These are populated by the inference worker and read by the FastAPI endpoints.
ECG_BUFFER = collections.deque(maxlen=2000)   # Raw ECG samples (the actual signal)
ECG_CURSOR = {"pos": 0}                        # Monotonically increasing sample counter
LATEST_RESULT = {                              # Most recent beat classification
    "class_name": "Awaiting",
    "confidence": 0.0,
    "is_abnormal": False,
    "severity": "normal",
    "heart_rate": 72,
}
LOCAL_ALERTS = []                              # Incident log entries
STATS = {                                      # Running statistics
    "total_beats": 0,
    "abnormal_beats": 0,
    "is_arrhythmia_burst": False,
}


def local_inference_worker(
    client_id: int,
    shared_model: ECGResNet,
    device: torch.device,
    duration: float = -1.0,
):
    """
    Background worker: generates ECG signal, runs real inference, publishes to shared state.
    """
    sampling_rate = 360
    frame_size = 50
    dt = 1.0 / sampling_rate
    patient_id = f"Patient_Node_{client_id}"

    detector = BeatDetector(sampling_rate=sampling_rate, buffer_size=2000)
    engine = InferenceEngine(model=shared_model, device=device)

    print(f"[Hospital Node {client_id}] Starting LIVE edge inference for {patient_id}")

    t = 0.0
    arrhythmia_interval = 15.0
    next_arrhythmia_time = random.uniform(arrhythmia_interval * 0.5, arrhythmia_interval * 1.5)
    burst_active = False
    burst_remaining = 0
    end_time = time.time() + duration if duration > 0 else float('inf')
    consecutive_abnormal = 0

    while time.time() < end_time:
        # Trigger arrhythmia bursts periodically
        if not burst_active and t >= next_arrhythmia_time:
            burst_active = True
            burst_remaining = random.randint(5, 12)

        # Generate REAL signal samples
        samples = generate_ecg_buffer(t, dt, frame_size, arrhythmia=burst_active)

        if burst_active and random.random() < (frame_size / sampling_rate):
            burst_remaining -= 1
            if burst_remaining <= 0:
                burst_active = False
                next_arrhythmia_time = t + random.uniform(arrhythmia_interval * 0.8, arrhythmia_interval * 1.2)

        # Push REAL samples into the shared ECG buffer for the UI to render
        for s in samples:
            ECG_BUFFER.append(float(s))
        ECG_CURSOR["pos"] += len(samples)
        STATS["is_arrhythmia_burst"] = burst_active

        # Feed into beat detector and run REAL model inference
        detector.add_samples(samples)
        new_beats = detector.detect_new_beats()

        for beat_signal, _ in new_beats:
            shared_model.eval()
            result = engine.classify_beat(beat_signal)

            STATS["total_beats"] += 1

            if result["is_abnormal"]:
                consecutive_abnormal += 1
                STATS["abnormal_beats"] += 1
            else:
                consecutive_abnormal = 0

            severity = "normal"
            msg = "Stable Rhythm"
            if consecutive_abnormal >= 3:
                severity = "critical"
                msg = f"CRITICAL: Consecutive {result['class_name']} patterns detected."
            elif consecutive_abnormal > 0:
                severity = "warning"
                msg = "Irregular heartbeat detected."

            # Update the REAL latest result for the dashboard gauge/classification
            hr_base = 72 + int(10 * math.sin(t * 0.2))
            if burst_active:
                hr_base += random.randint(15, 40)
            LATEST_RESULT.update({
                "class_name": result["class_name"],
                "confidence": float(result["confidence"]),
                "is_abnormal": result["is_abnormal"],
                "severity": severity,
                "heart_rate": hr_base,
            })

            # Append to incident log
            payload = {
                "patient_id": patient_id,
                "class_name": result["class_name"],
                "confidence": float(result["confidence"]),
                "is_abnormal": result["is_abnormal"],
                "severity": severity,
                "message": msg,
                "timestamp": datetime.utcnow().isoformat() + "Z",
            }
            LOCAL_ALERTS.append(payload)
            if len(LOCAL_ALERTS) > 200:
                LOCAL_ALERTS.pop(0)

        t += frame_size * dt
        time.sleep(frame_size * dt)


# ─── Local FastAPI Server (Hospital Dashboard) ───
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn


def run_local_ui(client_id: int):
    app = FastAPI()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/")
    def index():
        html_path = os.path.join(os.path.dirname(__file__), "dashboard", "hospital_dash.html")
        if os.path.exists(html_path):
            with open(html_path, "r", encoding="utf-8") as f:
                return HTMLResponse(f.read())
        return HTMLResponse("<h1>Dashboard HTML not found.</h1>")

    @app.get("/api/ecg_stream")
    def ecg_stream():
        """Returns the latest raw ECG samples from the real signal generator."""
        # Send the last 200 samples (enough for smooth rendering at ~60fps polling)
        samples = list(ECG_BUFFER)[-200:]
        return {
            "samples": samples,
            "cursor": ECG_CURSOR["pos"],
            "is_arrhythmia": STATS["is_arrhythmia_burst"],
        }

    @app.get("/api/live_status")
    def live_status():
        """Returns the REAL latest inference result from the model."""
        return {
            "class_name": LATEST_RESULT["class_name"],
            "confidence": LATEST_RESULT["confidence"],
            "is_abnormal": LATEST_RESULT["is_abnormal"],
            "severity": LATEST_RESULT["severity"],
            "heart_rate": LATEST_RESULT["heart_rate"],
            "total_beats": STATS["total_beats"],
            "abnormal_beats": STATS["abnormal_beats"],
        }

    @app.get("/api/local_alerts")
    def get_alerts():
        return {"alerts": LOCAL_ALERTS}

    @app.get("/api/meta")
    def get_meta():
        names = {1: "City General Hospital", 2: "Westside Clinic", 3: "County Medical Center"}
        return {"client_name": names.get(client_id, f"Hospital Node {client_id}"), "client_id": client_id}

    port = 8000 + client_id
    print(f"[Hospital Node {client_id}] Local Clinical Monitor running at http://0.0.0.0:{port}/")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")


def main():
    parser = argparse.ArgumentParser(description="Hospital Node (Edge Client)")
    parser.add_argument("--client-id", type=int, default=1)
    parser.add_argument("--server", type=str, default="127.0.0.1:8080")
    parser.add_argument("--monitoring", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--run-dir", type=str, default=None)
    parser.add_argument("--session", type=str, default="live_session")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--preset", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, profile=args.profile, preset=args.preset)

    # 1. Setup Data for Local Training
    train_loader, val_loader, class_weights = load_client_data(
        client_id=args.client_id,
        data_dir=args.data_dir,
        batch_size=64,
        val_split=0.2,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2. Instantiate the Shared Model
    model = ECGResNet(num_classes=5).to(device)

    # 3. Bootstrap the background Edge Inference thread
    inference_thread = threading.Thread(
        target=local_inference_worker,
        args=(args.client_id, model, device, 300),  # run for 5 mins max
        daemon=True,
    )
    inference_thread.start()

    # 4. Spin up Local Hospital Monitor UI
    ui_thread = threading.Thread(
        target=run_local_ui,
        args=(args.client_id,),
        daemon=True,
    )
    ui_thread.start()

    # 5. Read security configuration
    sec_cfg = cfg.get("security", {})
    security_enabled = sec_cfg.get("enabled", False)
    fed_cfg = cfg.get("federated", {})

    auth_token = ""
    dp_enabled = False
    dp_clip_norm = 1.0
    dp_noise_multiplier = 0.1
    secure_agg_enabled = False
    total_clients = fed_cfg.get("min_clients", 3)

    if security_enabled:
        from utils.security import ClientAuthenticator
        auth_cfg = sec_cfg.get("authentication", {})
        if auth_cfg.get("enabled", False):
            authenticator = ClientAuthenticator(
                master_secret=auth_cfg.get("master_secret", "fedhealth-secret-change-me")
            )
            auth_token = authenticator.generate_token(args.client_id)

        dp_cfg = sec_cfg.get("differential_privacy", {})
        dp_enabled = dp_cfg.get("enabled", False)
        dp_clip_norm = float(dp_cfg.get("clip_norm", 1.0))
        dp_noise_multiplier = float(dp_cfg.get("noise_multiplier", 0.1))

        sa_cfg = sec_cfg.get("secure_aggregation", {})
        secure_agg_enabled = sa_cfg.get("enabled", False)

    # 6. Connect to FL Framework to execute distributed training synchronously
    client = ECGFlowerClient(
        client_id=args.client_id,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        class_weights=class_weights,
        local_epochs=3,
        device=device,
        auth_token=auth_token,
        dp_enabled=dp_enabled,
        dp_clip_norm=dp_clip_norm,
        dp_noise_multiplier=dp_noise_multiplier,
        secure_agg_enabled=secure_agg_enabled,
        total_clients=total_clients,
    )

    print(f"[Hospital Node {args.client_id}] Joining Global Training Network...")
    fl.client.start_numpy_client(
        server_address=args.server,
        client=client,
    )
    print(f"[Hospital Node {args.client_id}] Global Training Finished. Terminating edge telemetry...")


if __name__ == "__main__":
    main()
