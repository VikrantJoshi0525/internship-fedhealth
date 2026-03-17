"""
WebSocket server for real-time ECG streaming and arrhythmia classification.

Accepts live ECG sample streams from devices via WebSocket,
detects R-peaks, classifies individual heartbeats using the
federated-trained global model, and pushes results back to clients.

Architecture:
    [ECG Device] → WebSocket → [This Server] → Beat Detection → Inference → Alert
                                                                              ↓
                                            [Dashboard/App] ← WebSocket ← [Results]

Usage:
    python -m realtime.ecg_stream
    python -m realtime.ecg_stream --host 0.0.0.0 --port 8765
"""

import argparse
import asyncio
import json
import os
import struct
import sys
import time
from typing import Optional

import numpy as np
import yaml

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from realtime.beat_detector import BeatDetector
from realtime.inference_engine import InferenceEngine
from realtime.alert_manager import AlertManager

try:
    import websockets
    HAS_WEBSOCKETS = True
except ImportError:
    HAS_WEBSOCKETS = False
    print("[WARNING] websockets not installed. Install with: pip install websockets")


def load_config(config_path: str = "config.yaml") -> dict:
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    return {}


class ECGStreamServer:
    """
    WebSocket server for real-time ECG monitoring.

    Handles:
        - Multiple concurrent client connections (one per ECG device)
        - Binary ECG data frames (packed float32 arrays)
        - JSON control messages (start/stop/status)
        - Beat-by-beat classification with alert generation
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8765,
        sampling_rate: int = 360,
        buffer_size: int = 2000,
        checkpoint_path: str = "./checkpoints/global_model_best.pt",
        confidence_threshold: float = 0.8,
        consecutive_beats_alert: int = 3,
    ):
        self.host = host
        self.port = port
        self.sampling_rate = sampling_rate
        self.buffer_size = buffer_size
        self.checkpoint_path = checkpoint_path
        self.confidence_threshold = confidence_threshold
        self.consecutive_beats_alert = consecutive_beats_alert

        # Initialize inference engine (shared across all connections)
        self.inference_engine = InferenceEngine(
            checkpoint_path=checkpoint_path,
            confidence_threshold=confidence_threshold,
            consecutive_beats_alert=consecutive_beats_alert,
        )

        # Alert manager
        self.alert_manager = AlertManager()

        # Track connected clients
        self.connected_clients = set()

        # Per-client beat detectors
        self.client_detectors = {}

    async def handle_client(self, websocket):
        """Handle a single WebSocket client connection."""
        client_id = f"{websocket.remote_address[0]}:{websocket.remote_address[1]}"
        self.connected_clients.add(websocket)

        # Create a beat detector for this client
        detector = BeatDetector(
            sampling_rate=self.sampling_rate,
            buffer_size=self.buffer_size,
        )
        self.client_detectors[client_id] = detector

        print(f"[ECGStream] Client connected: {client_id}")
        print(f"[ECGStream] Active connections: {len(self.connected_clients)}")

        # Send welcome message
        await websocket.send(json.dumps({
            "type": "connected",
            "message": "FedHealth ECG Stream Server",
            "sampling_rate": self.sampling_rate,
            "model_loaded": os.path.exists(self.checkpoint_path),
        }))

        try:
            async for message in websocket:
                await self._process_message(websocket, client_id, detector, message)
        except websockets.exceptions.ConnectionClosed:
            print(f"[ECGStream] Client disconnected: {client_id}")
        finally:
            self.connected_clients.discard(websocket)
            del self.client_detectors[client_id]
            print(f"[ECGStream] Active connections: {len(self.connected_clients)}")

    async def _process_message(self, websocket, client_id, detector, message):
        """Process an incoming WebSocket message."""

        if isinstance(message, bytes):
            # Binary frame: packed float32 ECG samples
            samples = np.frombuffer(message, dtype=np.float32)
            await self._process_ecg_samples(websocket, client_id, detector, samples)

        elif isinstance(message, str):
            # JSON control message
            try:
                data = json.loads(message)
                msg_type = data.get("type", "")

                if msg_type == "ecg_data":
                    # JSON-wrapped ECG data (alternative to binary)
                    samples = np.array(data["samples"], dtype=np.float32)
                    await self._process_ecg_samples(websocket, client_id, detector, samples)

                elif msg_type == "status":
                    # Return server status
                    stats = self.inference_engine.get_stats()
                    stats["connected_clients"] = len(self.connected_clients)
                    stats["alerts_summary"] = self.alert_manager.get_alert_summary()
                    await websocket.send(json.dumps({"type": "status", **stats}))

                elif msg_type == "reload_model":
                    # Reload model (after new FL round completes)
                    self.inference_engine.reload_model()
                    await websocket.send(json.dumps({
                        "type": "model_reloaded",
                        "message": "Model reloaded from checkpoint"
                    }))

                elif msg_type == "reset":
                    # Reset beat detector state
                    detector.reset()
                    await websocket.send(json.dumps({
                        "type": "reset_done",
                        "message": "Beat detector reset"
                    }))

                else:
                    await websocket.send(json.dumps({
                        "type": "error",
                        "message": f"Unknown message type: {msg_type}"
                    }))

            except json.JSONDecodeError:
                await websocket.send(json.dumps({
                    "type": "error",
                    "message": "Invalid JSON"
                }))

    async def _process_ecg_samples(self, websocket, client_id, detector, samples):
        """
        Process incoming ECG samples:
        1. Add to circular buffer
        2. Detect new R-peaks
        3. Extract and classify beats
        4. Send results back to client
        """
        # Add samples to the detector's buffer
        detector.add_samples(samples)

        # Detect new beats
        new_beats = detector.detect_new_beats()

        # Classify each new beat and send results
        for beat_signal, global_idx in new_beats:
            # Run inference
            result = self.inference_engine.classify_beat(beat_signal)

            # Process through alert manager
            alert_msg = self.alert_manager.process_classification(
                result, patient_id=client_id
            )

            if alert_msg:
                alert_msg["beat_index"] = global_idx
                await websocket.send(json.dumps(alert_msg))

                # If it's a critical alert, broadcast to all connected clients
                if alert_msg.get("type") == "arrhythmia_alert":
                    if alert_msg.get("severity") == "critical":
                        await self._broadcast_alert(alert_msg, exclude=websocket)

    async def _broadcast_alert(self, alert: dict, exclude=None):
        """Broadcast a critical alert to all connected clients."""
        message = json.dumps(alert)
        for client in self.connected_clients:
            if client != exclude:
                try:
                    await client.send(message)
                except Exception:
                    pass

    async def start(self):
        """Start the WebSocket server."""
        if not HAS_WEBSOCKETS:
            print("[ECGStream] ERROR: websockets library not installed")
            return

        print(f"[ECGStream] Starting ECG Stream Server on ws://{self.host}:{self.port}")
        print(f"[ECGStream] Sampling rate: {self.sampling_rate} Hz")
        print(f"[ECGStream] Model checkpoint: {self.checkpoint_path}")
        print(f"[ECGStream] Confidence threshold: {self.confidence_threshold}")

        async with websockets.serve(self.handle_client, self.host, self.port):
            print(f"[ECGStream] Server running. Waiting for connections...")
            await asyncio.Future()  # Run forever


def main():
    parser = argparse.ArgumentParser(description="FedHealth ECG Stream Server")
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    rt_cfg = cfg.get("realtime", {})

    server = ECGStreamServer(
        host=args.host or rt_cfg.get("websocket_host", "0.0.0.0"),
        port=args.port or rt_cfg.get("websocket_port", 8765),
        sampling_rate=rt_cfg.get("sampling_rate", 360),
        buffer_size=rt_cfg.get("buffer_size", 2000),
        checkpoint_path=rt_cfg.get("checkpoint_path", "./checkpoints/global_model_best.pt"),
        confidence_threshold=rt_cfg.get("confidence_threshold", 0.8),
        consecutive_beats_alert=rt_cfg.get("consecutive_beats_alert", 3),
    )

    asyncio.run(server.start())


if __name__ == "__main__":
    main()
