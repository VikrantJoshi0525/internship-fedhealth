"""
Demo ECG streaming client for FedHealth realtime server.

Simulates an ECG device by generating synthetic ECG-like waveforms
with occasional arrhythmia bursts, and streams them over WebSocket
to the realtime ECG server (realtime/ecg_stream.py).

Run (after starting the ECG stream server):

    # In one terminal
    python -m realtime.ecg_stream

    # In another terminal
    python demo_ecg_client.py --duration 60

You should see beat classifications and arrhythmia alerts printed here,
and also appearing in your dashboard if it's connected.
"""

import argparse
import asyncio
import json
import math
import os
import random
from typing import List

import numpy as np

try:
    import websockets
except ImportError:
    raise SystemExit("Please install websockets: pip install websockets")


async def stream_ecg(
    uri: str = "ws://localhost:8765",
    duration: float = 60.0,
    sampling_rate: int = 360,
    frame_size: int = 50,
    arrhythmia_interval: float = 15.0,
) -> None:
    """Stream synthetic ECG data to the realtime server.

    Args:
        uri: WebSocket URI of the ECG stream server
        duration: total streaming duration in seconds
        sampling_rate: samples per second
        frame_size: number of samples per WebSocket frame
        arrhythmia_interval: roughly how often (seconds) to inject
                             an arrhythmia burst
    """
    print(f"[DemoClient] Connecting to {uri} ...")
    async with websockets.connect(uri) as ws:
        # Receive welcome message
        msg = await ws.recv()
        print(f"[DemoClient] Server says: {msg}")

        total_frames = int(duration * sampling_rate // frame_size)
        t = 0.0
        dt = 1.0 / sampling_rate

        # Schedule next arrhythmia burst
        next_arrhythmia_time = random.uniform(arrhythmia_interval * 0.5, arrhythmia_interval * 1.5)
        burst_active = False
        burst_remaining_beats = 0

        print(f"[DemoClient] Streaming for {duration} seconds ({total_frames} frames)...")
        print("[DemoClient] Watch the ECG stream server / dashboard for alerts.")

        for frame_idx in range(total_frames):
            # Decide if we should start an arrhythmia burst
            if not burst_active and t >= next_arrhythmia_time:
                burst_active = True
                burst_remaining_beats = random.randint(5, 12)  # 5-12 abnormal beats
                print(f"[DemoClient] >>> Starting arrhythmia burst at t={t:.1f}s ({burst_remaining_beats} beats)")

            # Generate one frame of ECG-like samples
            samples = generate_ecg_frame(
                t_start=t,
                dt=dt,
                n=frame_size,
                arrhythmia=burst_active,
            )

            # Decrease remaining beats if in burst
            if burst_active:
                # Roughly estimate beats per second ~ 1
                if random.random() < (frame_size / sampling_rate):
                    burst_remaining_beats -= 1
                    if burst_remaining_beats <= 0:
                        burst_active = False
                        next_arrhythmia_time = t + random.uniform(arrhythmia_interval * 0.8, arrhythmia_interval * 1.2)
                        print(f"[DemoClient] <<< Arrhythmia burst ended. Next burst after t~{next_arrhythmia_time:.1f}s")

            # Send as binary float32
            await ws.send(samples.astype("float32").tobytes())

            # Optionally, receive and print any messages (classifications/alerts)
            await _drain_messages(ws)

            # Advance time
            t += frame_size * dt

            # Sleep to simulate real-time streaming
            await asyncio.sleep(frame_size * dt)

        print("[DemoClient] Streaming finished.")


def generate_ecg_frame(t_start: float, dt: float, n: int, arrhythmia: bool = False) -> np.ndarray:
    """Generate a frame of synthetic ECG-like data.

    Normal beats: clean-ish sinus rhythm with noise
    Arrhythmia: add sharper, higher peaks and irregularity
    """
    t = t_start + np.arange(n) * dt

    # Base heart rate ~60 bpm => 1 Hz fundamental
    hr_hz = 1.0
    # Slight variability
    hr_hz += 0.1 * math.sin(0.1 * t_start)

    # PQRST-like shape using a sum of gaussians on a sine carrier
    base_wave = 0.4 * np.sin(2 * math.pi * hr_hz * t)

    # Add R-peak impulses at ~1 Hz
    for i in range(n):
        # R-peaks every ~1s with jitter
        phase = (t_start + i * dt) * hr_hz
        if abs(phase - round(phase)) < 0.02:
            base_wave[i] += 1.0

    # Noise
    noise = 0.05 * np.random.randn(n)

    signal = base_wave + noise

    if arrhythmia:
        # Stronger, more frequent peaks and baseline wander
        signal += 0.3 * np.sin(2 * math.pi * 3.0 * t)  # higher frequency
        for i in range(0, n, max(1, n // 5)):
            signal[i] += 1.5 + 0.5 * np.random.rand()

    # Normalize to [0, 1]
    sig_min, sig_max = signal.min(), signal.max()
    if sig_max - sig_min > 1e-8:
        signal = (signal - sig_min) / (sig_max - sig_min)
    else:
        signal = np.zeros_like(signal)

    return signal.astype("float32")


async def _drain_messages(ws, max_messages: int = 5) -> None:
    """Read and print up to max_messages from the server without blocking too long."""
    for _ in range(max_messages):
        try:
            msg = await asyncio.wait_for(ws.recv(), timeout=0.01)
        except asyncio.TimeoutError:
            break
        except Exception:
            break

        try:
            data = json.loads(msg)
        except Exception:
            print(f"[Server] {msg}")
            continue

        msg_type = data.get("type")
        if msg_type == "beat_classification":
            cls = data.get("class_name", "?")
            conf = data.get("confidence", 0.0)
            abnormal = data.get("is_abnormal", False)
            print(f"[Beat] class={cls}  conf={conf:.2f}  abnormal={abnormal}")
        elif msg_type == "arrhythmia_alert":
            print("[ALERT]", data.get("message", "Arrhythmia detected"))
        else:
            # Other messages (status, connected, etc.)
            print(f"[Server] {data}")


def main() -> None:
    parser = argparse.ArgumentParser(description="FedHealth Demo ECG Client")
    parser.add_argument("--uri", type=str, default="ws://localhost:8765", help="WebSocket URI")
    parser.add_argument("--duration", type=float, default=60.0, help="Streaming duration in seconds")
    parser.add_argument("--sampling-rate", type=int, default=360, help="Sampling rate (Hz)")
    parser.add_argument("--frame-size", type=int, default=50, help="Samples per frame")
    parser.add_argument("--arrhythmia-interval", type=float, default=15.0, help="Seconds between arrhythmia bursts")
    args = parser.parse_args()

    asyncio.run(
        stream_ecg(
            uri=args.uri,
            duration=args.duration,
            sampling_rate=args.sampling_rate,
            frame_size=args.frame_size,
            arrhythmia_interval=args.arrhythmia_interval,
        )
    )


if __name__ == "__main__":
    main()
