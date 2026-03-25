"""
FedHealth Monitoring Server

A FastAPI-based server that exposes:
  - Global FL metrics per round (from logs/server_metrics.csv)
  - Current/best model performance summary
  - Recent arrhythmia alerts (from logs/alerts.jsonl, if present)

and serves a simple HTML/JS dashboard from dashboard/.

Run:
    uvicorn monitoring_server:app --reload --port 8000
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


ROOT_DIR = Path(__file__).resolve().parent
LOGS_DIR = ROOT_DIR / "logs"
DASHBOARD_DIR = ROOT_DIR / "dashboard"
METRICS_CSV = LOGS_DIR / "server_metrics.csv"
ALERTS_LOG = LOGS_DIR / "alerts.jsonl"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"


@dataclass
class RoundMetrics:
    timestamp: str
    round: int
    values: Dict[str, float]


@dataclass
class TrainingSession:
    id: str
    start_time: str
    end_time: str
    num_rounds: int
    rounds: List[RoundMetrics]


def _parse_float(val: str) -> Optional[float]:
    try:
        return float(val)
    except Exception:
        return None


def load_training_sessions() -> List[TrainingSession]:
    if not METRICS_CSV.exists():
        return []

    all_rounds: List[RoundMetrics] = []
    with METRICS_CSV.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                rnd = int(row.get("round", 0))
            except (ValueError, TypeError):
                continue

            timestamp = row.get("timestamp", "")
            values: Dict[str, float] = {}
            for k, v in row.items():
                if k in ("timestamp", "round"):
                    continue
                fv = _parse_float(v)
                if fv is not None:
                    values[k] = fv
            all_rounds.append(RoundMetrics(timestamp=timestamp, round=rnd, values=values))

    if not all_rounds:
        return []

    sessions: List[TrainingSession] = []
    current_session_rounds: List[RoundMetrics] = []

    for i, r in enumerate(all_rounds):
        # New session starts if round is 1 and it's not the very first entry
        if r.round == 1 and i > 0 and current_session_rounds:
            # Finalize the previous session
            start_time = current_session_rounds[0].timestamp
            end_time = current_session_rounds[-1].timestamp
            sessions.append(
                TrainingSession(
                    id=start_time,
                    start_time=start_time,
                    end_time=end_time,
                    num_rounds=len(current_session_rounds),
                    rounds=current_session_rounds,
                )
            )
            current_session_rounds = []  # Start a new session

        current_session_rounds.append(r)

    # Add the last/current session
    if current_session_rounds:
        start_time = current_session_rounds[0].timestamp
        end_time = current_session_rounds[-1].timestamp
        sessions.append(
            TrainingSession(
                id=start_time,
                start_time=start_time,
                end_time=end_time,
                num_rounds=len(current_session_rounds),
                rounds=current_session_rounds,
            )
        )

    # Return sessions in reverse chronological order (most recent first)
    return sessions[::-1]



def load_alerts(limit: int = 50) -> List[Dict[str, Any]]:
    if not ALERTS_LOG.exists():
        return []

    alerts: List[Dict[str, Any]] = []
    with ALERTS_LOG.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                alerts.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    return alerts[-limit:]


app = FastAPI(title="FedHealth Monitoring Server", version="1.0.0")

# Allow local frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Serve static dashboard files
if DASHBOARD_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(DASHBOARD_DIR / "static")), name="static")


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    """Serve the main dashboard HTML page."""
    index_path = DASHBOARD_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard not found. Did you create dashboard/index.html?")
    return FileResponse(str(index_path))


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "metrics_csv_exists": METRICS_CSV.exists(),
        "alerts_log_exists": ALERTS_LOG.exists(),
        "checkpoints_dir_exists": CHECKPOINTS_DIR.exists(),
    }


@app.get("/api/sessions")
async def get_sessions() -> Dict[str, Any]:
    sessions = load_training_sessions()
    return {
        "count": len(sessions),
        "sessions": [s.dict() for s in sessions],
    }


@app.get("/api/rounds")
async def get_rounds(limit: int = 100) -> Dict[str, Any]:
    sessions = load_training_sessions()
    if not sessions:
        return {"count": 0, "rounds": []}
    
    # By default, return rounds from the most recent session
    rounds = sessions[0].rounds
    return {
        "count": len(rounds),
        "rounds": [
            {
                "timestamp": r.timestamp,
                "round": r.round,
                **r.values,
            }
            for r in rounds
        ],
    }


@app.get("/api/summary")
async def get_summary() -> Dict[str, Any]:
    sessions = load_training_sessions()
    if not sessions:
        return {"has_data": False}

    # Summary is based on the most recent session
    latest_session = sessions[0]
    rounds = latest_session.rounds
    latest_round_metrics = rounds[-1]

    # Find best round by macro_f1 if available
    best_round_num = latest_round_metrics.round
    best_macro = latest_round_metrics.values.get("macro_f1", 0.0)
    for r in rounds:
        mf = r.values.get("macro_f1")
        if mf is not None and mf > best_macro:
            best_macro = mf
            best_round_num = r.round

    # Check for best checkpoint file
    best_checkpoint = None
    if CHECKPOINTS_DIR.exists():
        candidate = CHECKPOINTS_DIR / "global_model_best.pt"
        if candidate.exists():
            best_checkpoint = str(candidate)

    return {
        "has_data": True,
        "session_id": latest_session.id,
        "latest_round": latest_round_metrics.round,
        "latest_metrics": latest_round_metrics.values,
        "best_round": best_round_num,
        "best_macro_f1": best_macro,
        "num_rounds": len(rounds),
        "best_checkpoint": best_checkpoint,
    }


@app.get("/api/alerts")
async def get_alerts(limit: int = 50) -> Dict[str, Any]:
    alerts = load_alerts(limit=limit)
    return {
        "count": len(alerts),
        "alerts": alerts,
    }


@app.get("/api/checkpoints")
async def get_checkpoints() -> Dict[str, Any]:
    if not CHECKPOINTS_DIR.exists():
        return {"checkpoints": []}

    files = sorted(
        [
            {
                "name": p.name,
                "path": str(p),
                "modified": datetime.fromtimestamp(p.stat().st_mtime).isoformat(),
            }
            for p in CHECKPOINTS_DIR.glob("*.pt")
        ],
        key=lambda x: x["name"],
    )
    return {"checkpoints": files}
