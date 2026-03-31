"""
Shared runtime configuration and run artifact helpers for FedHealth.

The project has multiple entrypoints (server, client, monitoring, realtime,
evaluation, launcher). This module gives them a single source of truth for:
    - loading profile-aware configuration
    - resolving project-relative paths
    - creating and discovering session-scoped run directories
"""

from __future__ import annotations

import json
import os
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _to_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def _normalize_paths_in_section(section: Dict[str, Any], path_keys: Iterable[str]) -> Dict[str, Any]:
    normalized = deepcopy(section)
    for key in path_keys:
        if key in normalized and normalized[key] is not None:
            normalized[key] = str(_to_path(normalized[key]))
    return normalized


def load_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    profile: Optional[str] = None,
    preset: Optional[str] = None,
) -> Dict[str, Any]:
    """Load config.yaml, apply a deployment profile, then apply an optional preset."""
    raw_path = _to_path(config_path)
    with raw_path.open("r", encoding="utf-8") as handle:
        raw_cfg = yaml.safe_load(handle) or {}

    cfg = deepcopy(raw_cfg)
    profiles = cfg.pop("profiles", {})
    presets = cfg.pop("presets", {})

    selected_profile = profile or cfg.get("deployment", {}).get("default_profile") or "single_machine"
    profile_override = profiles.get(selected_profile, {})
    cfg = _deep_merge(cfg, profile_override)

    if preset:
        preset_override = presets.get(preset)
        if preset_override is None:
            raise KeyError(f"Unknown preset '{preset}'. Available presets: {sorted(presets)}")
        cfg = _deep_merge(cfg, preset_override)

    cfg.setdefault("deployment", {})
    cfg["deployment"]["active_profile"] = selected_profile
    cfg["deployment"]["active_preset"] = preset

    # Normalize commonly used paths so all entrypoints can depend on absolutes.
    cfg["paths"] = _normalize_paths_in_section(
        cfg.get("paths", {}),
        (
            "data_dir",
            "test_data_dir",
            "runs_dir",
            "latest_run_pointer",
            "latest_manifest_path",
            "legacy_checkpoints_dir",
            "legacy_logs_dir",
            "certificates_dir",
        ),
    )
    cfg["tls"] = _normalize_paths_in_section(
        cfg.get("tls", {}),
        ("ca_cert", "server_cert", "server_key"),
    )
    return cfg


@dataclass
class RunContext:
    run_id: str
    run_dir: str
    checkpoints_dir: str
    logs_dir: str
    metrics_path: str
    alerts_path: str
    manifest_path: str
    config_snapshot_path: str
    best_checkpoint_path: str
    final_model_path: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def get_runs_root(cfg: Dict[str, Any]) -> Path:
    return Path(cfg.get("paths", {}).get("runs_dir", PROJECT_ROOT / "runs"))


def get_latest_run_pointer(cfg: Dict[str, Any]) -> Path:
    pointer = cfg.get("paths", {}).get("latest_run_pointer")
    if pointer:
        return Path(pointer)
    return get_runs_root(cfg) / "latest_run.json"


def get_latest_manifest_pointer(cfg: Dict[str, Any]) -> Path:
    manifest_pointer = cfg.get("paths", {}).get("latest_manifest_path")
    if manifest_pointer:
        return Path(manifest_pointer)
    return get_runs_root(cfg) / "latest_manifest.json"


def create_run_context(
    cfg: Dict[str, Any],
    run_id: Optional[str] = None,
    run_dir: Optional[str | Path] = None,
    write_latest_pointer: bool = True,
) -> RunContext:
    """Create the directories and manifest locations for a training/eval session."""
    if run_dir is None:
        run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        run_path = get_runs_root(cfg) / run_id
    else:
        run_path = _to_path(run_dir)
        run_id = run_id or run_path.name

    checkpoints_dir = run_path / "checkpoints"
    logs_dir = run_path / "logs"
    manifests_dir = run_path / "manifests"
    for directory in (run_path, checkpoints_dir, logs_dir, manifests_dir):
        directory.mkdir(parents=True, exist_ok=True)

    context = RunContext(
        run_id=run_id,
        run_dir=str(run_path),
        checkpoints_dir=str(checkpoints_dir),
        logs_dir=str(logs_dir),
        metrics_path=str(logs_dir / "server_metrics.csv"),
        alerts_path=str(logs_dir / "alerts.jsonl"),
        manifest_path=str(manifests_dir / "run_manifest.json"),
        config_snapshot_path=str(manifests_dir / "config_snapshot.yaml"),
        best_checkpoint_path=str(checkpoints_dir / "global_model_best.pt"),
        final_model_path=str(checkpoints_dir / "final_global_model.pth"),
    )

    with Path(context.config_snapshot_path).open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)

    _write_run_manifest(context, {"status": "initialized", "updated_at": datetime.now(timezone.utc).isoformat()})

    if write_latest_pointer:
        pointer = get_latest_run_pointer(cfg)
        pointer.parent.mkdir(parents=True, exist_ok=True)
        pointer.write_text(
            json.dumps({"run_id": context.run_id, "run_dir": context.run_dir}, indent=2),
            encoding="utf-8",
        )
        get_latest_manifest_pointer(cfg).write_text(
            json.dumps(context.to_dict(), indent=2),
            encoding="utf-8",
        )

    return context


def _write_run_manifest(context: RunContext, payload: Dict[str, Any]) -> None:
    manifest_path = Path(context.manifest_path)
    data = context.to_dict()
    data.update(payload)
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def update_run_manifest(context: RunContext, **updates: Any) -> None:
    manifest_path = Path(context.manifest_path)
    if manifest_path.exists():
        current = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        current = context.to_dict()
    current.update(updates)
    manifest_path.write_text(json.dumps(current, indent=2), encoding="utf-8")


def load_run_context(run_dir: str | Path) -> RunContext:
    run_path = _to_path(run_dir)
    manifest_path = run_path / "manifests" / "run_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Run manifest not found at {manifest_path}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    return RunContext(
        run_id=payload["run_id"],
        run_dir=payload["run_dir"],
        checkpoints_dir=payload["checkpoints_dir"],
        logs_dir=payload["logs_dir"],
        metrics_path=payload["metrics_path"],
        alerts_path=payload["alerts_path"],
        manifest_path=payload["manifest_path"],
        config_snapshot_path=payload["config_snapshot_path"],
        best_checkpoint_path=payload["best_checkpoint_path"],
        final_model_path=payload["final_model_path"],
    )


def resolve_run_context(
    cfg: Dict[str, Any],
    run_dir: Optional[str | Path] = None,
    allow_legacy: bool = True,
) -> RunContext:
    """Resolve an explicit run, the latest run, or a legacy root-level layout."""
    if run_dir is not None:
        return load_run_context(run_dir)

    pointer = get_latest_run_pointer(cfg)
    if pointer.exists():
        payload = json.loads(pointer.read_text(encoding="utf-8"))
        return load_run_context(payload["run_dir"])

    if allow_legacy:
        return get_legacy_run_context(cfg)

    raise FileNotFoundError("No run context could be resolved")


def get_legacy_run_context(cfg: Dict[str, Any]) -> RunContext:
    legacy_checkpoints = Path(
        cfg.get("paths", {}).get("legacy_checkpoints_dir", PROJECT_ROOT / "checkpoints")
    )
    legacy_logs = Path(cfg.get("paths", {}).get("legacy_logs_dir", PROJECT_ROOT / "logs"))
    legacy_run = PROJECT_ROOT / "legacy_run"
    return RunContext(
        run_id="legacy",
        run_dir=str(legacy_run),
        checkpoints_dir=str(legacy_checkpoints),
        logs_dir=str(legacy_logs),
        metrics_path=str(legacy_logs / "server_metrics.csv"),
        alerts_path=str(legacy_logs / "alerts.jsonl"),
        manifest_path=str(legacy_run / "run_manifest.json"),
        config_snapshot_path=str(legacy_run / "config_snapshot.yaml"),
        best_checkpoint_path=str(legacy_checkpoints / "global_model_best.pt"),
        final_model_path=str(legacy_checkpoints / "final_global_model.pth"),
    )


def discover_run_manifests(cfg: Dict[str, Any]) -> list[Dict[str, Any]]:
    """Return known runs, newest first, falling back to the legacy structure if needed."""
    manifests: list[Dict[str, Any]] = []
    runs_root = get_runs_root(cfg)
    if runs_root.exists():
        for manifest in runs_root.glob("*/manifests/run_manifest.json"):
            try:
                payload = json.loads(manifest.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            manifests.append(payload)

    legacy_context = get_legacy_run_context(cfg)
    if Path(legacy_context.metrics_path).exists() or Path(legacy_context.best_checkpoint_path).exists():
        manifests.append(
            {
                **legacy_context.to_dict(),
                "status": "legacy",
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
        )

    manifests.sort(key=lambda item: item.get("run_id", ""), reverse=True)
    return manifests


def ensure_parent(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
