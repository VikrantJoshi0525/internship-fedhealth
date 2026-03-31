"""
FedHealth federated learning server.

This server is responsible for:
    - creating a session-scoped run directory
    - coordinating Flower/FedAvg training
    - evaluating the global model on the held-out test set
    - checkpointing the latest and best model into the active run
"""

from __future__ import annotations

import argparse
import os
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import flwr as fl
from flwr.common import NDArrays, Scalar
import numpy as np
import torch

from models.ecg_resnet import ECGResNet
from models.losses import FocalLoss
from utils.data_loader import load_test_data
from utils.metrics import evaluate_model, log_metrics_to_csv, print_confusion_matrix, print_metrics
from utils.runtime import create_run_context, load_config, update_run_manifest


def get_model(cfg: dict) -> ECGResNet:
    model_cfg = cfg.get("model", {})
    return ECGResNet(
        num_classes=model_cfg.get("num_classes", 5),
        dropout_1=model_cfg.get("dropout_1", 0.3),
        dropout_2=model_cfg.get("dropout_2", 0.2),
    )


def maybe_load_checkpoint(model: ECGResNet, checkpoint_path: Optional[str]) -> None:
    if not checkpoint_path:
        return
    checkpoint = Path(checkpoint_path)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint}")
    state_dict = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    print(f"[Server] Resumed model weights from {checkpoint}")


def get_initial_parameters(model: ECGResNet) -> fl.common.Parameters:
    weights = [val.cpu().numpy() for _, val in model.state_dict().items()]
    return fl.common.ndarrays_to_parameters(weights)


def create_fit_config_fn(cfg: dict):
    train_cfg = cfg.get("training", {})
    base_local_epochs = int(train_cfg.get("local_epochs", 3))
    base_lr = float(train_cfg.get("learning_rate", 0.001))

    def fit_config_fn(server_round: int) -> Dict[str, Scalar]:
        config: Dict[str, Scalar] = {
            "local_epochs": base_local_epochs,
            "server_round": server_round,
        }
        if server_round <= 5:
            config["learning_rate"] = base_lr * (0.5 + 0.5 * server_round / 5)
        elif server_round > 30:
            config["learning_rate"] = base_lr * 0.5
        else:
            config["learning_rate"] = base_lr
        return config

    return fit_config_fn


def fit_metrics_aggregation_fn(metrics: List[Tuple[int, Dict[str, Scalar]]]) -> Dict[str, Scalar]:
    total_samples = sum(num_samples for num_samples, _ in metrics)
    if total_samples == 0:
        return {}

    aggregated = {}
    for key in ("train_loss", "train_accuracy"):
        weighted_sum = sum(num_samples * record.get(key, 0.0) for num_samples, record in metrics)
        aggregated[key] = weighted_sum / total_samples

    print(
        f"  [Aggregated] Train Loss: {aggregated.get('train_loss', 0):.4f}, "
        f"Train Acc: {aggregated.get('train_accuracy', 0):.4f}"
    )
    return aggregated


def evaluate_metrics_aggregation_fn(metrics: List[Tuple[int, Dict[str, Scalar]]]) -> Dict[str, Scalar]:
    total_samples = sum(num_samples for num_samples, _ in metrics)
    if total_samples == 0:
        return {}

    aggregated = {}
    for key in ("accuracy", "macro_f1", "weighted_f1"):
        weighted_sum = sum(num_samples * record.get(key, 0.0) for num_samples, record in metrics)
        aggregated[f"client_avg_{key}"] = weighted_sum / total_samples
    return aggregated


def _cleanup_checkpoints(checkpoints_dir: str, keep_last: int) -> None:
    checkpoint_files = sorted(
        [file for file in os.listdir(checkpoints_dir) if file.startswith("global_model_round_")]
    )
    for old_file in checkpoint_files[:-keep_last]:
        os.remove(os.path.join(checkpoints_dir, old_file))


def create_evaluate_fn(
    model: ECGResNet,
    test_loader,
    run_context,
    keep_last: int,
    class_weights: Optional[torch.Tensor] = None,
    focal_gamma: float = 2.0,
):
    best_macro_f1 = 0.0
    criterion = FocalLoss(gamma=focal_gamma, alpha=class_weights)

    def evaluate_fn(
        server_round: int,
        parameters: NDArrays,
        config: Dict[str, Scalar],
    ) -> Optional[Tuple[float, Dict[str, Scalar]]]:
        nonlocal best_macro_f1

        params_dict = zip(model.state_dict().keys(), parameters)
        state_dict = {key: torch.tensor(value, dtype=torch.float32) for key, value in params_dict}
        model.load_state_dict(state_dict, strict=True)

        loss, metrics = evaluate_model(model, test_loader, criterion)

        print(f"\n{'=' * 60}")
        print(f" [Server] Round {server_round} - Global Model Evaluation")
        print(f"{'=' * 60}")
        print_metrics(metrics, prefix="  ")

        if server_round % 5 == 0 or server_round == 1:
            all_preds, all_labels = [], []
            model.eval()
            with torch.no_grad():
                for signals, labels in test_loader:
                    outputs = model(signals)
                    preds = outputs.argmax(dim=1).numpy()
                    all_preds.extend(preds)
                    all_labels.extend(labels.numpy())
            print("  Confusion Matrix:")
            print_confusion_matrix(np.array(all_labels), np.array(all_preds))

        log_metrics_to_csv(metrics, server_round, log_path=run_context.metrics_path)

        round_checkpoint_path = Path(run_context.checkpoints_dir) / f"global_model_round_{server_round:03d}.pt"
        torch.save(model.state_dict(), round_checkpoint_path)
        torch.save(model.state_dict(), run_context.final_model_path)

        is_best = metrics["macro_f1"] > best_macro_f1
        if is_best:
            best_macro_f1 = metrics["macro_f1"]
            torch.save(model.state_dict(), run_context.best_checkpoint_path)
            print(f"  >> New best model! Macro-F1: {best_macro_f1:.4f}")

        update_run_manifest(
            run_context,
            status="running",
            last_completed_round=server_round,
            latest_metrics=metrics,
            best_macro_f1=best_macro_f1,
            best_checkpoint_path=run_context.best_checkpoint_path,
            final_model_path=run_context.final_model_path,
        )

        _cleanup_checkpoints(run_context.checkpoints_dir, keep_last=keep_last)
        return float(loss), {key: float(value) for key, value in metrics.items()}

    return evaluate_fn


def main() -> None:
    parser = argparse.ArgumentParser(description="FedHealth FL Server")
    parser.add_argument("--rounds", type=int, default=None, help="Override configured FL rounds")
    parser.add_argument("--min-clients", type=int, default=None, help="Override configured client count")
    parser.add_argument("--server-address", type=str, default=None, help="Bind address (host:port)")
    parser.add_argument("--resume-from", type=str, default=None, help="Optional checkpoint to resume from")
    parser.add_argument("--run-dir", type=str, default=None, help="Write artifacts into this run directory")
    parser.add_argument("--profile", type=str, default=None, help="Deployment profile from config.yaml")
    parser.add_argument("--preset", type=str, default=None, help="Optional training preset from config.yaml")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    args = parser.parse_args()

    cfg = load_config(args.config, profile=args.profile, preset=args.preset)
    fed_cfg = cfg.get("federated", {})
    train_cfg = cfg.get("training", {})
    data_cfg = cfg.get("data", {})
    tls_cfg = cfg.get("tls", {})

    num_rounds = args.rounds or fed_cfg.get("num_rounds", 50)
    min_clients = args.min_clients or fed_cfg.get("min_clients", 3)
    server_address = (
        args.server_address
        or fed_cfg.get("server_bind_address")
        or fed_cfg.get("server_address", "0.0.0.0:8080")
    )
    keep_last = int(fed_cfg.get("save_last_round_checkpoints", 5))

    run_context = create_run_context(cfg, run_dir=args.run_dir)
    update_run_manifest(
        run_context,
        status="starting",
        deployment_profile=cfg.get("deployment", {}).get("active_profile"),
        training_preset=cfg.get("deployment", {}).get("active_preset"),
        num_rounds=num_rounds,
        min_clients=min_clients,
        server_address=server_address,
        data_dir=cfg.get("paths", {}).get("data_dir"),
        test_data_dir=cfg.get("paths", {}).get("test_data_dir"),
    )

    print(f"{'=' * 60}")
    print(" FedHealth - Federated Learning Server")
    print(f" Profile: {cfg.get('deployment', {}).get('active_profile')}")
    print(f" Address: {server_address}")
    print(f" Rounds: {num_rounds} | Min clients: {min_clients}")
    print(f" Run dir: {run_context.run_dir}")
    print(f"{'=' * 60}")

    model = get_model(cfg)
    maybe_load_checkpoint(model, args.resume_from)
    print(f"[Server] Global model parameters: {model.count_parameters():,}")

    test_loader = load_test_data(
        data_dir=cfg.get("paths", {}).get("test_data_dir", cfg.get("paths", {}).get("data_dir", "./data/test"))
    )

    class_weights = torch.FloatTensor(train_cfg.get("class_weights", [1.0, 33.0, 12.5, 118.0, 11.0]))
    evaluate_fn = create_evaluate_fn(
        model=model,
        test_loader=test_loader,
        run_context=run_context,
        keep_last=keep_last,
        class_weights=class_weights,
        focal_gamma=float(train_cfg.get("focal_loss_gamma", 2.0)),
    )

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=float(fed_cfg.get("fraction_fit", 1.0)),
        fraction_evaluate=float(fed_cfg.get("fraction_evaluate", 1.0)),
        min_fit_clients=min_clients,
        min_evaluate_clients=min_clients,
        min_available_clients=min_clients,
        evaluate_fn=evaluate_fn,
        on_fit_config_fn=create_fit_config_fn(cfg),
        fit_metrics_aggregation_fn=fit_metrics_aggregation_fn,
        evaluate_metrics_aggregation_fn=evaluate_metrics_aggregation_fn,
        initial_parameters=get_initial_parameters(model),
    )

    certificates = None
    if tls_cfg.get("enabled", False):
        ca_path = Path(tls_cfg.get("ca_cert"))
        cert_path = Path(tls_cfg.get("server_cert"))
        key_path = Path(tls_cfg.get("server_key"))
        if all(path.exists() for path in (ca_path, cert_path, key_path)):
            certificates = (ca_path.read_bytes(), cert_path.read_bytes(), key_path.read_bytes())
            print("[Server] TLS enabled")
        else:
            print("[Server] WARNING: TLS enabled in config but certificate files are missing. Continuing without TLS.")

    print("\n[Server] Starting federated learning server...")
    print(f"[Server] Waiting for {min_clients} clients to connect...\n")

    try:
        fl.server.start_server(
            server_address=server_address,
            config=fl.server.ServerConfig(num_rounds=num_rounds),
            strategy=strategy,
            certificates=certificates,
        )
        update_run_manifest(run_context, status="completed")
    except Exception as exc:
        update_run_manifest(run_context, status="failed", error=str(exc))
        raise

    print(f"\n{'=' * 60}")
    print(" [Server] Federated learning completed")
    print(f" Best model: {run_context.best_checkpoint_path}")
    print(f" Final model: {run_context.final_model_path}")
    print(f" Metrics log: {run_context.metrics_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
