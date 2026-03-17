"""
FedHealth — Federated Learning Server for ECG Arrhythmia Detection

Central aggregation server that:
    1. Initializes the global ECGResNet model
    2. Distributes model weights to all connected ECG machine clients
    3. Collects trained weights from clients after local training
    4. Aggregates weights using Federated Averaging (FedAvg)
    5. Evaluates the global model on a centralized test set (DS2)
    6. Saves model checkpoints (per-round + best by macro-F1)
    7. Logs all metrics to CSV for analysis

Usage:
    python server.py
    python server.py --rounds 100 --min-clients 5
"""

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import flwr as fl
from flwr.common import NDArrays, Scalar
import numpy as np
import torch
import yaml

from models.ecg_resnet import ECGResNet
from models.losses import FocalLoss
from utils.data_loader import load_test_data
from utils.metrics import (
    compute_metrics,
    evaluate_model,
    log_metrics_to_csv,
    print_confusion_matrix,
    print_metrics,
)


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    return {}


def get_model(cfg: dict) -> ECGResNet:
    """Initialize the global ECGResNet model."""
    model_cfg = cfg.get("model", {})
    model = ECGResNet(
        num_classes=model_cfg.get("num_classes", 5),
        dropout_1=model_cfg.get("dropout_1", 0.3),
        dropout_2=model_cfg.get("dropout_2", 0.2),
    )
    return model


def get_initial_parameters(model: ECGResNet) -> fl.common.Parameters:
    """Get initial model parameters as Flower Parameters object."""
    weights = [val.cpu().numpy() for _, val in model.state_dict().items()]
    return fl.common.ndarrays_to_parameters(weights)


def create_evaluate_fn(
    model: ECGResNet,
    test_loader,
    checkpoints_dir: str,
    logs_dir: str,
    class_weights: Optional[torch.Tensor] = None,
    focal_gamma: float = 2.0,
):
    """
    Create the server-side evaluation function.

    This evaluates the aggregated global model on DS2 (centralized test set)
    after each federated round. Also handles model checkpointing.
    """
    best_macro_f1 = 0.0
    criterion = FocalLoss(gamma=focal_gamma, alpha=class_weights)

    os.makedirs(checkpoints_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    def evaluate_fn(
        server_round: int,
        parameters: NDArrays,
        config: Dict[str, Scalar],
    ) -> Optional[Tuple[float, Dict[str, Scalar]]]:
        nonlocal best_macro_f1

        # Load parameters into model
        params_dict = zip(model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v, dtype=torch.float32) for k, v in params_dict}
        model.load_state_dict(state_dict, strict=True)

        # Evaluate on centralized test set
        loss, metrics = evaluate_model(model, test_loader, criterion)

        print(f"\n{'='*60}")
        print(f" [Server] Round {server_round} — Global Model Evaluation")
        print(f"{'='*60}")
        print_metrics(metrics, prefix="  ")

        # Print confusion matrix every 10 rounds
        if server_round % 10 == 0 or server_round == 1:
            # Re-run to get predictions for confusion matrix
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

        # Log metrics to CSV
        log_metrics_to_csv(
            metrics, server_round,
            log_path=os.path.join(logs_dir, "server_metrics.csv")
        )

        # Save checkpoint for this round
        checkpoint_path = os.path.join(checkpoints_dir, f"global_model_round_{server_round:03d}.pt")
        torch.save(model.state_dict(), checkpoint_path)

        # Save best model
        if metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = metrics["macro_f1"]
            best_path = os.path.join(checkpoints_dir, "global_model_best.pt")
            torch.save(model.state_dict(), best_path)
            print(f"  >> New best model! Macro-F1: {best_macro_f1:.4f}")

        # Clean up old checkpoints (keep last 5)
        _cleanup_checkpoints(checkpoints_dir, keep_last=5)

        return float(loss), {k: float(v) for k, v in metrics.items()}

    return evaluate_fn


def _cleanup_checkpoints(checkpoints_dir: str, keep_last: int = 5):
    """Remove old round checkpoints, keeping only the last N plus the best model."""
    checkpoint_files = sorted(
        [f for f in os.listdir(checkpoints_dir) if f.startswith("global_model_round_")],
    )
    # Keep the last `keep_last` round checkpoints
    for old_file in checkpoint_files[:-keep_last]:
        os.remove(os.path.join(checkpoints_dir, old_file))


def fit_config_fn(server_round: int) -> Dict[str, Scalar]:
    """
    Send per-round configuration to clients.
    Can be used for learning rate schedules, etc.
    """
    config = {
        "local_epochs": 3,
        "server_round": server_round,
    }
    # Learning rate warmup for first 5 rounds, then decay
    if server_round <= 5:
        config["learning_rate"] = 0.0005 + (0.0005 * server_round / 5)
    elif server_round > 30:
        config["learning_rate"] = 0.0005
    else:
        config["learning_rate"] = 0.001

    return config


def fit_metrics_aggregation_fn(metrics: List[Tuple[int, Dict[str, Scalar]]]) -> Dict[str, Scalar]:
    """Aggregate training metrics from all clients (weighted average)."""
    total_samples = sum(num_samples for num_samples, _ in metrics)
    if total_samples == 0:
        return {}

    aggregated = {}
    metric_keys = ["train_loss", "train_accuracy"]

    for key in metric_keys:
        weighted_sum = sum(
            num_samples * m.get(key, 0.0) for num_samples, m in metrics
        )
        aggregated[key] = weighted_sum / total_samples

    print(f"  [Aggregated] Train Loss: {aggregated.get('train_loss', 0):.4f}, "
          f"Train Acc: {aggregated.get('train_accuracy', 0):.4f}")

    return aggregated


def evaluate_metrics_aggregation_fn(metrics: List[Tuple[int, Dict[str, Scalar]]]) -> Dict[str, Scalar]:
    """Aggregate evaluation metrics from all clients (weighted average)."""
    total_samples = sum(num_samples for num_samples, _ in metrics)
    if total_samples == 0:
        return {}

    aggregated = {}
    for key in ["accuracy", "macro_f1", "weighted_f1"]:
        weighted_sum = sum(
            num_samples * m.get(key, 0.0) for num_samples, m in metrics
        )
        aggregated[f"client_avg_{key}"] = weighted_sum / total_samples

    return aggregated


def main():
    parser = argparse.ArgumentParser(description="FedHealth FL Server")
    parser.add_argument("--rounds", type=int, default=None,
                        help="Number of FL rounds (overrides config)")
    parser.add_argument("--min-clients", type=int, default=None,
                        help="Minimum number of clients to start training")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="Path to config file")
    args = parser.parse_args()

    # Load configuration
    cfg = load_config(args.config)
    fed_cfg = cfg.get("federated", {})
    train_cfg = cfg.get("training", {})
    data_cfg = cfg.get("data", {})
    paths_cfg = cfg.get("paths", {})
    tls_cfg = cfg.get("tls", {})

    num_rounds = args.rounds or fed_cfg.get("num_rounds", 50)
    min_clients = args.min_clients or fed_cfg.get("min_clients", 3)
    server_address = fed_cfg.get("server_address", "0.0.0.0:8080")
    fraction_fit = fed_cfg.get("fraction_fit", 1.0)
    fraction_evaluate = fed_cfg.get("fraction_evaluate", 1.0)
    checkpoints_dir = paths_cfg.get("checkpoints_dir", "./checkpoints")
    logs_dir = paths_cfg.get("logs_dir", "./logs")
    test_data_dir = data_cfg.get("test_data_dir", "./data/test")
    focal_gamma = train_cfg.get("focal_loss_gamma", 2.0)

    print(f"{'='*60}")
    print(f" FedHealth — Federated Learning Server")
    print(f" Address: {server_address}")
    print(f" Rounds: {num_rounds} | Min clients: {min_clients}")
    print(f"{'='*60}")

    # Initialize global model
    model = get_model(cfg)
    print(f"[Server] Global model parameters: {model.count_parameters():,}")

    # Load centralized test set for server-side evaluation
    test_loader = load_test_data(data_dir=test_data_dir)

    # Compute class weights for focal loss
    class_weights_list = train_cfg.get("class_weights", [1.0, 33.0, 12.5, 118.0, 11.0])
    class_weights = torch.FloatTensor(class_weights_list)

    # Create server-side evaluation function
    evaluate_fn = create_evaluate_fn(
        model=model,
        test_loader=test_loader,
        checkpoints_dir=checkpoints_dir,
        logs_dir=logs_dir,
        class_weights=class_weights,
        focal_gamma=focal_gamma,
    )

    # Define the Federated Averaging strategy
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=fraction_fit,
        fraction_evaluate=fraction_evaluate,
        min_fit_clients=min_clients,
        min_evaluate_clients=min_clients,
        min_available_clients=min_clients,
        evaluate_fn=evaluate_fn,
        on_fit_config_fn=fit_config_fn,
        fit_metrics_aggregation_fn=fit_metrics_aggregation_fn,
        evaluate_metrics_aggregation_fn=evaluate_metrics_aggregation_fn,
        initial_parameters=get_initial_parameters(model),
    )

    # TLS configuration (optional)
    certificates = None
    if tls_cfg.get("enabled", False):
        ca_path = tls_cfg.get("ca_cert", "./certificates/ca.pem")
        cert_path = tls_cfg.get("server_cert", "./certificates/server.pem")
        key_path = tls_cfg.get("server_key", "./certificates/server.key")

        if all(os.path.exists(p) for p in [ca_path, cert_path, key_path]):
            certificates = (
                Path(ca_path).read_bytes(),
                Path(cert_path).read_bytes(),
                Path(key_path).read_bytes(),
            )
            print("[Server] TLS enabled")
        else:
            print("[Server] WARNING: TLS enabled but certificate files not found. Running without TLS.")

    print(f"\n[Server] Starting Federated Learning Server...")
    print(f"[Server] Waiting for {min_clients} clients to connect...\n")

    # Start the FL server
    fl.server.start_server(
        server_address=server_address,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
        certificates=certificates,
    )

    print(f"\n{'='*60}")
    print(f" [Server] Federated Learning completed!")
    print(f" Best model saved to: {checkpoints_dir}/global_model_best.pt")
    print(f" Metrics log: {logs_dir}/server_metrics.csv")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()