"""
FedHealth — Federated Learning Client for ECG Arrhythmia Detection

Each client represents an ECG machine at a hospital/clinic. It:
    1. Loads its local patient ECG data partition (MIT-BIH, 5 AAMI classes)
    2. Trains a compact 1D ResNet locally using Focal Loss
    3. Sends only model weights (NOT data) to the central FL server
    4. Receives aggregated global weights back from the server
    5. Repeats for each federated round

Usage:
    python client.py --client-id 1 --server 127.0.0.1:8080
    python client.py --client-id 2 --data-dir ./data --epochs 3
"""

import argparse
import os

import flwr as fl
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml

from models.ecg_resnet import ECGResNet
from models.losses import FocalLoss
from utils.data_loader import load_client_data
from utils.metrics import evaluate_model, print_metrics


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    return {}


class ECGFlowerClient(fl.client.NumPyClient):
    """
    Flower client for federated ECG arrhythmia detection.

    Each instance represents one ECG machine / hospital node.
    Local training uses Focal Loss to handle class imbalance.
    Only model weights are communicated — patient data never leaves the device.
    """

    def __init__(
        self,
        client_id: int,
        model: ECGResNet,
        train_loader,
        val_loader,
        class_weights: torch.Tensor,
        local_epochs: int = 3,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0001,
        focal_gamma: float = 2.0,
        device: torch.device = torch.device("cpu"),
    ):
        self.client_id = client_id
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.local_epochs = local_epochs

        # Focal loss with per-class weights to handle MIT-BIH imbalance
        self.criterion = FocalLoss(gamma=focal_gamma, alpha=class_weights.to(device))

        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

    def get_parameters(self, config):
        """Extract model weights as numpy arrays to send to the FL server."""
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        """Load aggregated global weights from the FL server into the local model."""
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v, dtype=torch.float32) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        """
        Local training round:
            1. Load global weights from server
            2. Train on local ECG data for `local_epochs` epochs
            3. Return updated weights + training metrics
        """
        self.set_parameters(parameters)

        # Override local_epochs if server sends a config
        epochs = int(config.get("local_epochs", self.local_epochs))
        lr = float(config.get("learning_rate", self.optimizer.param_groups[0]["lr"]))

        # Update learning rate if server changed it
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

        # --- Local Training ---
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for epoch in range(epochs):
            epoch_loss = 0.0
            for signals, labels in self.train_loader:
                signals, labels = signals.to(self.device), labels.to(self.device)

                self.optimizer.zero_grad()
                outputs = self.model(signals)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item() * len(labels)
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += len(labels)

            total_loss += epoch_loss

        avg_loss = total_loss / total if total > 0 else 0.0
        accuracy = correct / total if total > 0 else 0.0

        print(f"[Client {self.client_id}] Training — Loss: {avg_loss:.4f}, Acc: {accuracy:.4f}")

        # Return updated weights and metrics
        return self.get_parameters(config={}), len(self.train_loader.dataset), {
            "train_loss": float(avg_loss),
            "train_accuracy": float(accuracy),
            "client_id": float(self.client_id),
        }

    def evaluate(self, parameters, config):
        """
        Evaluate the global model on the local validation set.
        Returns loss, dataset size, and detailed metrics.
        """
        self.set_parameters(parameters)
        loss, metrics = evaluate_model(
            self.model, self.val_loader, self.criterion, self.device
        )

        print(f"[Client {self.client_id}] Evaluation — Loss: {loss:.4f}, "
              f"Acc: {metrics['accuracy']:.4f}, Macro-F1: {metrics['macro_f1']:.4f}")

        return float(loss), len(self.val_loader.dataset), {
            "accuracy": float(metrics["accuracy"]),
            "macro_f1": float(metrics["macro_f1"]),
            "weighted_f1": float(metrics["weighted_f1"]),
            "client_id": float(self.client_id),
        }


def main():
    parser = argparse.ArgumentParser(description="FedHealth ECG Client")
    parser.add_argument("--client-id", type=int, default=int(os.environ.get("CLIENT_ID", 1)),
                        help="Client identifier (1-indexed)")
    parser.add_argument("--server", type=str,
                        default=os.environ.get("SERVER_ADDRESS", "127.0.0.1:8080"),
                        help="FL server address (host:port)")
    parser.add_argument("--data-dir", type=str, default="./data",
                        help="Base data directory")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Local training epochs per FL round (overrides config)")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="Path to config file")
    args = parser.parse_args()

    # Load configuration
    cfg = load_config(args.config)
    train_cfg = cfg.get("training", {})
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})
    tls_cfg = cfg.get("tls", {})

    local_epochs = args.epochs or train_cfg.get("local_epochs", 3)
    batch_size = train_cfg.get("batch_size", 64)
    learning_rate = train_cfg.get("learning_rate", 0.001)
    weight_decay = train_cfg.get("weight_decay", 0.0001)
    focal_gamma = train_cfg.get("focal_loss_gamma", 2.0)
    num_classes = model_cfg.get("num_classes", 5)
    data_dir = args.data_dir or data_cfg.get("data_dir", "./data")
    val_split = data_cfg.get("val_split", 0.2)

    print(f"=" * 60)
    print(f" FedHealth ECG Client — ID: {args.client_id}")
    print(f" Server: {args.server}")
    print(f" Local epochs: {local_epochs} | Batch size: {batch_size}")
    print(f" Learning rate: {learning_rate} | Focal gamma: {focal_gamma}")
    print(f"=" * 60)

    # Load client-specific data partition
    train_loader, val_loader, class_weights = load_client_data(
        client_id=args.client_id,
        data_dir=data_dir,
        batch_size=batch_size,
        val_split=val_split,
    )

    # Initialize model
    model = ECGResNet(
        num_classes=num_classes,
        dropout_1=model_cfg.get("dropout_1", 0.3),
        dropout_2=model_cfg.get("dropout_2", 0.2),
    )
    print(f"[Client {args.client_id}] Model parameters: {model.count_parameters():,}")

    # Create Flower client
    client = ECGFlowerClient(
        client_id=args.client_id,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        class_weights=class_weights,
        local_epochs=local_epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        focal_gamma=focal_gamma,
    )

    # TLS configuration (optional)
    root_certificates = None
    if tls_cfg.get("enabled", False):
        ca_path = tls_cfg.get("ca_cert", "./certificates/ca.pem")
        if os.path.exists(ca_path):
            with open(ca_path, "rb") as f:
                root_certificates = f.read()
            print(f"[Client {args.client_id}] TLS enabled with CA: {ca_path}")

    # Connect to FL server and start training
    fl.client.start_numpy_client(
        server_address=args.server,
        client=client,
        root_certificates=root_certificates,
    )

    print(f"[Client {args.client_id}] Federated learning completed.")


if __name__ == "__main__":
    main()