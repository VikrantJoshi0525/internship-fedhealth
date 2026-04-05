"""
FedHealth federated learning client.

Each client represents a hospital/clinic node that trains on local ECG data
and shares model weights with the central server.

Security features:
    - Differential privacy (L2-norm clipping + Gaussian noise)
    - Secure aggregation (additive masking)
    - HMAC-SHA256 authentication token
"""

from __future__ import annotations

import argparse
import os
from typing import List

import flwr as fl
import numpy as np
import torch
import torch.optim as optim

from models.ecg_resnet import ECGResNet
from models.losses import FocalLoss
from utils.data_loader import load_client_data
from utils.metrics import evaluate_model
from utils.runtime import load_config
from utils.security import ClientAuthenticator, DifferentialPrivacy, SecureAggregator


class ECGFlowerClient(fl.client.NumPyClient):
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
        # Security parameters
        auth_token: str = "",
        dp_enabled: bool = False,
        dp_clip_norm: float = 1.0,
        dp_noise_multiplier: float = 0.1,
        secure_agg_enabled: bool = False,
        total_clients: int = 3,
    ):
        self.client_id = client_id
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.local_epochs = local_epochs
        self.criterion = FocalLoss(gamma=focal_gamma, alpha=class_weights.to(device))
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        # Security state
        self.auth_token = auth_token
        self.dp_enabled = dp_enabled
        self.dp = DifferentialPrivacy(clip_norm=dp_clip_norm, noise_multiplier=dp_noise_multiplier) if dp_enabled else None
        self.secure_agg_enabled = secure_agg_enabled
        self.total_clients = total_clients

    def get_parameters(self, config):
        return [value.cpu().numpy() for _, value in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {key: torch.tensor(value, dtype=torch.float32) for key, value in params_dict}
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)

        epochs = int(config.get("local_epochs", self.local_epochs))
        lr = float(config.get("learning_rate", self.optimizer.param_groups[0]["lr"]))
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for _ in range(epochs):
            epoch_loss = 0.0
            for signals, labels in self.train_loader:
                signals = signals.to(self.device)
                labels = labels.to(self.device)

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

        avg_loss = total_loss / total if total else 0.0
        accuracy = correct / total if total else 0.0
        print(f"[Client {self.client_id}] Training - Loss: {avg_loss:.4f}, Acc: {accuracy:.4f}")

        # Get raw weight updates
        weights = self.get_parameters(config={})

        # ── Security: Differential Privacy ──
        if self.dp is not None:
            weights = self.dp.clip_and_noise(weights)
            print(f"[Client {self.client_id}] Applied differential privacy (clip={self.dp.clip_norm}, noise={self.dp.noise_multiplier})")

        # ── Security: Secure Aggregation (additive masking) ──
        if self.secure_agg_enabled:
            server_round = int(config.get("server_round", 0))
            all_client_ids = list(range(1, self.total_clients + 1))
            weights = SecureAggregator.apply_mask(
                weights, self.client_id, all_client_ids, server_round
            )
            print(f"[Client {self.client_id}] Applied secure aggregation masking")

        metrics = {
            "train_loss": float(avg_loss),
            "train_accuracy": float(accuracy),
            "client_id": float(self.client_id),
        }
        # ── Security: Authentication token ──
        if self.auth_token:
            metrics["auth_token"] = self.auth_token

        return weights, len(self.train_loader.dataset), metrics

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        loss, metrics = evaluate_model(self.model, self.val_loader, self.criterion, self.device)
        print(
            f"[Client {self.client_id}] Evaluation - Loss: {loss:.4f}, "
            f"Acc: {metrics['accuracy']:.4f}, Macro-F1: {metrics['macro_f1']:.4f}"
        )
        eval_metrics = {
            "accuracy": float(metrics["accuracy"]),
            "macro_f1": float(metrics["macro_f1"]),
            "weighted_f1": float(metrics["weighted_f1"]),
            "client_id": float(self.client_id),
        }
        # ── Security: Authentication token ──
        if self.auth_token:
            eval_metrics["auth_token"] = self.auth_token

        return float(loss), len(self.val_loader.dataset), eval_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="FedHealth ECG client")
    parser.add_argument("--client-id", type=int, default=int(os.environ.get("CLIENT_ID", 1)))
    parser.add_argument("--server", type=str, default=os.environ.get("SERVER_ADDRESS"))
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--preset", type=str, default=None)
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config, profile=args.profile, preset=args.preset)
    train_cfg = cfg.get("training", {})
    model_cfg = cfg.get("model", {})
    fed_cfg = cfg.get("federated", {})
    data_cfg = cfg.get("data", {})
    tls_cfg = cfg.get("tls", {})

    local_epochs = args.epochs or train_cfg.get("local_epochs", 3)
    batch_size = train_cfg.get("batch_size", 64)
    learning_rate = train_cfg.get("learning_rate", 0.001)
    weight_decay = train_cfg.get("weight_decay", 0.0001)
    focal_gamma = train_cfg.get("focal_loss_gamma", 2.0)
    data_dir = args.data_dir or cfg.get("paths", {}).get("data_dir", "./data")
    val_split = data_cfg.get("val_split", 0.2)
    server_address = args.server or fed_cfg.get("server_address", "127.0.0.1:8080")

    # ── Security config ──
    sec_cfg = cfg.get("security", {})
    security_enabled = sec_cfg.get("enabled", False)

    auth_token = ""
    dp_enabled = False
    dp_clip_norm = 1.0
    dp_noise_multiplier = 0.1
    secure_agg_enabled = False
    total_clients = fed_cfg.get("min_clients", 3)

    if security_enabled:
        # Authentication
        auth_cfg = sec_cfg.get("authentication", {})
        if auth_cfg.get("enabled", False):
            authenticator = ClientAuthenticator(
                master_secret=auth_cfg.get("master_secret", "fedhealth-secret-change-me")
            )
            auth_token = authenticator.generate_token(args.client_id)
            print(f"[Client {args.client_id}] Security: Authentication token generated")

        # Differential privacy
        dp_cfg = sec_cfg.get("differential_privacy", {})
        dp_enabled = dp_cfg.get("enabled", False)
        dp_clip_norm = float(dp_cfg.get("clip_norm", 1.0))
        dp_noise_multiplier = float(dp_cfg.get("noise_multiplier", 0.1))
        if dp_enabled:
            print(f"[Client {args.client_id}] Security: Differential privacy enabled (clip={dp_clip_norm}, noise={dp_noise_multiplier})")

        # Secure aggregation
        sa_cfg = sec_cfg.get("secure_aggregation", {})
        secure_agg_enabled = sa_cfg.get("enabled", False)
        if secure_agg_enabled:
            print(f"[Client {args.client_id}] Security: Secure aggregation enabled")

    print("=" * 60)
    print(f" FedHealth ECG Client - ID: {args.client_id}")
    print(f" Profile: {cfg.get('deployment', {}).get('active_profile')}")
    print(f" Server: {server_address}")
    print(f" Local epochs: {local_epochs} | Batch size: {batch_size}")
    print(f" Security: {'ENABLED' if security_enabled else 'DISABLED'}")
    print("=" * 60)

    train_loader, val_loader, class_weights = load_client_data(
        client_id=args.client_id,
        data_dir=data_dir,
        batch_size=batch_size,
        val_split=val_split,
    )

    model = ECGResNet(
        num_classes=model_cfg.get("num_classes", 5),
        dropout_1=model_cfg.get("dropout_1", 0.3),
        dropout_2=model_cfg.get("dropout_2", 0.2),
    )
    print(f"[Client {args.client_id}] Model parameters: {model.count_parameters():,}")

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
        auth_token=auth_token,
        dp_enabled=dp_enabled,
        dp_clip_norm=dp_clip_norm,
        dp_noise_multiplier=dp_noise_multiplier,
        secure_agg_enabled=secure_agg_enabled,
        total_clients=total_clients,
    )

    root_certificates = None
    if tls_cfg.get("enabled", False):
        ca_path = tls_cfg.get("ca_cert")
        if ca_path and os.path.exists(ca_path):
            with open(ca_path, "rb") as handle:
                root_certificates = handle.read()
            print(f"[Client {args.client_id}] TLS enabled with CA: {ca_path}")

    fl.client.start_numpy_client(
        server_address=server_address,
        client=client,
        root_certificates=root_certificates,
    )
    print(f"[Client {args.client_id}] Federated learning completed.")


if __name__ == "__main__":
    main()
