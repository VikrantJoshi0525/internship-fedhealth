"""
FedHealth federated learning server.

This server is responsible for:
    - creating a session-scoped run directory
    - coordinating Flower/FedAvg training with security hardening
    - evaluating the global model on the held-out test set
    - checkpointing the latest and best model into the active run
    - malicious client detection, robust aggregation, auth, and logging
"""

from __future__ import annotations

import argparse
import os
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import flwr as fl
from flwr.common import (
    FitRes,
    NDArrays,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy
import numpy as np
import torch

from models.ecg_resnet import ECGResNet
from models.losses import FocalLoss
from utils.data_loader import load_test_data
from utils.metrics import evaluate_model, log_metrics_to_csv, print_confusion_matrix, print_metrics
from utils.runtime import create_run_context, load_config, update_run_manifest
from utils.security import (
    ClientAuthenticator,
    MaliciousClientDetector,
    RobustAggregation,
    SecurityLogger,
)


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


class SecureFedAvgStrategy(fl.server.strategy.FedAvg):
    """
    Security-hardened FedAvg strategy.

    Wraps the standard FedAvg with:
      1. Client authentication (HMAC token validation)
      2. Malicious client detection (L2-norm + Multi-Krum)
      3. Robust aggregation (Trimmed Mean / Krum-weighted / plain mean)
      4. Security event logging
    """

    def __init__(
        self,
        *args,
        authenticator: Optional[ClientAuthenticator] = None,
        detector: Optional[MaliciousClientDetector] = None,
        security_logger: Optional[SecurityLogger] = None,
        agg_method: str = "fedavg",
        trim_ratio: float = 0.2,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.authenticator = authenticator
        self.detector = detector
        self.security_logger = security_logger
        self.agg_method = agg_method
        self.trim_ratio = trim_ratio

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Override aggregate_fit to inject security checks before aggregation."""
        if not results:
            return None, {}

        # ── Step 1: Authentication ──
        authenticated_results = []
        for client_proxy, fit_res in results:
            client_id = int(fit_res.metrics.get("client_id", -1))
            if self.authenticator is not None:
                token = str(fit_res.metrics.get("auth_token", ""))
                if not self.authenticator.validate_token(client_id, token):
                    print(f"  [Security] REJECTED client {client_id}: invalid auth token")
                    if self.security_logger:
                        self.security_logger.log("auth_failure", server_round, {
                            "client_id": client_id,
                            "reason": "Invalid HMAC token",
                        })
                    continue
            authenticated_results.append((client_proxy, fit_res))

        if not authenticated_results:
            print("  [Security] WARNING: No clients passed authentication!")
            return None, {}

        # ── Step 2: Malicious client detection ──
        if self.detector is not None:
            client_updates: Dict[int, List[np.ndarray]] = {}
            result_map: Dict[int, Tuple[ClientProxy, FitRes]] = {}
            for client_proxy, fit_res in authenticated_results:
                client_id = int(fit_res.metrics.get("client_id", -1))
                weights = parameters_to_ndarrays(fit_res.parameters)
                client_updates[client_id] = weights
                result_map[client_id] = (client_proxy, fit_res)

            filter_result = self.detector.filter(client_updates)

            for cid, reason in filter_result.rejection_reasons.items():
                print(f"  [Security] FILTERED client {cid}: {reason}")
                if self.security_logger:
                    self.security_logger.log("client_rejected", server_round, {
                        "client_id": cid,
                        "reason": reason,
                    })

            # Keep only accepted clients
            accepted_results = [result_map[cid] for cid in filter_result.accepted_ids if cid in result_map]

            if self.security_logger:
                self.security_logger.log_round_summary(
                    server_round=server_round,
                    total_clients=len(results),
                    accepted=len(filter_result.accepted_ids),
                    rejected=len(filter_result.rejected_ids),
                    rejection_details=filter_result.rejection_reasons,
                )
        else:
            accepted_results = authenticated_results
            if self.security_logger:
                self.security_logger.log_round_summary(
                    server_round=server_round,
                    total_clients=len(results),
                    accepted=len(authenticated_results),
                    rejected=0,
                )

        if not accepted_results:
            print("  [Security] WARNING: All clients were filtered out!")
            return None, {}

        # ── Step 3: Robust aggregation ──
        if self.agg_method in ("trimmed_mean", "krum") and len(accepted_results) > 1:
            accepted_weights = []
            accepted_ids = []
            total_samples = 0
            for client_proxy, fit_res in accepted_results:
                weights = parameters_to_ndarrays(fit_res.parameters)
                accepted_weights.append(weights)
                accepted_ids.append(int(fit_res.metrics.get("client_id", -1)))
                total_samples += fit_res.num_examples

            if self.agg_method == "trimmed_mean":
                aggregated = RobustAggregation.trimmed_mean(
                    accepted_weights, trim_ratio=self.trim_ratio
                )
            elif self.agg_method == "krum" and hasattr(self.detector, 'filter'):
                # Use Krum scores from the detector for weighted aggregation
                krum_scores = getattr(
                    filter_result, 'krum_scores', {}
                ) if self.detector else {}
                if krum_scores:
                    aggregated = RobustAggregation.weighted_krum(
                        accepted_weights, krum_scores, accepted_ids
                    )
                else:
                    aggregated = RobustAggregation.simple_mean(accepted_weights)
            else:
                aggregated = RobustAggregation.simple_mean(accepted_weights)

            parameters = ndarrays_to_parameters(aggregated)

            # Aggregate fit metrics from accepted clients
            fit_metrics = {}
            if self.fit_metrics_aggregation_fn:
                fit_metrics_list = [
                    (fit_res.num_examples, fit_res.metrics)
                    for _, fit_res in accepted_results
                ]
                fit_metrics = self.fit_metrics_aggregation_fn(fit_metrics_list)

            return parameters, fit_metrics

        # Fallback to standard FedAvg for the accepted subset
        return super().aggregate_fit(server_round, accepted_results, failures)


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

    # ── Security layer setup ──
    sec_cfg = cfg.get("security", {})
    security_enabled = sec_cfg.get("enabled", False)

    security_logger = None
    authenticator = None
    detector = None
    agg_method = "fedavg"
    trim_ratio = 0.2

    if security_enabled:
        # Logger
        security_log_path = os.path.join(run_context.logs_dir, "security_events.jsonl")
        security_logger = SecurityLogger(security_log_path)

        # Authentication
        auth_cfg = sec_cfg.get("authentication", {})
        if auth_cfg.get("enabled", False):
            authenticator = ClientAuthenticator(
                master_secret=auth_cfg.get("master_secret", "fedhealth-secret-change-me")
            )
            print("[Server] Security: HMAC authentication enabled")

        # Malicious client detection
        detect_cfg = sec_cfg.get("malicious_client_detection", {})
        if detect_cfg.get("enabled", False):
            detector = MaliciousClientDetector(
                l2_norm_zscore=float(detect_cfg.get("l2_norm_zscore", 3.0)),
                num_byzantine=int(detect_cfg.get("krum_num_byzantine", 1)),
            )
            print("[Server] Security: Malicious client detection enabled (Krum + L2-norm)")

        # Robust aggregation
        robust_cfg = sec_cfg.get("robust_aggregation", {})
        agg_method = robust_cfg.get("method", "trimmed_mean")
        trim_ratio = float(robust_cfg.get("trim_ratio", 0.2))
        print(f"[Server] Security: Robust aggregation = {agg_method}")

        security_logger.log("server_startup", 0, {
            "authentication": auth_cfg.get("enabled", False),
            "malicious_detection": detect_cfg.get("enabled", False),
            "robust_aggregation": agg_method,
            "differential_privacy": sec_cfg.get("differential_privacy", {}).get("enabled", False),
            "secure_aggregation": sec_cfg.get("secure_aggregation", {}).get("enabled", False),
        })
    else:
        print("[Server] Security layer: DISABLED (using standard FedAvg)")

    strategy = SecureFedAvgStrategy(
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
        # Security components
        authenticator=authenticator,
        detector=detector,
        security_logger=security_logger,
        agg_method=agg_method,
        trim_ratio=trim_ratio,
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
