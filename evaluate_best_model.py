"""
Evaluate the active FedHealth model on the held-out test set.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from models.ecg_resnet import ECGResNet
from utils.data_loader import ECGDataset
from utils.metrics import evaluate_model, print_confusion_matrix, print_metrics
from utils.runtime import get_legacy_run_context, load_config, resolve_run_context


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the latest/best FedHealth model")
    parser.add_argument("--run-dir", type=str, default=None, help="Optional run directory to evaluate")
    parser.add_argument("--model-path", type=str, default=None, help="Optional explicit model path")
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--preset", type=str, default=None)
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config, profile=args.profile, preset=args.preset)
    context = resolve_run_context(cfg, run_dir=args.run_dir, allow_legacy=True)
    model_path = Path(args.model_path or context.best_checkpoint_path)
    if not model_path.exists() and args.model_path is None:
        legacy_context = get_legacy_run_context(cfg)
        fallback_path = Path(legacy_context.best_checkpoint_path)
        if fallback_path.exists():
            context = legacy_context
            model_path = fallback_path
    test_dir = Path(cfg.get("paths", {}).get("test_data_dir", "./data/test"))

    if not model_path.exists():
        print(f"[ERROR] Best model checkpoint not found at: {model_path}")
        return

    x_path = test_dir / "X_test.npy"
    y_path = test_dir / "y_test.npy"
    if not x_path.exists() or not y_path.exists():
        print(f"[ERROR] Test data not found in: {test_dir}")
        return

    print("=" * 60)
    print(" FedHealth - Final Evaluation on Test Set")
    print("=" * 60)
    print(f"[Info] Run dir: {context.run_dir}")
    print(f"[Info] Model: {model_path}")

    x_test = np.load(x_path)
    y_test = np.load(y_path)
    print(f"[Info] Test samples: {len(y_test)}")

    dataset = ECGDataset(x_test, y_test)
    loader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=False)

    model = ECGResNet(num_classes=5)
    state_dict = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state_dict)

    criterion = torch.nn.CrossEntropyLoss()
    loss, metrics = evaluate_model(model, loader, criterion)

    print("\n[Final Metrics]")
    print_metrics(metrics, prefix="  ")

    print("\n[Confusion Matrix]")
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for signals, labels in loader:
            outputs = model(signals)
            preds = outputs.argmax(dim=1).numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    print_confusion_matrix(np.array(all_labels), np.array(all_preds))

    print("=" * 60)
    print(f" Loss: {loss:.4f}")
    print(" Evaluation complete")
    print("=" * 60)


if __name__ == "__main__":
    main()
