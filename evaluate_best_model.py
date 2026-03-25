"""
Evaluate the best global FedHealth model on the held-out test set.

This gives a single, clear report (loss, accuracy, macro-F1, per-class F1)
using checkpoints/global_model_best.pt and data/test/X_test.npy.

Run from project root:
    python evaluate_best_model.py
"""

import os
from pathlib import Path

import numpy as np
import torch

from models.ecg_resnet import ECGResNet
from utils.data_loader import ECGDataset
from utils.metrics import evaluate_model, print_confusion_matrix, print_metrics


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "checkpoints" / "global_model_best.pt"
TEST_DIR = ROOT / "data" / "test"


def main() -> None:
    if not CHECKPOINT.exists():
        print(f"[ERROR] Best model checkpoint not found at: {CHECKPOINT}")
        print("Train the federated model first (server.py + clients).")
        return

    X_path = TEST_DIR / "X_test.npy"
    y_path = TEST_DIR / "y_test.npy"
    if not X_path.exists() or not y_path.exists():
        print(f"[ERROR] Test data not found in: {TEST_DIR}")
        print("Run utils/prepare_data.py to generate the test set.")
        return

    print("=" * 60)
    print(" FedHealth — Final Evaluation on Test Set")
    print("=" * 60)

    # Load test data
    X_test = np.load(X_path)
    y_test = np.load(y_path)
    print(f"[Info] Test samples: {len(y_test)}")

    dataset = ECGDataset(X_test, y_test)
    loader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=False)

    # Load model
    model = ECGResNet(num_classes=5)
    state_dict = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)

    # Use standard cross-entropy for reporting
    criterion = torch.nn.CrossEntropyLoss()

    loss, metrics = evaluate_model(model, loader, criterion)

    print("\n[Final Metrics]")
    print_metrics(metrics, prefix="  ")

    print("\n[Confusion Matrix]")
    # Re-run for confusion matrix values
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
    print(" Evaluation complete — you can show these numbers to your guide.")
    print("=" * 60)


if __name__ == "__main__":
    main()
