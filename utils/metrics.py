"""
Evaluation metrics for ECG arrhythmia classification.

Computes accuracy, per-class precision/recall/F1, macro-F1,
weighted-F1, and confusion matrix.
"""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)
from typing import Dict, Tuple, Optional
import os
import csv
from datetime import datetime

CLASS_NAMES = ["N", "S", "V", "F", "Q"]


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 5
) -> Dict[str, float]:
    """
    Compute comprehensive classification metrics.

    Args:
        y_true: ground truth labels (N,)
        y_pred: predicted labels (N,)
        num_classes: number of classes

    Returns:
        Dictionary with:
            - accuracy, macro_f1, weighted_f1
            - per-class precision_X, recall_X, f1_X for X in {N,S,V,F,Q}
    """
    metrics = {}

    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    metrics["macro_f1"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    metrics["weighted_f1"] = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    # Per-class metrics
    precision = precision_score(y_true, y_pred, average=None, zero_division=0, labels=range(num_classes))
    recall = recall_score(y_true, y_pred, average=None, zero_division=0, labels=range(num_classes))
    f1 = f1_score(y_true, y_pred, average=None, zero_division=0, labels=range(num_classes))

    for i in range(num_classes):
        name = CLASS_NAMES[i] if i < len(CLASS_NAMES) else str(i)
        metrics[f"precision_{name}"] = float(precision[i])
        metrics[f"recall_{name}"] = float(recall[i])
        metrics[f"f1_{name}"] = float(f1[i])

    return metrics


def print_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 5):
    """Print a formatted confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))
    
    # Header
    header = "       " + "".join(f"{CLASS_NAMES[i]:>8}" for i in range(num_classes))
    print(header)
    print("     " + "-" * (8 * num_classes + 2))

    for i in range(num_classes):
        row = f"  {CLASS_NAMES[i]:>3} |" + "".join(f"{cm[i, j]:>8}" for j in range(num_classes))
        print(row)
    print()


def print_metrics(metrics: Dict[str, float], prefix: str = ""):
    """Print metrics in a readable format."""
    print(f"{prefix}Accuracy:    {metrics['accuracy']:.4f}")
    print(f"{prefix}Macro F1:    {metrics['macro_f1']:.4f}")
    print(f"{prefix}Weighted F1: {metrics['weighted_f1']:.4f}")
    print(f"{prefix}Per-class F1: ", end="")
    for name in CLASS_NAMES:
        print(f"{name}={metrics.get(f'f1_{name}', 0):.3f}  ", end="")
    print()


def log_metrics_to_csv(
    metrics: Dict[str, float],
    round_num: int,
    log_path: str = "./logs/server_metrics.csv"
):
    """
    Append metrics for a given FL round to a CSV file.

    Creates the file with headers if it doesn't exist.
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    file_exists = os.path.exists(log_path)

    fieldnames = ["timestamp", "round"] + sorted(metrics.keys())

    with open(log_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()

        row = {"timestamp": datetime.now().isoformat(), "round": round_num}
        row.update(metrics)
        writer.writerow(row)


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device = torch.device("cpu")
) -> Tuple[float, Dict[str, float]]:
    """
    Evaluate model on a DataLoader, returning loss and metrics.

    Args:
        model: the model to evaluate
        data_loader: DataLoader of (signals, labels)
        criterion: loss function
        device: compute device

    Returns:
        (average_loss, metrics_dict)
    """
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    for signals, labels in data_loader:
        signals, labels = signals.to(device), labels.to(device)
        outputs = model(signals)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * len(labels)

        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(all_labels) if all_labels else 0.0
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    metrics = compute_metrics(y_true, y_pred)
    metrics["loss"] = avg_loss

    return avg_loss, metrics
