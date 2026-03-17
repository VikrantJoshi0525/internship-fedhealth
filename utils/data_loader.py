"""
Data loading and partitioning utilities for MIT-BIH Arrhythmia Database.

Supports:
- Loading Kaggle preprocessed CSVs (187 features + 1 label)
- Dirichlet-based non-IID partitioning across FL clients
- PyTorch Dataset/DataLoader creation
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, List, Dict, Optional


# AAMI 5-class labels
CLASS_NAMES = ["N (Normal)", "S (Supraventricular)", "V (Ventricular)", "F (Fusion)", "Q (Unknown)"]
CLASS_SHORT = ["N", "S", "V", "F", "Q"]


class ECGDataset(Dataset):
    """PyTorch Dataset for ECG heartbeat data."""

    def __init__(self, signals: np.ndarray, labels: np.ndarray):
        """
        Args:
            signals: numpy array of shape (N, 187) — each row is a heartbeat
            labels: numpy array of shape (N,) — integer class labels 0-4
        """
        self.signals = torch.FloatTensor(signals).unsqueeze(1)  # (N, 1, 187)
        self.labels = torch.LongTensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.signals[idx], self.labels[idx]


def load_mitbih_csv(data_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load the Kaggle MIT-BIH preprocessed CSVs.

    Expects:
        data_dir/mitbih_train.csv  (87554 rows × 188 columns)
        data_dir/mitbih_test.csv   (21892 rows × 188 columns)

    Returns:
        X_train, y_train, X_test, y_test
    """
    train_path = os.path.join(data_dir, "mitbih_train.csv")
    test_path = os.path.join(data_dir, "mitbih_test.csv")

    if not os.path.exists(train_path):
        raise FileNotFoundError(
            f"Training data not found at {train_path}.\n"
            f"Download the 'ECG Heartbeat Categorization Dataset' from Kaggle:\n"
            f"  https://www.kaggle.com/datasets/shayanfazeli/heartbeat\n"
            f"Place mitbih_train.csv and mitbih_test.csv in {data_dir}/"
        )

    print(f"Loading training data from {train_path}...")
    train_df = pd.read_csv(train_path, header=None)
    X_train = train_df.iloc[:, :-1].values.astype(np.float32)  # (87554, 187)
    y_train = train_df.iloc[:, -1].values.astype(np.int64)     # (87554,)

    print(f"Loading test data from {test_path}...")
    test_df = pd.read_csv(test_path, header=None)
    X_test = test_df.iloc[:, :-1].values.astype(np.float32)    # (21892, 187)
    y_test = test_df.iloc[:, -1].values.astype(np.int64)       # (21892,)

    print(f"  Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")
    print_class_distribution("  Train distribution", y_train)
    print_class_distribution("  Test distribution", y_test)

    return X_train, y_train, X_test, y_test


def print_class_distribution(label: str, y: np.ndarray):
    """Print class distribution of labels."""
    unique, counts = np.unique(y, return_counts=True)
    total = len(y)
    dist = ", ".join(
        f"{CLASS_SHORT[int(c)]}: {n} ({100*n/total:.1f}%)"
        for c, n in zip(unique, counts)
    )
    print(f"{label}: {dist}")


def dirichlet_partition(
    X: np.ndarray,
    y: np.ndarray,
    num_clients: int,
    alpha: float = 0.5,
    seed: int = 42
) -> List[Dict[str, np.ndarray]]:
    """
    Partition data across clients using a Dirichlet distribution.

    For each class, draw a proportion vector p ~ Dir(alpha) across clients,
    then assign samples to clients according to those proportions.

    Args:
        X: features (N, 187)
        y: labels (N,)
        num_clients: number of FL clients
        alpha: Dirichlet concentration parameter.
               Lower = more non-IID. 0.5 is a good default.
        seed: random seed for reproducibility

    Returns:
        List of dicts, one per client: {"X": ..., "y": ...}
    """
    rng = np.random.default_rng(seed)
    num_classes = len(np.unique(y))

    # Initialize empty lists for each client
    client_indices = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        # Get indices for this class
        class_indices = np.where(y == c)[0]
        rng.shuffle(class_indices)

        # Draw Dirichlet proportions
        proportions = rng.dirichlet(np.repeat(alpha, num_clients))

        # Convert proportions to counts
        proportions = proportions / proportions.sum()
        splits = (proportions * len(class_indices)).astype(int)

        # Handle rounding: add remainder to largest partition
        remainder = len(class_indices) - splits.sum()
        splits[np.argmax(splits)] += remainder

        # Assign indices to clients
        start = 0
        for client_id in range(num_clients):
            end = start + splits[client_id]
            client_indices[client_id].extend(class_indices[start:end].tolist())
            start = end

    # Build per-client datasets
    client_data = []
    for client_id in range(num_clients):
        indices = np.array(client_indices[client_id])
        rng.shuffle(indices)
        client_data.append({
            "X": X[indices],
            "y": y[indices]
        })

    return client_data


def compute_class_weights(y: np.ndarray) -> torch.Tensor:
    """
    Compute inverse-frequency class weights for handling imbalance.

    Returns:
        Tensor of shape (num_classes,) with weights
    """
    unique, counts = np.unique(y, return_counts=True)
    num_classes = 5  # Fixed for AAMI
    weights = np.ones(num_classes, dtype=np.float32)

    for c, count in zip(unique, counts):
        weights[int(c)] = len(y) / (num_classes * count)

    # Normalize so min weight = 1.0
    weights = weights / weights.min()
    return torch.FloatTensor(weights)


def load_client_data(
    client_id: int,
    data_dir: str = "./data",
    batch_size: int = 64,
    val_split: float = 0.2
) -> Tuple[DataLoader, DataLoader, torch.Tensor]:
    """
    Load a specific client's data partition.

    Args:
        client_id: client identifier (1-indexed)
        data_dir: base data directory
        batch_size: training batch size
        val_split: fraction of client data for validation

    Returns:
        (train_loader, val_loader, class_weights)
    """
    client_dir = os.path.join(data_dir, f"client{client_id}")
    X_path = os.path.join(client_dir, "X.npy")
    y_path = os.path.join(client_dir, "y.npy")

    if not os.path.exists(X_path):
        raise FileNotFoundError(
            f"Client {client_id} data not found at {client_dir}/.\n"
            f"Run 'python utils/prepare_data.py' first to partition the dataset."
        )

    X = np.load(X_path)
    y = np.load(y_path)

    print(f"[Client {client_id}] Loaded {len(y)} samples")
    print_class_distribution(f"[Client {client_id}] Distribution", y)

    # Compute class weights before splitting
    class_weights = compute_class_weights(y)

    # Train/validation split
    n_val = int(len(y) * val_split)
    n_train = len(y) - n_val

    # Shuffle deterministically per client
    rng = np.random.default_rng(seed=client_id)
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]

    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:], y[n_train:]

    train_dataset = ECGDataset(X_train, y_train)
    val_dataset = ECGDataset(X_val, y_val)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, class_weights


def load_test_data(
    data_dir: str = "./data/test",
    batch_size: int = 128
) -> DataLoader:
    """
    Load the centralized test set (DS2) for server-side evaluation.

    Args:
        data_dir: directory containing X_test.npy and y_test.npy
        batch_size: evaluation batch size

    Returns:
        DataLoader for the test set
    """
    X_path = os.path.join(data_dir, "X_test.npy")
    y_path = os.path.join(data_dir, "y_test.npy")

    if not os.path.exists(X_path):
        raise FileNotFoundError(
            f"Test data not found at {data_dir}/.\n"
            f"Run 'python utils/prepare_data.py' first to prepare the dataset."
        )

    X_test = np.load(X_path)
    y_test = np.load(y_path)

    print(f"[Server] Loaded test set: {len(y_test)} samples")
    print_class_distribution("[Server] Test distribution", y_test)

    test_dataset = ECGDataset(X_test, y_test)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return test_loader
