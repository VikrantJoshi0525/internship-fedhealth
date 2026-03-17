"""
Data preparation script for FedHealth.

Downloads/loads the MIT-BIH Arrhythmia Database (Kaggle preprocessed),
partitions it across N federated clients using Dirichlet distribution,
and saves per-client data files + centralized test set.

Usage:
    python utils/prepare_data.py
    python utils/prepare_data.py --num-clients 5 --alpha 0.5
    python utils/prepare_data.py --data-source ./raw_data
"""

import argparse
import os
import sys

import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import (
    load_mitbih_csv,
    dirichlet_partition,
    print_class_distribution,
    CLASS_SHORT,
)


def prepare_data(
    data_source: str = "./data",
    output_dir: str = "./data",
    num_clients: int = 5,
    alpha: float = 0.5,
    seed: int = 42,
):
    """
    Full data preparation pipeline:
        1. Load MIT-BIH CSVs
        2. Partition training data across clients (Dirichlet)
        3. Save per-client data to data/clientN/
        4. Save centralized test set to data/test/
    """
    print("=" * 60)
    print(" FedHealth — Data Preparation")
    print(f" Source: {data_source}")
    print(f" Clients: {num_clients} | Dirichlet alpha: {alpha}")
    print("=" * 60)

    # --- Step 1: Load MIT-BIH data ---
    print("\n[Step 1] Loading MIT-BIH Arrhythmia Dataset...")

    try:
        X_train, y_train, X_test, y_test = load_mitbih_csv(data_source)
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        print("\n--- How to get the data ---")
        print("Option 1: Download from Kaggle")
        print("  1. Go to: https://www.kaggle.com/datasets/shayanfazeli/heartbeat")
        print("  2. Download 'mitbih_train.csv' and 'mitbih_test.csv'")
        print(f"  3. Place them in: {os.path.abspath(data_source)}/")
        print()
        print("Option 2: Use Kaggle CLI")
        print("  pip install kaggle")
        print("  kaggle datasets download -d shayanfazeli/heartbeat")
        print(f"  unzip heartbeat.zip -d {os.path.abspath(data_source)}/")
        print()
        print("Option 3: Generate synthetic data for testing")
        print("  python utils/prepare_data.py --synthetic")
        return False

    # --- Step 2: Partition training data ---
    print(f"\n[Step 2] Partitioning training data across {num_clients} clients (alpha={alpha})...")

    client_data = dirichlet_partition(X_train, y_train, num_clients, alpha, seed)

    print("\nPartition Summary:")
    print("-" * 50)
    for i, data in enumerate(client_data):
        client_id = i + 1
        print(f"  Client {client_id}: {len(data['y'])} samples")
        print_class_distribution(f"    ", data["y"])
    print("-" * 50)
    total_assigned = sum(len(d["y"]) for d in client_data)
    print(f"  Total: {total_assigned} / {len(y_train)} samples\n")

    # --- Step 3: Save per-client data ---
    print("[Step 3] Saving per-client data...")

    for i, data in enumerate(client_data):
        client_id = i + 1
        client_dir = os.path.join(output_dir, f"client{client_id}")
        os.makedirs(client_dir, exist_ok=True)

        np.save(os.path.join(client_dir, "X.npy"), data["X"])
        np.save(os.path.join(client_dir, "y.npy"), data["y"])
        print(f"  Saved client {client_id}: {client_dir}/ ({len(data['y'])} samples)")

    # --- Step 4: Save centralized test set ---
    print("\n[Step 4] Saving centralized test set...")

    test_dir = os.path.join(output_dir, "test")
    os.makedirs(test_dir, exist_ok=True)

    np.save(os.path.join(test_dir, "X_test.npy"), X_test)
    np.save(os.path.join(test_dir, "y_test.npy"), y_test)
    print(f"  Saved test set: {test_dir}/ ({len(y_test)} samples)")

    print(f"\n{'='*60}")
    print(" Data preparation complete!")
    print(f" Per-client data: {output_dir}/client1/ ... client{num_clients}/")
    print(f" Test data: {test_dir}/")
    print(f"{'='*60}")

    return True


def generate_synthetic_data(
    output_dir: str = "./data",
    num_clients: int = 5,
    samples_per_client: int = 2000,
    test_samples: int = 1000,
    seed: int = 42,
):
    """
    Generate synthetic ECG-like data for testing the pipeline.
    NOT for real training — just to verify the system works end-to-end.
    """
    print("=" * 60)
    print(" FedHealth — Generating Synthetic Data (for testing only)")
    print(f" Clients: {num_clients} | Samples/client: {samples_per_client}")
    print("=" * 60)

    rng = np.random.default_rng(seed)

    # Class distribution (mimicking MIT-BIH imbalance)
    class_probs = np.array([0.828, 0.025, 0.066, 0.007, 0.074])

    for client_id in range(1, num_clients + 1):
        client_dir = os.path.join(output_dir, f"client{client_id}")
        os.makedirs(client_dir, exist_ok=True)

        # Generate non-IID distribution for this client
        client_probs = rng.dirichlet(class_probs * 10)
        labels = rng.choice(5, size=samples_per_client, p=client_probs)

        # Generate synthetic signals with class-dependent features
        signals = np.zeros((samples_per_client, 187), dtype=np.float32)
        for i in range(samples_per_client):
            # Base signal: sine wave with noise
            t = np.linspace(0, 1, 187)
            freq = 1.0 + labels[i] * 0.5  # Different frequency per class
            amplitude = 0.5 + labels[i] * 0.1
            signals[i] = amplitude * np.sin(2 * np.pi * freq * t) + rng.normal(0, 0.1, 187)

            # Add class-specific R-peak
            peak_pos = 72 + rng.integers(-5, 5)
            signals[i, peak_pos] += 1.0 + labels[i] * 0.3

            # Normalize to [0, 1]
            sig_min, sig_max = signals[i].min(), signals[i].max()
            if sig_max - sig_min > 1e-8:
                signals[i] = (signals[i] - sig_min) / (sig_max - sig_min)

        np.save(os.path.join(client_dir, "X.npy"), signals)
        np.save(os.path.join(client_dir, "y.npy"), labels.astype(np.int64))

        print(f"  Client {client_id}: {samples_per_client} samples")
        print_class_distribution(f"    ", labels)

    # Generate test set
    test_dir = os.path.join(output_dir, "test")
    os.makedirs(test_dir, exist_ok=True)

    test_labels = rng.choice(5, size=test_samples, p=class_probs)
    test_signals = np.zeros((test_samples, 187), dtype=np.float32)
    for i in range(test_samples):
        t = np.linspace(0, 1, 187)
        freq = 1.0 + test_labels[i] * 0.5
        amplitude = 0.5 + test_labels[i] * 0.1
        test_signals[i] = amplitude * np.sin(2 * np.pi * freq * t) + rng.normal(0, 0.1, 187)
        peak_pos = 72 + rng.integers(-5, 5)
        test_signals[i, peak_pos] += 1.0 + test_labels[i] * 0.3
        sig_min, sig_max = test_signals[i].min(), test_signals[i].max()
        if sig_max - sig_min > 1e-8:
            test_signals[i] = (test_signals[i] - sig_min) / (sig_max - sig_min)

    np.save(os.path.join(test_dir, "X_test.npy"), test_signals)
    np.save(os.path.join(test_dir, "y_test.npy"), test_labels.astype(np.int64))

    print(f"\n  Test set: {test_samples} samples")
    print_class_distribution(f"    ", test_labels)

    print(f"\n{'='*60}")
    print(" Synthetic data generated!")
    print(" WARNING: This is for testing only. Use real MIT-BIH data for training.")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description="FedHealth Data Preparation")
    parser.add_argument("--data-source", type=str, default="./data",
                        help="Directory containing mitbih_train.csv and mitbih_test.csv")
    parser.add_argument("--output-dir", type=str, default="./data",
                        help="Output directory for partitioned data")
    parser.add_argument("--num-clients", type=int, default=5,
                        help="Number of FL clients to partition data for")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Dirichlet concentration parameter (lower = more non-IID)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--synthetic", action="store_true",
                        help="Generate synthetic data for testing (no real dataset needed)")
    parser.add_argument("--samples-per-client", type=int, default=2000,
                        help="Samples per client for synthetic data")
    args = parser.parse_args()

    if args.synthetic:
        generate_synthetic_data(
            output_dir=args.output_dir,
            num_clients=args.num_clients,
            samples_per_client=args.samples_per_client,
            seed=args.seed,
        )
    else:
        prepare_data(
            data_source=args.data_source,
            output_dir=args.output_dir,
            num_clients=args.num_clients,
            alpha=args.alpha,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
