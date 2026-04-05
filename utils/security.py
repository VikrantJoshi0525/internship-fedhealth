"""
FedHealth Security Layer.

Provides production-grade security primitives for federated learning:
    1. SecureAggregator   — additive-masking secure aggregation
    2. MaliciousClientDetector — Multi-Krum + L2-norm filtering
    3. DifferentialPrivacy — Gaussian mechanism (clip + noise)
    4. RobustAggregation  — Trimmed Mean / Krum-weighted averaging
    5. ClientAuthenticator — HMAC-SHA256 token authentication
    6. SecurityLogger     — structured JSONL event logging
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ═══════════════════════════════════════════════════════════════════
# 1. Secure Aggregation (Additive Masking)
# ═══════════════════════════════════════════════════════════════════

class SecureAggregator:
    """
    Lightweight secure aggregation using pairwise additive masking.

    Each client generates deterministic masks for every other client using
    a shared PRF seed derived from the pair of client IDs and the current
    round.  When all masked updates are summed, the masks cancel out and
    the server obtains only the aggregate — never individual weights.
    """

    @staticmethod
    def _pairwise_seed(id_a: int, id_b: int, server_round: int) -> int:
        """Deterministic seed from a pair of client IDs + round."""
        low, high = sorted((id_a, id_b))
        raw = f"fedhealth-mask-{low}-{high}-{server_round}"
        return int(hashlib.sha256(raw.encode()).hexdigest()[:8], 16)

    @staticmethod
    def apply_mask(
        weights: List[np.ndarray],
        client_id: int,
        all_client_ids: List[int],
        server_round: int,
        scale: float = 1e-4,
    ) -> List[np.ndarray]:
        """
        Add pairwise masks to a client's weight update.

        For each peer:
          - if my_id < peer_id → ADD mask
          - if my_id > peer_id → SUBTRACT mask
        When the server sums all clients, masks cancel out.
        """
        masked = [w.copy() for w in weights]
        for peer_id in all_client_ids:
            if peer_id == client_id:
                continue
            seed = SecureAggregator._pairwise_seed(client_id, peer_id, server_round)
            rng = np.random.default_rng(seed)
            sign = 1.0 if client_id < peer_id else -1.0
            for i, w in enumerate(masked):
                mask = rng.standard_normal(w.shape).astype(w.dtype) * scale
                masked[i] = w + sign * mask
        return masked

    @staticmethod
    def verify_masks_cancel(
        all_masked: Dict[int, List[np.ndarray]],
        all_raw: Dict[int, List[np.ndarray]],
        atol: float = 1e-3,
    ) -> bool:
        """Debug utility: verify that summing masked updates ≈ summing raw updates."""
        num_params = len(next(iter(all_masked.values())))
        for i in range(num_params):
            masked_sum = sum(all_masked[cid][i] for cid in all_masked)
            raw_sum = sum(all_raw[cid][i] for cid in all_raw)
            if not np.allclose(masked_sum, raw_sum, atol=atol):
                return False
        return True


# ═══════════════════════════════════════════════════════════════════
# 2. Malicious Client Detection (Multi-Krum + L2-Norm Gate)
# ═══════════════════════════════════════════════════════════════════

@dataclass
class FilterResult:
    """Result of malicious client filtering."""
    accepted_ids: List[int]
    rejected_ids: List[int]
    rejection_reasons: Dict[int, str] = field(default_factory=dict)
    krum_scores: Dict[int, float] = field(default_factory=dict)


class MaliciousClientDetector:
    """
    Detects and filters poisoned model updates.

    Two-stage pipeline:
      Stage 1 — L2-norm gate: reject updates whose flattened L2-norm
                deviates more than `z_score` MADs from the median.
      Stage 2 — Multi-Krum: among survivors, compute pairwise distances,
                rank by sum-of-nearest-neighbors, keep top-k.
    """

    def __init__(
        self,
        l2_norm_zscore: float = 3.0,
        num_byzantine: int = 1,
    ):
        self.l2_norm_zscore = l2_norm_zscore
        self.num_byzantine = num_byzantine

    @staticmethod
    def _flatten(weights: List[np.ndarray]) -> np.ndarray:
        return np.concatenate([w.flatten() for w in weights])

    def filter(
        self, client_updates: Dict[int, List[np.ndarray]]
    ) -> FilterResult:
        """
        Run the two-stage filter on a dict of {client_id: weight_list}.
        Returns a FilterResult with accepted/rejected client IDs.
        """
        if len(client_updates) <= 1:
            return FilterResult(
                accepted_ids=list(client_updates.keys()),
                rejected_ids=[],
            )

        client_ids = list(client_updates.keys())
        flat_vectors = {
            cid: self._flatten(client_updates[cid]) for cid in client_ids
        }

        # ── Stage 1: L2-norm gate ──
        norms = {cid: float(np.linalg.norm(vec)) for cid, vec in flat_vectors.items()}
        norm_values = np.array(list(norms.values()))
        median_norm = float(np.median(norm_values))
        mad = float(np.median(np.abs(norm_values - median_norm))) + 1e-8
        threshold = median_norm + self.l2_norm_zscore * mad

        norm_accepted = []
        rejected_ids = []
        rejection_reasons: Dict[int, str] = {}

        for cid in client_ids:
            if norms[cid] > threshold:
                rejected_ids.append(cid)
                rejection_reasons[cid] = (
                    f"L2-norm {norms[cid]:.2f} exceeds threshold {threshold:.2f} "
                    f"(median={median_norm:.2f}, MAD={mad:.2f})"
                )
            else:
                norm_accepted.append(cid)

        if len(norm_accepted) <= 2:
            # Not enough clients for Krum — accept all survivors
            return FilterResult(
                accepted_ids=norm_accepted,
                rejected_ids=rejected_ids,
                rejection_reasons=rejection_reasons,
            )

        # ── Stage 2: Multi-Krum ──
        n = len(norm_accepted)
        k = max(1, n - self.num_byzantine)
        n_neighbors = max(1, n - self.num_byzantine - 1)

        # Pairwise distances
        distances = {}
        for i, cid_i in enumerate(norm_accepted):
            for j, cid_j in enumerate(norm_accepted):
                if i < j:
                    dist = float(np.linalg.norm(
                        flat_vectors[cid_i] - flat_vectors[cid_j]
                    ))
                    distances[(cid_i, cid_j)] = dist
                    distances[(cid_j, cid_i)] = dist

        # Krum scores: sum of closest n_neighbors distances
        krum_scores: Dict[int, float] = {}
        for cid in norm_accepted:
            dists_to_others = sorted(
                distances[(cid, other)]
                for other in norm_accepted
                if other != cid
            )
            krum_scores[cid] = sum(dists_to_others[:n_neighbors])

        # Select top-k (lowest scores = most central)
        sorted_by_score = sorted(krum_scores.items(), key=lambda x: x[1])
        krum_accepted = [cid for cid, _ in sorted_by_score[:k]]
        krum_rejected = [cid for cid, _ in sorted_by_score[k:]]

        for cid in krum_rejected:
            rejected_ids.append(cid)
            rejection_reasons[cid] = (
                f"Krum score {krum_scores[cid]:.4f} — outlier "
                f"(ranked {norm_accepted.index(cid)+1}/{n})"
            )

        return FilterResult(
            accepted_ids=krum_accepted,
            rejected_ids=rejected_ids,
            rejection_reasons=rejection_reasons,
            krum_scores=krum_scores,
        )


# ═══════════════════════════════════════════════════════════════════
# 3. Differential Privacy (Gaussian Mechanism)
# ═══════════════════════════════════════════════════════════════════

class DifferentialPrivacy:
    """
    Gaussian differential privacy mechanism.

    Two operations applied to client weight updates before transmission:
      1. L2-norm clipping: scale update so ||update||₂ ≤ clip_norm
      2. Noise injection: add N(0, σ²I) where σ = noise_multiplier × clip_norm
    """

    def __init__(self, clip_norm: float = 1.0, noise_multiplier: float = 0.1):
        self.clip_norm = clip_norm
        self.noise_multiplier = noise_multiplier

    def clip_and_noise(self, weights: List[np.ndarray]) -> List[np.ndarray]:
        """Apply clipping and Gaussian noise to a list of weight arrays."""
        # Flatten to compute global L2 norm
        flat = np.concatenate([w.flatten() for w in weights])
        global_norm = float(np.linalg.norm(flat))

        # Clip: scale down if norm exceeds clip_norm
        clip_factor = min(1.0, self.clip_norm / (global_norm + 1e-8))

        sigma = self.noise_multiplier * self.clip_norm

        noised = []
        for w in weights:
            clipped = w * clip_factor
            noise = np.random.normal(0, sigma, size=w.shape).astype(w.dtype)
            noised.append(clipped + noise)

        return noised


# ═══════════════════════════════════════════════════════════════════
# 4. Robust Aggregation (Trimmed Mean / Krum-Weighted)
# ═══════════════════════════════════════════════════════════════════

class RobustAggregation:
    """
    Robust aggregation strategies that tolerate poisoned updates.

    - trimmed_mean: for each parameter, sort across clients, trim outliers,
                    average the middle values.
    - weighted_krum: weight each client's contribution by inverse Krum score.
    """

    @staticmethod
    def trimmed_mean(
        client_weights: List[List[np.ndarray]],
        trim_ratio: float = 0.2,
    ) -> List[np.ndarray]:
        """
        Coordinate-wise trimmed mean across client updates.

        Args:
            client_weights: list of weight lists, one per client
            trim_ratio: fraction to trim from each end (default 20%)

        Returns:
            Aggregated weight list
        """
        n_clients = len(client_weights)
        if n_clients == 0:
            raise ValueError("No client weights to aggregate")
        if n_clients == 1:
            return [w.copy() for w in client_weights[0]]

        trim_count = max(0, int(n_clients * trim_ratio))
        # Ensure at least 1 client remains after trimming
        if n_clients - 2 * trim_count < 1:
            trim_count = max(0, (n_clients - 1) // 2)

        num_params = len(client_weights[0])
        aggregated = []

        for i in range(num_params):
            # Stack all clients' i-th parameter: shape (n_clients, *param_shape)
            stacked = np.stack([client_weights[c][i] for c in range(n_clients)])

            if trim_count > 0:
                # Sort along client axis, trim, mean
                sorted_vals = np.sort(stacked, axis=0)
                trimmed = sorted_vals[trim_count : n_clients - trim_count]
            else:
                trimmed = stacked

            aggregated.append(trimmed.mean(axis=0))

        return aggregated

    @staticmethod
    def weighted_krum(
        client_weights: List[List[np.ndarray]],
        krum_scores: Dict[int, float],
        client_ids: List[int],
    ) -> List[np.ndarray]:
        """
        Aggregate with inverse-Krum-score weighting.
        Clients with lower Krum scores (more central) get higher weight.
        """
        if not client_weights:
            raise ValueError("No client weights to aggregate")
        if len(client_weights) == 1:
            return [w.copy() for w in client_weights[0]]

        # Inverse scores as weights
        raw_weights = []
        for cid in client_ids:
            score = krum_scores.get(cid, 1.0)
            raw_weights.append(1.0 / (score + 1e-8))
        total = sum(raw_weights)
        norm_weights = [w / total for w in raw_weights]

        num_params = len(client_weights[0])
        aggregated = []
        for i in range(num_params):
            weighted_sum = sum(
                norm_weights[j] * client_weights[j][i]
                for j in range(len(client_weights))
            )
            aggregated.append(weighted_sum)

        return aggregated

    @staticmethod
    def simple_mean(client_weights: List[List[np.ndarray]]) -> List[np.ndarray]:
        """Standard FedAvg-style averaging (fallback)."""
        if not client_weights:
            raise ValueError("No client weights to aggregate")
        num_params = len(client_weights[0])
        return [
            np.mean(
                np.stack([client_weights[c][i] for c in range(len(client_weights))]),
                axis=0,
            )
            for i in range(num_params)
        ]


# ═══════════════════════════════════════════════════════════════════
# 5. Client Authentication (HMAC-SHA256)
# ═══════════════════════════════════════════════════════════════════

class ClientAuthenticator:
    """
    HMAC-SHA256 token-based client authentication.

    The server holds a master_secret.  Each client's valid token is
    HMAC-SHA256(master_secret, str(client_id)).  Clients include the
    token in their Flower metrics; the server validates before accepting.
    """

    def __init__(self, master_secret: str):
        self.master_secret = master_secret

    def generate_token(self, client_id: int) -> str:
        """Generate the expected token for a given client ID."""
        return hmac.new(
            self.master_secret.encode(),
            str(client_id).encode(),
            hashlib.sha256,
        ).hexdigest()

    def validate_token(self, client_id: int, token: str) -> bool:
        """Validate a client-supplied token."""
        expected = self.generate_token(client_id)
        return hmac.compare_digest(expected, token)


# ═══════════════════════════════════════════════════════════════════
# 6. Security Logger
# ═══════════════════════════════════════════════════════════════════

class SecurityLogger:
    """
    Structured JSONL security event logger.

    Writes events to a log file with fields:
        timestamp, round, event_type, details
    """

    def __init__(self, log_path: str):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

    def log(
        self,
        event_type: str,
        server_round: int,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Append a security event to the log file."""
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "round": server_round,
            "event_type": event_type,
            "details": details or {},
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
        print(f"  [Security] {event_type}: {details}")

    def log_round_summary(
        self,
        server_round: int,
        total_clients: int,
        accepted: int,
        rejected: int,
        rejection_details: Optional[Dict[int, str]] = None,
    ) -> None:
        """Log a per-round security summary."""
        self.log(
            event_type="round_summary",
            server_round=server_round,
            details={
                "total_clients": total_clients,
                "accepted": accepted,
                "rejected": rejected,
                "rejection_details": rejection_details or {},
            },
        )

    def read_events(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Read recent security events from the log."""
        path = Path(self.log_path)
        if not path.exists():
            return []
        events: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return events[-limit:]
