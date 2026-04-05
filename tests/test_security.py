"""
Unit tests for utils/security.py — FedHealth security primitives.
"""

import json
import os
import shutil
import tempfile
import unittest

import numpy as np

from utils.security import (
    ClientAuthenticator,
    DifferentialPrivacy,
    MaliciousClientDetector,
    RobustAggregation,
    SecureAggregator,
    SecurityLogger,
)


class TestSecureAggregator(unittest.TestCase):
    """Verify that pairwise additive masks cancel out after summation."""

    def test_masks_cancel_for_3_clients(self):
        """Sum of 3 masked updates should equal sum of 3 raw updates."""
        np.random.seed(42)
        client_ids = [1, 2, 3]
        server_round = 5

        # Create mock weight updates for each client
        raw_weights = {}
        for cid in client_ids:
            raw_weights[cid] = [np.random.randn(10, 5).astype(np.float32) for _ in range(3)]

        # Apply masks
        masked_weights = {}
        for cid in client_ids:
            masked_weights[cid] = SecureAggregator.apply_mask(
                raw_weights[cid], cid, client_ids, server_round
            )

        # Verify masks cancel out
        self.assertTrue(
            SecureAggregator.verify_masks_cancel(masked_weights, raw_weights, atol=1e-3)
        )

    def test_individual_masked_differs_from_raw(self):
        """A single client's masked weights should NOT equal its raw weights."""
        client_ids = [1, 2, 3]
        raw = [np.ones((5,), dtype=np.float32)]
        masked = SecureAggregator.apply_mask(raw, 1, client_ids, server_round=1)
        # They should differ (masks are non-zero)
        self.assertFalse(np.allclose(raw[0], masked[0], atol=1e-6))


class TestMaliciousClientDetector(unittest.TestCase):
    """Verify that poisoned updates are filtered."""

    def test_rejects_outlier_client(self):
        """A client with abnormally large weights should be rejected."""
        detector = MaliciousClientDetector(l2_norm_zscore=2.0, num_byzantine=1)

        # 3 normal clients + 1 poisoned
        normal = [np.random.randn(100).astype(np.float32) * 0.01]
        poisoned = [np.random.randn(100).astype(np.float32) * 100.0]  # 10000x larger

        updates = {
            1: [w.copy() for w in normal],
            2: [w.copy() for w in normal],
            3: [w.copy() for w in normal],
            4: poisoned,
        }

        result = detector.filter(updates)
        self.assertIn(4, result.rejected_ids)
        self.assertNotIn(4, result.accepted_ids)

    def test_accepts_all_normal_clients(self):
        """With similar updates, Krum should keep k=n-f clients (not reject any via L2-norm)."""
        detector = MaliciousClientDetector(l2_norm_zscore=3.0, num_byzantine=1)

        np.random.seed(42)
        updates = {
            1: [np.random.randn(50).astype(np.float32) * 0.01],
            2: [np.random.randn(50).astype(np.float32) * 0.01],
            3: [np.random.randn(50).astype(np.float32) * 0.01],
        }

        result = detector.filter(updates)
        # L2-norm gate should reject 0 (all norms are similar)
        # Multi-Krum keeps k = n - num_byzantine = 3 - 1 = 2
        self.assertEqual(len(result.accepted_ids), 2)
        # None should be rejected by L2-norm (Krum filtering is normal behavior)
        l2_rejections = [r for cid, r in result.rejection_reasons.items() if "L2-norm" in r]
        self.assertEqual(len(l2_rejections), 0)


class TestDifferentialPrivacy(unittest.TestCase):
    """Verify clipping and noise injection."""

    def test_clips_large_norm(self):
        """Weights with L2 norm > clip_norm should be scaled down."""
        dp = DifferentialPrivacy(clip_norm=1.0, noise_multiplier=0.0)
        # Create a vector with L2 norm = 10
        big_weight = np.ones(100, dtype=np.float32)
        big_weight = big_weight * (10.0 / np.linalg.norm(big_weight))

        result = dp.clip_and_noise([big_weight])
        result_norm = np.linalg.norm(result[0])
        # After clipping, norm should be <= clip_norm (+ small tolerance from noise=0)
        self.assertLessEqual(result_norm, 1.1)

    def test_adds_noise(self):
        """With noise_multiplier > 0, output should differ from input."""
        dp = DifferentialPrivacy(clip_norm=100.0, noise_multiplier=1.0)
        weight = np.zeros(100, dtype=np.float32)
        result = dp.clip_and_noise([weight])
        # Zero input + noise should not be zero
        self.assertFalse(np.allclose(result[0], 0.0, atol=1e-8))


class TestRobustAggregation(unittest.TestCase):
    """Verify trimmed mean excludes outliers."""

    def test_trimmed_mean_ignores_outlier(self):
        """With 5 clients and 1 outlier, trimmed mean should be close to the 4 normals."""
        normal = np.ones(10, dtype=np.float32)
        outlier = np.ones(10, dtype=np.float32) * 1000.0

        client_weights = [
            [normal.copy()],
            [normal.copy()],
            [normal.copy()],
            [normal.copy()],
            [outlier.copy()],
        ]

        result = RobustAggregation.trimmed_mean(client_weights, trim_ratio=0.2)
        # Should be close to 1.0 (ignoring the 1000.0 outlier)
        self.assertTrue(np.allclose(result[0], 1.0, atol=0.01))

    def test_simple_mean_includes_outlier(self):
        """Simple mean should be affected by the outlier."""
        normal = np.ones(10, dtype=np.float32)
        outlier = np.ones(10, dtype=np.float32) * 1000.0

        client_weights = [
            [normal.copy()],
            [normal.copy()],
            [normal.copy()],
            [normal.copy()],
            [outlier.copy()],
        ]

        result = RobustAggregation.simple_mean(client_weights)
        mean_val = result[0].mean()
        # Mean should be ~200.8 (significantly affected by outlier)
        self.assertGreater(mean_val, 100.0)


class TestClientAuthenticator(unittest.TestCase):
    """Verify HMAC token generation and validation."""

    def test_valid_token_accepted(self):
        auth = ClientAuthenticator("test-secret")
        token = auth.generate_token(client_id=1)
        self.assertTrue(auth.validate_token(1, token))

    def test_wrong_token_rejected(self):
        auth = ClientAuthenticator("test-secret")
        self.assertFalse(auth.validate_token(1, "wrong-token"))

    def test_different_clients_get_different_tokens(self):
        auth = ClientAuthenticator("test-secret")
        t1 = auth.generate_token(1)
        t2 = auth.generate_token(2)
        self.assertNotEqual(t1, t2)

    def test_different_secrets_produce_different_tokens(self):
        auth1 = ClientAuthenticator("secret-A")
        auth2 = ClientAuthenticator("secret-B")
        self.assertNotEqual(
            auth1.generate_token(1),
            auth2.generate_token(1),
        )


class TestSecurityLogger(unittest.TestCase):
    """Verify structured JSONL logging."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.log_path = os.path.join(self.tmp_dir, "security_events.jsonl")
        self.logger = SecurityLogger(self.log_path)

    def tearDown(self):
        shutil.rmtree(self.tmp_dir)

    def test_writes_events(self):
        self.logger.log("test_event", server_round=1, details={"key": "value"})
        events = self.logger.read_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event_type"], "test_event")
        self.assertEqual(events[0]["round"], 1)
        self.assertEqual(events[0]["details"]["key"], "value")

    def test_round_summary(self):
        self.logger.log_round_summary(
            server_round=5,
            total_clients=3,
            accepted=2,
            rejected=1,
            rejection_details={4: "poisoned"},
        )
        events = self.logger.read_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event_type"], "round_summary")
        self.assertEqual(events[0]["details"]["accepted"], 2)


if __name__ == "__main__":
    unittest.main()
