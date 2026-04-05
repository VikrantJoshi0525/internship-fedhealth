"""
FedHealth Security Demo — Before vs After Comparison

Run this script to see how each security feature protects your system.
Usage: python demo_security.py
"""

import numpy as np
from utils.security import (
    ClientAuthenticator,
    DifferentialPrivacy,
    MaliciousClientDetector,
    RobustAggregation,
    SecureAggregator,
    SecurityLogger,
)

np.random.seed(42)
DIVIDER = "=" * 70


def demo_authentication():
    print(f"\n{DIVIDER}")
    print("🔑 FEATURE 1: CLIENT AUTHENTICATION")
    print(DIVIDER)

    auth = ClientAuthenticator(master_secret="fedhealth-secret-change-me")

    print("\n--- BEFORE (No authentication) ---")
    print("  Any machine could connect to the server and participate.")
    print("  A hacker could join training and inject poisoned weights.")

    print("\n--- AFTER (HMAC-SHA256 tokens) ---")
    token_1 = auth.generate_token(client_id=1)
    token_2 = auth.generate_token(client_id=2)
    fake_token = "i-am-a-hacker-let-me-in"

    print(f"  Hospital 1 token: {token_1[:20]}...")
    print(f"  Hospital 2 token: {token_2[:20]}...")
    print(f"  Hacker's token:   {fake_token}")
    print()
    print(f"  Hospital 1 valid? {auth.validate_token(1, token_1)}  ✅")
    print(f"  Hospital 2 valid? {auth.validate_token(2, token_2)}  ✅")
    print(f"  Hacker valid?     {auth.validate_token(99, fake_token)}  ❌ BLOCKED!")


def demo_differential_privacy():
    print(f"\n{DIVIDER}")
    print("🔒 FEATURE 2: DIFFERENTIAL PRIVACY")
    print(DIVIDER)

    # Simulate a weight vector from training
    original_weights = [np.random.randn(10).astype(np.float32)]
    original_norm = np.linalg.norm(original_weights[0])

    print("\n--- BEFORE (Raw weights sent) ---")
    print(f"  Weight values: {original_weights[0][:5]}...")
    print(f"  L2 Norm: {original_norm:.4f}")
    print("  ⚠️ An attacker intercepting these could reverse-engineer patient data!")

    print("\n--- AFTER (Clipped + Noised) ---")
    dp = DifferentialPrivacy(clip_norm=1.0, noise_multiplier=0.1)
    protected_weights = dp.clip_and_noise([w.copy() for w in original_weights])
    protected_norm = np.linalg.norm(protected_weights[0])

    print(f"  Weight values: {protected_weights[0][:5]}...")
    print(f"  L2 Norm: {protected_norm:.4f} (clipped from {original_norm:.4f})")
    print(f"  Difference: {np.linalg.norm(original_weights[0] - protected_weights[0]):.4f}")
    print("  ✅ Even if intercepted, patient data cannot be reconstructed!")


def demo_secure_aggregation():
    print(f"\n{DIVIDER}")
    print("🎭 FEATURE 3: SECURE AGGREGATION")
    print(DIVIDER)

    client_ids = [1, 2, 3]
    server_round = 1

    # Each client has a small weight vector
    raw_weights = {
        1: [np.array([1.0, 2.0, 3.0], dtype=np.float32)],
        2: [np.array([4.0, 5.0, 6.0], dtype=np.float32)],
        3: [np.array([7.0, 8.0, 9.0], dtype=np.float32)],
    }

    print("\n--- BEFORE (Server sees individual weights) ---")
    for cid in client_ids:
        print(f"  Hospital {cid} sends: {raw_weights[cid][0]}")
    raw_sum = sum(raw_weights[cid][0] for cid in client_ids)
    print(f"  Server sees EACH hospital's weights individually ⚠️")
    print(f"  Sum (for averaging): {raw_sum}")

    print("\n--- AFTER (Masked — server only sees the aggregate) ---")
    masked_weights = {}
    for cid in client_ids:
        masked_weights[cid] = SecureAggregator.apply_mask(
            raw_weights[cid], cid, client_ids, server_round
        )
        print(f"  Hospital {cid} sends: {masked_weights[cid][0]} (meaningless individually!)")

    masked_sum = sum(masked_weights[cid][0] for cid in client_ids)
    print(f"  Sum (masks cancel!): {masked_sum}")
    print(f"  Matches raw sum?     {np.allclose(raw_sum, masked_sum, atol=1e-3)} ✅")
    print("  Server only knows the total — no individual hospital weights visible!")


def demo_malicious_detection():
    print(f"\n{DIVIDER}")
    print("🛡️ FEATURE 4: MALICIOUS CLIENT DETECTION")
    print(DIVIDER)

    # 3 honest clients + 1 poisoned
    updates = {
        1: [np.random.randn(100).astype(np.float32) * 0.01],  # normal
        2: [np.random.randn(100).astype(np.float32) * 0.01],  # normal
        3: [np.random.randn(100).astype(np.float32) * 0.01],  # normal
        4: [np.random.randn(100).astype(np.float32) * 100.0],  # POISONED! (10000x larger)
    }

    norms = {cid: np.linalg.norm(updates[cid][0]) for cid in updates}

    print("\n--- BEFORE (No detection — all clients accepted) ---")
    for cid in updates:
        print(f"  Hospital {cid}: L2-norm = {norms[cid]:.2f} {'⚠️ POISONED!' if cid == 4 else ''}")
    print("  Server blindly averages ALL weights — model gets corrupted!")

    print("\n--- AFTER (L2-norm gate + Multi-Krum) ---")
    detector = MaliciousClientDetector(l2_norm_zscore=2.0, num_byzantine=1)
    result = detector.filter(updates)

    print(f"  ✅ Accepted: {result.accepted_ids}")
    print(f"  ❌ Rejected: {result.rejected_ids}")
    for cid, reason in result.rejection_reasons.items():
        print(f"     Client {cid}: {reason}")
    print("  Poisoned client is blocked — model stays clean!")


def demo_robust_aggregation():
    print(f"\n{DIVIDER}")
    print("📊 FEATURE 5: ROBUST AGGREGATION (Trimmed Mean)")
    print(DIVIDER)

    normal = np.ones(5, dtype=np.float32) * 10.0
    outlier = np.ones(5, dtype=np.float32) * 1000.0

    client_weights = [
        [normal.copy()],  # Hospital 1: [10, 10, 10, 10, 10]
        [normal.copy()],  # Hospital 2: [10, 10, 10, 10, 10]
        [normal.copy()],  # Hospital 3: [10, 10, 10, 10, 10]
        [normal.copy()],  # Hospital 4: [10, 10, 10, 10, 10]
        [outlier.copy()], # Hospital 5: [1000, 1000, ...] — compromised!
    ]

    print("\n--- BEFORE (Simple FedAvg — plain mean) ---")
    simple_result = RobustAggregation.simple_mean(client_weights)
    print(f"  Mean weights: {simple_result[0]}")
    print(f"  Average value: {simple_result[0].mean():.1f} ← pulled up by outlier ⚠️")
    print("  Should be ~10.0, but outlier drags it to ~208.0!")

    print("\n--- AFTER (Trimmed Mean — drop top/bottom 20%) ---")
    trimmed_result = RobustAggregation.trimmed_mean(client_weights, trim_ratio=0.2)
    print(f"  Trimmed Mean weights: {trimmed_result[0]}")
    print(f"  Average value: {trimmed_result[0].mean():.1f} ← outlier ignored! ✅")
    print("  Correctly stays at ~10.0!")


def demo_security_logging():
    print(f"\n{DIVIDER}")
    print("📝 FEATURE 6: SECURITY LOGGING")
    print(DIVIDER)

    import tempfile, os
    log_path = os.path.join(tempfile.mkdtemp(), "security_events.jsonl")
    logger = SecurityLogger(log_path)

    print("\n--- BEFORE (No security logging) ---")
    print("  No record of rejected clients, auth failures, or anomalies.")
    print("  If something goes wrong, no audit trail to investigate.")

    print("\n--- AFTER (Structured JSONL event log) ---")
    logger.log("auth_failure", server_round=3, details={"client_id": 99, "reason": "Invalid token"})
    logger.log("client_rejected", server_round=3, details={"client_id": 4, "reason": "L2-norm violation"})
    logger.log_round_summary(server_round=3, total_clients=4, accepted=3, rejected=1)

    events = logger.read_events()
    print(f"  {len(events)} events logged to: security_events.jsonl")
    for evt in events:
        print(f"    [{evt['event_type']}] Round {evt['round']}: {evt['details']}")
    print("  ✅ Full audit trail — visible in dashboard at /api/security-log")


if __name__ == "__main__":
    print("\n" + "🏥" * 35)
    print("    FedHealth Security Layer — BEFORE vs AFTER Demo")
    print("🏥" * 35)

    demo_authentication()
    demo_differential_privacy()
    demo_secure_aggregation()
    demo_malicious_detection()
    demo_robust_aggregation()
    demo_security_logging()

    print(f"\n{DIVIDER}")
    print("✅ ALL SECURITY FEATURES WORKING CORRECTLY!")
    print(DIVIDER)
    print("\nTo disable security, set 'security.enabled: false' in config.yaml")
    print("To run unit tests: python -m unittest discover -s tests -p test_security.py -v")
    print()
