"""
Real-time inference engine for ECG arrhythmia classification.

Loads the latest global model checkpoint (from federated training),
classifies individual heartbeat segments, and applies confidence
thresholding + consecutive-beat voting for robust alert generation.
"""

import os
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from models.ecg_resnet import ECGResNet


CLASS_NAMES = ["N", "S", "V", "F", "Q"]
CLASS_FULL = [
    "Normal",
    "Supraventricular ectopic",
    "Ventricular ectopic",
    "Fusion",
    "Unknown/Paced",
]
# Classes that warrant clinical alert
ALERT_CLASSES = {"S", "V", "F"}


class InferenceEngine:
    """
    Real-time ECG inference engine.

    Classifies individual heartbeats using a trained ECGResNet model.
    Applies confidence thresholding and consecutive-beat voting
    to reduce false alarms.
    """

    def __init__(
        self,
        checkpoint_path: str = "./checkpoints/global_model_best.pt",
        num_classes: int = 5,
        confidence_threshold: float = 0.8,
        consecutive_beats_alert: int = 3,
        device: Optional[torch.device] = None,
        model: Optional[torch.nn.Module] = None,
    ):
        """
        Args:
            checkpoint_path: path to the trained model checkpoint
            num_classes: number of output classes (5 for AAMI)
            confidence_threshold: minimum softmax confidence to accept a prediction
            consecutive_beats_alert: number of consecutive abnormal beats to trigger alert
            device: compute device (auto-detect if None)
            model: existing in-memory model (skips checkpoint loading if provided)
        """
        self.checkpoint_path = checkpoint_path
        self.num_classes = num_classes
        self.confidence_threshold = confidence_threshold
        self.consecutive_beats_alert = consecutive_beats_alert
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Initialize model
        if model is not None:
            self.model = model
        else:
            self.model = ECGResNet(num_classes=num_classes)
            self._load_checkpoint()
            self.model.to(self.device)
            self.model.eval()

        # Sliding window of recent predictions for voting
        self.recent_predictions = deque(maxlen=10)

        # Statistics
        self.total_beats_classified = 0
        self.alert_count = 0

    def _load_checkpoint(self):
        """Load model weights from checkpoint file."""
        if not os.path.exists(self.checkpoint_path):
            print(f"[InferenceEngine] WARNING: No checkpoint at {self.checkpoint_path}")
            print("[InferenceEngine] Using randomly initialized model weights")
            return

        state_dict = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        print(f"[InferenceEngine] Loaded model from {self.checkpoint_path}")

    def reload_model(self):
        """Reload model from checkpoint (call after new FL round completes)."""
        self._load_checkpoint()
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def classify_beat(self, beat: np.ndarray) -> Dict:
        """
        Classify a single heartbeat.

        Args:
            beat: numpy array of shape (187,) — normalized ECG beat

        Returns:
            Dictionary with:
                - class_id: predicted class (0-4)
                - class_name: AAMI class name (N/S/V/F/Q)
                - class_description: full class description
                - confidence: softmax probability of predicted class
                - all_probabilities: dict of class_name → probability
                - is_abnormal: True if class is S, V, or F
                - alert: True if consecutive abnormal beats exceed threshold
                - inference_time_ms: inference latency in milliseconds
        """
        start_time = time.perf_counter()

        # Prepare input tensor: (1, 1, 187)
        tensor = torch.FloatTensor(beat).unsqueeze(0).unsqueeze(0).to(self.device)

        # Forward pass
        logits = self.model(tensor)  # (1, 5)
        probabilities = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()  # (5,)

        # Get prediction
        class_id = int(np.argmax(probabilities))
        confidence = float(probabilities[class_id])

        inference_time = (time.perf_counter() - start_time) * 1000  # ms

        # Apply confidence thresholding
        if confidence < self.confidence_threshold:
            class_name = "uncertain"
            is_abnormal = False
        else:
            class_name = CLASS_NAMES[class_id]
            is_abnormal = class_name in ALERT_CLASSES

        # Update recent predictions for voting
        self.recent_predictions.append({
            "class_id": class_id,
            "class_name": class_name,
            "is_abnormal": is_abnormal,
            "confidence": confidence,
        })

        # Check for consecutive abnormal beats
        alert = self._check_alert()
        if alert:
            self.alert_count += 1

        self.total_beats_classified += 1

        return {
            "class_id": class_id,
            "class_name": CLASS_NAMES[class_id],
            "class_description": CLASS_FULL[class_id],
            "confidence": confidence,
            "all_probabilities": {
                CLASS_NAMES[i]: float(probabilities[i])
                for i in range(self.num_classes)
            },
            "is_abnormal": is_abnormal,
            "alert": alert,
            "inference_time_ms": inference_time,
        }

    def classify_batch(self, beats: List[np.ndarray]) -> List[Dict]:
        """
        Classify a batch of heartbeats.

        Args:
            beats: list of numpy arrays, each of shape (187,)

        Returns:
            List of classification result dicts
        """
        return [self.classify_beat(beat) for beat in beats]

    def _check_alert(self) -> bool:
        """
        Check if the last N consecutive beats are all abnormal.
        Returns True if an alert should be triggered.
        """
        if len(self.recent_predictions) < self.consecutive_beats_alert:
            return False

        recent = list(self.recent_predictions)[-self.consecutive_beats_alert:]
        return all(p["is_abnormal"] for p in recent)

    def get_stats(self) -> Dict:
        """Return inference statistics."""
        return {
            "total_beats_classified": self.total_beats_classified,
            "alert_count": self.alert_count,
            "model_checkpoint": self.checkpoint_path,
            "device": str(self.device),
        }
