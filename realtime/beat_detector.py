"""
Real-time R-peak detection for streaming ECG signals.

Uses a circular buffer to accumulate incoming samples,
runs peak detection on the buffer, and identifies new beats
that haven't been processed yet.
"""

import numpy as np
from collections import deque
from typing import List, Tuple, Optional

try:
    import neurokit2 as nk
    HAS_NEUROKIT = True
except ImportError:
    HAS_NEUROKIT = False
    print("[WARNING] neurokit2 not installed. Install with: pip install neurokit2")


class BeatDetector:
    """
    Real-time beat detector using a circular buffer + R-peak detection.

    Accumulates raw ECG samples, detects R-peaks, and extracts
    individual heartbeat segments (187 samples each) for inference.
    """

    def __init__(
        self,
        sampling_rate: int = 360,
        buffer_size: int = 2000,
        beat_before: int = 72,
        beat_after: int = 114,
        refractory_samples: int = 100,
    ):
        """
        Args:
            sampling_rate: ECG sampling rate in Hz (MIT-BIH = 360)
            buffer_size: circular buffer size in samples (~5.5s at 360Hz)
            beat_before: samples to extract before R-peak
            beat_after: samples to extract after R-peak (total = before + after + 1 = 187)
            refractory_samples: minimum samples between consecutive peaks
                                (prevents double-detection, ~278ms at 360Hz)
        """
        self.sampling_rate = sampling_rate
        self.buffer_size = buffer_size
        self.beat_before = beat_before
        self.beat_after = beat_after
        self.refractory_samples = refractory_samples

        # Circular buffer for incoming samples
        self.buffer = np.zeros(buffer_size, dtype=np.float64)
        self.buffer_pos = 0  # Write position in circular buffer
        self.total_samples_received = 0

        # Track which peaks have already been processed
        self.last_processed_global_index = -1

    def add_samples(self, samples: np.ndarray):
        """
        Add new ECG samples to the circular buffer.

        Args:
            samples: 1D array of new ECG samples
        """
        n = len(samples)
        self.total_samples_received += n

        if n >= self.buffer_size:
            # If more samples than buffer, keep only the last buffer_size
            self.buffer[:] = samples[-self.buffer_size:]
            self.buffer_pos = 0
        else:
            # Write into circular buffer
            end_pos = self.buffer_pos + n
            if end_pos <= self.buffer_size:
                self.buffer[self.buffer_pos:end_pos] = samples
            else:
                # Wrap around
                overflow = end_pos - self.buffer_size
                self.buffer[self.buffer_pos:] = samples[:n - overflow]
                self.buffer[:overflow] = samples[n - overflow:]
            self.buffer_pos = end_pos % self.buffer_size

    def _get_linear_buffer(self) -> np.ndarray:
        """Get the buffer contents in chronological order."""
        if self.total_samples_received < self.buffer_size:
            return self.buffer[:self.buffer_pos].copy()
        else:
            return np.concatenate([
                self.buffer[self.buffer_pos:],
                self.buffer[:self.buffer_pos]
            ])

    def detect_new_beats(self) -> List[Tuple[np.ndarray, int]]:
        """
        Detect new R-peaks and extract beat segments.

        Returns:
            List of (beat_signal, global_sample_index) tuples.
            Each beat_signal is a normalized array of length 187.
        """
        if self.total_samples_received < self.beat_before + self.beat_after + 1:
            return []  # Not enough data yet

        linear_buffer = self._get_linear_buffer()
        buf_len = len(linear_buffer)

        if buf_len < 200:  # Need minimum data for peak detection
            return []

        # Detect R-peaks
        peaks = self._detect_peaks(linear_buffer)

        if len(peaks) == 0:
            return []

        # Convert buffer-local peak indices to global indices
        buffer_start_global = self.total_samples_received - buf_len

        new_beats = []
        for peak_idx in peaks:
            global_idx = buffer_start_global + peak_idx

            # Skip already-processed peaks
            if global_idx <= self.last_processed_global_index:
                continue

            # Skip if too close to previous peak (refractory period)
            if (global_idx - self.last_processed_global_index) < self.refractory_samples:
                continue

            # Check if we have enough context around this peak
            if peak_idx < self.beat_before or peak_idx + self.beat_after >= buf_len:
                continue

            # Extract beat segment
            start = peak_idx - self.beat_before
            end = peak_idx + self.beat_after + 1  # +1 to get exactly 187 samples
            beat = linear_buffer[start:end].copy()

            # Ensure correct length
            if len(beat) != self.beat_before + self.beat_after + 1:
                continue

            # Normalize beat to [0, 1]
            beat = self._normalize_beat(beat)

            new_beats.append((beat, global_idx))
            self.last_processed_global_index = global_idx

        return new_beats

    def _detect_peaks(self, signal: np.ndarray) -> np.ndarray:
        """
        Detect R-peaks in the signal using NeuroKit2.

        Falls back to a simple threshold-based detector if NeuroKit2
        is not available.
        """
        if HAS_NEUROKIT:
            try:
                # Clean the ECG signal
                cleaned = nk.ecg_clean(signal, sampling_rate=self.sampling_rate)

                # Find R-peaks
                _, info = nk.ecg_peaks(cleaned, sampling_rate=self.sampling_rate)
                peaks = info.get("ECG_R_Peaks", np.array([]))
                return np.array(peaks, dtype=int)
            except Exception:
                # Fall back to simple detection on error
                return self._simple_peak_detection(signal)
        else:
            return self._simple_peak_detection(signal)

    def _simple_peak_detection(self, signal: np.ndarray) -> np.ndarray:
        """
        Simple threshold-based R-peak detection (fallback).
        Uses z-score thresholding + minimum distance.
        """
        if len(signal) < 10:
            return np.array([])

        # Normalize
        mean = np.mean(signal)
        std = np.std(signal)
        if std < 1e-8:
            return np.array([])

        normalized = (signal - mean) / std

        # Find peaks above threshold
        threshold = 1.5  # Z-score threshold
        min_distance = int(0.4 * self.sampling_rate)  # Minimum 400ms between peaks

        peaks = []
        i = 1
        while i < len(normalized) - 1:
            if (normalized[i] > threshold and
                normalized[i] > normalized[i-1] and
                normalized[i] > normalized[i+1]):
                peaks.append(i)
                i += min_distance  # Skip refractory period
            else:
                i += 1

        return np.array(peaks, dtype=int)

    @staticmethod
    def _normalize_beat(beat: np.ndarray) -> np.ndarray:
        """Min-max normalize a beat to [0, 1]."""
        min_val = beat.min()
        max_val = beat.max()
        rng = max_val - min_val
        if rng < 1e-8:
            return np.zeros_like(beat, dtype=np.float32)
        return ((beat - min_val) / rng).astype(np.float32)

    def reset(self):
        """Reset the detector state."""
        self.buffer = np.zeros(self.buffer_size, dtype=np.float64)
        self.buffer_pos = 0
        self.total_samples_received = 0
        self.last_processed_global_index = -1
