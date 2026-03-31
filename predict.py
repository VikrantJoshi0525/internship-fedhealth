"""
Local inference CLI for FedHealth.

Supports:
    - beat-level inference from a file or test-set row
    - session-level inference for a short sequence of beats
    - patient/session summaries suitable for demoing local clinical workflows
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch

from models.ecg_resnet import ECGResNet
from realtime.alert_manager import AlertManager
from utils.runtime import load_config, resolve_run_context


CLASS_MAP = {
    0: "N (Normal Beat)",
    1: "S (Supraventricular Ectopic Beat)",
    2: "V (Ventricular Ectopic Beat)",
    3: "F (Fusion Beat)",
    4: "Q (Unknown Beat)",
}


def resolve_model_path(cfg: dict, run_dir: str | None, explicit_model_path: str | None) -> Path:
    if explicit_model_path:
        return Path(explicit_model_path)

    context = resolve_run_context(cfg, run_dir=run_dir, allow_legacy=True)
    final_model = Path(context.final_model_path)
    if final_model.exists():
        return final_model
    best_model = Path(context.best_checkpoint_path)
    if best_model.exists():
        return best_model

    legacy_final = Path(cfg.get("paths", {}).get("legacy_checkpoints_dir", "./checkpoints")) / "final_global_model.pth"
    if legacy_final.exists():
        return legacy_final
    return Path(cfg.get("paths", {}).get("legacy_checkpoints_dir", "./checkpoints")) / "global_model_best.pt"


def load_model(model_path: Path, model_config: dict, device: torch.device) -> ECGResNet:
    model = ECGResNet(num_classes=model_config.get("num_classes", 5))
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print(f"Loaded model from '{model_path}'")
    return model


def _normalize_rows(rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.float32)
    if rows.ndim == 1:
        rows = rows.reshape(1, -1)
    if rows.shape[1] != 187:
        raise ValueError(f"Expected input with 187 samples per beat, got shape {rows.shape}")
    return rows


def load_input_beats(
    cfg: dict,
    input_file: str | None,
    sample_index: int | None,
    session_length: int,
) -> Tuple[np.ndarray, List[int | None]]:
    if input_file:
        path = Path(input_file)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found at {path}")
        if path.suffix.lower() == ".npy":
            beats = np.load(path)
        else:
            beats = pd.read_csv(path, header=None).values
        beats = _normalize_rows(beats)
        return beats, [None] * len(beats)

    data_dir = Path(cfg.get("paths", {}).get("data_dir", "./data"))
    test_path = data_dir / "mitbih_test.csv"
    if not test_path.exists():
        raise FileNotFoundError(
            f"No input file provided and test-set fallback is unavailable at {test_path}"
        )

    df = pd.read_csv(test_path, header=None)
    start_index = sample_index or 0
    end_index = start_index + max(1, session_length)
    selection = df.iloc[start_index:end_index]
    signals = selection.iloc[:, :-1].values.astype(np.float32)
    labels = selection.iloc[:, -1].astype(int).tolist()
    return signals, labels


def classify_beats(model: ECGResNet, beats: np.ndarray, device: torch.device) -> List[dict]:
    tensor = torch.from_numpy(beats).unsqueeze(1).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()

    results = []
    for index, probs in enumerate(probabilities):
        class_id = int(np.argmax(probs))
        results.append(
            {
                "beat_index": index,
                "class_id": class_id,
                "class_name": CLASS_MAP[class_id].split()[0],
                "class_description": CLASS_MAP[class_id],
                "confidence": float(probs[class_id]),
                "all_probabilities": {
                    CLASS_MAP[idx].split()[0]: float(prob)
                    for idx, prob in enumerate(probs)
                },
                "is_abnormal": class_id in {1, 2, 3},
                "alert": class_id in {1, 2, 3},
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="FedHealth local inference")
    parser.add_argument("--mode", choices=["beat", "session"], default="beat")
    parser.add_argument("--input-file", type=str, default=None, help="Path to .npy or .csv beats file")
    parser.add_argument("--model-path", type=str, default=None, help="Optional explicit model path")
    parser.add_argument("--run-dir", type=str, default=None, help="Run directory to resolve the active model from")
    parser.add_argument("--sample-index", type=int, default=None, help="Fallback test-set start index")
    parser.add_argument("--session-length", type=int, default=10, help="Number of beats to evaluate in session mode")
    parser.add_argument("--patient-id", type=str, default="patient_local")
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--preset", type=str, default=None)
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--json-output", action="store_true", help="Print JSON result payload")
    args = parser.parse_args()

    cfg = load_config(args.config, profile=args.profile, preset=args.preset)
    model_cfg = cfg.get("model", {})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_path = resolve_model_path(cfg, args.run_dir, args.model_path)
    model = load_model(model_path, model_cfg, device)
    beats, labels = load_input_beats(cfg, args.input_file, args.sample_index, args.session_length)
    results = classify_beats(model, beats, device)

    alert_manager = AlertManager(alert_log_path=resolve_run_context(cfg, args.run_dir, allow_legacy=True).alerts_path)

    if args.mode == "beat":
        result = results[0]
        true_label = labels[0] if labels and labels[0] is not None else None
        payload = {
            "mode": "beat",
            "patient_id": args.patient_id,
            "model_path": str(model_path),
            "prediction": result,
            "actual_label": CLASS_MAP.get(true_label) if true_label is not None else None,
        }
    else:
        session_results = results[: args.session_length]
        for result in session_results:
            alert_manager.process_classification(result, patient_id=args.patient_id)
        summary = alert_manager.get_patient_summary(args.patient_id)
        summary["arrhythmia_detected"] = summary["abnormal_beats"] > 0
        summary["severity"] = summary["status"]
        payload = {
            "mode": "session",
            "patient_id": args.patient_id,
            "model_path": str(model_path),
            "num_beats": len(session_results),
            "session_summary": summary,
            "predictions": session_results,
            "actual_labels": [CLASS_MAP.get(label) if label is not None else None for label in labels[: len(session_results)]],
        }

    if args.json_output:
        print(json.dumps(payload, indent=2))
        return

    print("\nFedHealth Local Inference")
    print(f"Mode: {payload['mode']}")
    print(f"Patient: {args.patient_id}")
    print(f"Model: {model_path}")
    if args.mode == "beat":
        prediction = payload["prediction"]
        print(f"Predicted Arrhythmia: {prediction['class_description']}")
        print(f"Confidence: {prediction['confidence']:.2%}")
        if payload["actual_label"]:
            print(f"Actual Label: {payload['actual_label']}")
    else:
        summary = payload["session_summary"]
        print(f"Beats analysed: {payload['num_beats']}")
        print(f"Status: {summary['status']}")
        print(f"Abnormal beats: {summary['abnormal_beats']} / {summary['beats_seen']}")
        print(f"Dominant abnormal class: {summary['dominant_abnormal_class']}")
        print(f"Max confidence: {summary['max_confidence']:.2%}")
        print("\nPer-beat predictions:")
        for result in payload["predictions"]:
            print(
                f"  Beat {result['beat_index']:02d} - "
                f"{result['class_description']} ({result['confidence']:.2%})"
            )


if __name__ == "__main__":
    main()
