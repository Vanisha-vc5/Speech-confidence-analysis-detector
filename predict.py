"""
predict.py
Prediction pipeline for a single audio file.

Usage:
    python predict.py --audio path/to/file.wav
"""

import os
import sys
import argparse
import numpy as np
import joblib

sys.path.insert(0, os.path.dirname(__file__))
from feature_extractor import load_audio, extract_features
from pause_detection import detect_pauses
from stutter_detection import detect_stutter_features
from data_loader import CONFIDENCE_LABELS

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def load_model_and_scaler():
    model_path = os.path.join(MODELS_DIR, "confidence_model.pkl")
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run train_model.py first."
        )
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


def predict(audio_path: str, verbose: bool = True) -> dict:
    """
    Run full prediction pipeline on a single audio file.

    Returns:
        dict with confidence_level, confidence_score, and speech statistics.
    """
    model, scaler = load_model_and_scaler()

    # Feature extraction
    audio, sr = load_audio(audio_path)
    vector, names = extract_features(audio_path)

    X = np.array(vector).reshape(1, -1)
    X_scaled = scaler.transform(X)

    # Prediction
    label_int = model.predict(X_scaled)[0]
    proba = model.predict_proba(X_scaled)[0]
    confidence_score = proba[label_int]
    confidence_level = CONFIDENCE_LABELS[label_int]

    # Additional readable stats
    pause_feats = detect_pauses(audio, sr)
    stutter_feats = detect_stutter_features(audio, sr)

    feat_dict = dict(zip(names, vector))
    speech_rate = feat_dict.get("speech_rate", 0.0)
    volume_mean = feat_dict.get("volume_mean", 0.0)

    volume_label = (
        "High" if volume_mean > 0.1 else ("Moderate" if volume_mean > 0.04 else "Low")
    )

    result = {
        "confidence_level": confidence_level,
        "confidence_score": round(float(confidence_score), 4),
        "label_probabilities": {
            CONFIDENCE_LABELS[i]: round(float(p), 4) for i, p in enumerate(proba)
        },
        "pause_analysis": {
            "pause_count": int(pause_feats["pause_count"]),
            "avg_pause_duration_sec": round(pause_feats["avg_pause_duration"], 3),
            "max_pause_duration_sec": round(pause_feats["max_pause_duration"], 3),
            "pause_ratio": round(pause_feats["pause_ratio"], 3),
        },
        "volume": {
            "mean_rms": round(volume_mean, 4),
            "label": volume_label,
        },
        "stutter_analysis": {
            "stutter_count": int(stutter_feats["stutter_count"]),
            "short_pause_count": int(stutter_feats["short_pause_count"]),
            "repetition_rate": round(stutter_feats["repetition_rate"], 4),
        },
        "speech_rate_syllables_per_sec": round(speech_rate, 2),
    }

    if verbose:
        _print_result(result)

    return result


def _print_result(result: dict):
    print("\n" + "=" * 50)
    print(f"  Confidence Level : {result['confidence_level']}")
    print(f"  Confidence Score : {result['confidence_score']:.2f}")
    print(f"  Probabilities    : {result['label_probabilities']}")
    print("-" * 50)
    pa = result["pause_analysis"]
    print(f"  Pause Count      : {pa['pause_count']}")
    print(f"  Avg Pause Dur    : {pa['avg_pause_duration_sec']} sec")
    print(f"  Pause Ratio      : {pa['pause_ratio']}")
    vol = result["volume"]
    print(f"  Speaking Volume  : {vol['label']} (RMS {vol['mean_rms']})")
    sa = result["stutter_analysis"]
    print(f"  Stutter Count    : {sa['stutter_count']}")
    print(f"  Short Pauses     : {sa['short_pause_count']}")
    print(f"  Speech Rate      : {result['speech_rate_syllables_per_sec']} syl/sec")
    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict confidence from audio")
    parser.add_argument("--audio", required=True, help="Path to .wav file")
    args = parser.parse_args()
    predict(args.audio)
