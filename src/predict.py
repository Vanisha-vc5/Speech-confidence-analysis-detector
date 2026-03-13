"""
predict.py
Prediction pipeline supporting both:
  - Baseline model (handcrafted features only)
  - Hybrid model   (CNN embeddings + handcrafted features)

Usage:
    python predict.py --audio path/to/file.wav
    python predict.py --audio path/to/file.wav --hybrid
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


# ── Model loaders ─────────────────────────────────────────────────────────────

def load_baseline():
    model = joblib.load(os.path.join(MODELS_DIR, "confidence_model.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    return model, scaler


def load_hybrid():
    import torch
    from spectrogram_cnn import build_cnn
    cnn = build_cnn()
    cnn.load_state_dict(
        torch.load(os.path.join(MODELS_DIR, "cnn_model.pt"), map_location="cpu")
    )
    cnn.eval()
    clf = joblib.load(os.path.join(MODELS_DIR, "hybrid_classifier.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "hybrid_scaler.pkl"))
    spec_stats = joblib.load(os.path.join(MODELS_DIR, "spec_stats.pkl"))
    return cnn, clf, scaler, spec_stats


# ── Core prediction ───────────────────────────────────────────────────────────

def predict(audio_path: str, use_hybrid: bool = False, verbose: bool = True) -> dict:
    """
    Run the full prediction pipeline on a single audio file.

    Args:
        audio_path: Path to .wav file.
        use_hybrid: If True, uses CNN + handcrafted hybrid model.
        verbose: Print formatted results to stdout.

    Returns:
        Dictionary with confidence level, score, and speech statistics.
    """
    audio, sr = load_audio(audio_path)
    vector, names = extract_features(audio_path)
    X_hand = np.array(vector).reshape(1, -1)

    if use_hybrid:
        from spectrogram_cnn import compute_mel_spectrogram, extract_cnn_embeddings
        cnn, clf, scaler, spec_stats = load_hybrid()

        spec = compute_mel_spectrogram(audio, sr)
        spec_norm = (spec - spec_stats["spec_min"]) / (
            spec_stats["spec_max"] - spec_stats["spec_min"] + 1e-8
        )
        emb = extract_cnn_embeddings(spec_norm[None], cnn)  # (1, 64)
        X = np.concatenate([X_hand, emb], axis=1)
        X_scaled = scaler.transform(X)
        label_int = clf.predict(X_scaled)[0]
        proba = clf.predict_proba(X_scaled)[0]
    else:
        model, scaler = load_baseline()
        X_scaled = scaler.transform(X_hand)
        label_int = model.predict(X_scaled)[0]
        proba = model.predict_proba(X_scaled)[0]

    confidence_level = CONFIDENCE_LABELS[label_int]
    confidence_score = proba[label_int]

    # Readable stats
    pause_feats = detect_pauses(audio, sr)
    stutter_feats = detect_stutter_features(audio, sr)
    feat_dict = dict(zip(names, vector))
    speech_rate = feat_dict.get("speech_rate", 0.0)
    volume_mean = feat_dict.get("volume_mean", 0.0)
    volume_label = (
        "High" if volume_mean > 0.1 else ("Moderate" if volume_mean > 0.04 else "Low")
    )

    result = {
        "model": "hybrid" if use_hybrid else "baseline",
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
        "volume": {"mean_rms": round(volume_mean, 4), "label": volume_label},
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


def _print_result(r: dict):
    print("\n" + "=" * 50)
    print(f"  Model            : {r['model']}")
    print(f"  Confidence Level : {r['confidence_level']}")
    print(f"  Confidence Score : {r['confidence_score']:.2f}")
    print(f"  Probabilities    : {r['label_probabilities']}")
    print("-" * 50)
    pa = r["pause_analysis"]
    print(f"  Pause Count      : {pa['pause_count']}")
    print(f"  Avg Pause Dur    : {pa['avg_pause_duration_sec']} sec")
    print(f"  Pause Ratio      : {pa['pause_ratio']}")
    vol = r["volume"]
    print(f"  Speaking Volume  : {vol['label']} (RMS {vol['mean_rms']})")
    sa = r["stutter_analysis"]
    print(f"  Stutter Count    : {sa['stutter_count']}")
    print(f"  Short Pauses     : {sa['short_pause_count']}")
    print(f"  Speech Rate      : {r['speech_rate_syllables_per_sec']} syl/sec")
    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict confidence from audio")
    parser.add_argument("--audio", required=True, help="Path to .wav file")
    parser.add_argument(
        "--hybrid", action="store_true", help="Use CNN hybrid model (requires train_hybrid.py)"
    )
    args = parser.parse_args()
    predict(args.audio, use_hybrid=args.hybrid)