"""
feature_extractor.py
Extracts all acoustic and speech-analysis features from a .wav file.
"""

import numpy as np
import librosa
from typing import Dict, List

from pause_detection import detect_pauses
from stutter_detection import detect_stutter_features


# ── Constants ────────────────────────────────────────────────────────────────
SR = 22050
N_MFCC = 13


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_audio(file_path: str) -> tuple:
    """Load, normalize, and trim audio."""
    audio, sr = librosa.load(file_path, sr=SR, mono=True)
    audio = librosa.util.normalize(audio)
    audio, _ = librosa.effects.trim(audio)
    return audio, sr


# ── Individual feature groups ─────────────────────────────────────────────────

def extract_mfcc_features(audio: np.ndarray, sr: int) -> Dict[str, float]:
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
    features = {}
    for i in range(N_MFCC):
        features[f"mfcc{i+1}_mean"] = float(mfcc[i].mean())
        features[f"mfcc{i+1}_std"] = float(mfcc[i].std())
    return features  # 26 features


def extract_pitch_features(audio: np.ndarray, sr: int) -> Dict[str, float]:
    pitches, magnitudes = librosa.piptrack(y=audio, sr=sr)
    # Keep only frames with non-zero magnitude
    pitch_vals = pitches[magnitudes > np.median(magnitudes[magnitudes > 0])]
    pitch_vals = pitch_vals[pitch_vals > 0]
    if len(pitch_vals) == 0:
        return {"pitch_mean": 0.0, "pitch_variance": 0.0}
    return {
        "pitch_mean": float(pitch_vals.mean()),
        "pitch_variance": float(pitch_vals.var()),
    }  # 2 features


def extract_volume_features(audio: np.ndarray, sr: int) -> Dict[str, float]:
    rms = librosa.feature.rms(y=audio)[0]
    return {
        "volume_mean": float(rms.mean()),
        "volume_variance": float(rms.var()),
        "volume_max": float(rms.max()),
    }  # 3 features


def extract_zcr_features(audio: np.ndarray, sr: int) -> Dict[str, float]:
    zcr = librosa.feature.zero_crossing_rate(y=audio)[0]
    return {"zcr_mean": float(zcr.mean())}  # 1 feature


def extract_spectral_centroid_features(audio: np.ndarray, sr: int) -> Dict[str, float]:
    sc = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    return {"spectral_centroid_mean": float(sc.mean())}  # 1 feature


def extract_speech_rate(audio: np.ndarray, sr: int) -> Dict[str, float]:
    """Estimate speech rate as onsets per second (syllable proxy)."""
    duration = len(audio) / sr
    if duration == 0:
        return {"speech_rate": 0.0}
    onsets = librosa.onset.onset_detect(y=audio, sr=sr, units="time")
    return {"speech_rate": float(len(onsets) / duration)}  # 1 feature


# ── Master feature extractor ──────────────────────────────────────────────────

def extract_features(file_path: str) -> List[float]:
    """
    Full feature extraction pipeline for a single audio file.

    Returns:
        Flat list of ~38 numeric features.
    """
    audio, sr = load_audio(file_path)

    features: Dict[str, float] = {}
    features.update(extract_mfcc_features(audio, sr))          # 26
    features.update(extract_pitch_features(audio, sr))         # 2
    features.update(extract_volume_features(audio, sr))        # 3
    features.update(extract_zcr_features(audio, sr))           # 1
    features.update(extract_spectral_centroid_features(audio, sr))  # 1
    features.update(detect_pauses(audio, sr))                  # 5
    features.update(extract_speech_rate(audio, sr))            # 1
    features.update(detect_stutter_features(audio, sr))        # 3

    # Return in a deterministic, ordered list
    return list(features.values()), list(features.keys())


def extract_features_vector(file_path: str) -> List[float]:
    """Returns only the numeric vector (no keys)."""
    vector, _ = extract_features(file_path)
    return vector


def get_feature_names() -> List[str]:
    """Return feature names by running extraction on a silent dummy clip."""
    dummy = np.zeros(SR * 2)
    _, names = extract_features.__wrapped__(dummy, SR) if hasattr(extract_features, "__wrapped__") else _build_names()
    return names


def _build_names() -> List[str]:
    names = []
    for i in range(N_MFCC):
        names += [f"mfcc{i+1}_mean", f"mfcc{i+1}_std"]
    names += ["pitch_mean", "pitch_variance"]
    names += ["volume_mean", "volume_variance", "volume_max"]
    names += ["zcr_mean", "spectral_centroid_mean"]
    names += ["pause_count", "avg_pause_duration", "max_pause_duration",
               "total_pause_time", "pause_ratio"]
    names += ["speech_rate"]
    names += ["stutter_count", "short_pause_count", "repetition_rate"]
    return names
