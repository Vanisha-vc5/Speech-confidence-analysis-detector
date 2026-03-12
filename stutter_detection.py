"""
stutter_detection.py
Approximates stutter-related features from audio using onset analysis.
"""

import numpy as np
import librosa
from typing import Dict


def detect_stutter_features(
    audio: np.ndarray,
    sr: int,
    window_sec: float = 0.5,
    short_pause_threshold: float = 0.2,
    burst_threshold: int = 3,
) -> Dict[str, float]:
    """
    Approximate stutter indicators from audio signal.

    Strategy:
      1. Detect onsets (sound bursts).
      2. Count short pauses (< short_pause_threshold seconds).
      3. Detect repeated onset bursts within short windows.

    Args:
        audio: Normalized mono audio array.
        sr: Sample rate.
        window_sec: Window size to check for onset bursts.
        short_pause_threshold: Max duration (sec) to classify a pause as short.
        burst_threshold: Min onsets in window to count as a burst.

    Returns:
        Dict with stutter-related features.
    """
    duration = len(audio) / sr

    # --- Onset detection ---
    onset_frames = librosa.onset.onset_detect(
        y=audio, sr=sr, units="time", backtrack=True
    )

    if len(onset_frames) == 0:
        return _empty_stutter_features()

    # --- Short pause count ---
    intervals = librosa.effects.split(audio, top_db=30)
    short_pause_count = 0
    for i in range(len(intervals) - 1):
        gap = (intervals[i + 1][0] - intervals[i][1]) / sr
        if 0.05 <= gap < short_pause_threshold:
            short_pause_count += 1

    # --- Onset burst detection (stutter proxy) ---
    stutter_count = 0
    window_start = 0.0

    while window_start < duration:
        window_end = window_start + window_sec
        onsets_in_window = np.sum(
            (onset_frames >= window_start) & (onset_frames < window_end)
        )
        if onsets_in_window >= burst_threshold:
            stutter_count += 1
        window_start += window_sec

    repetition_rate = stutter_count / duration if duration > 0 else 0.0

    return {
        "stutter_count": float(stutter_count),
        "short_pause_count": float(short_pause_count),
        "repetition_rate": float(repetition_rate),
    }


def _empty_stutter_features() -> Dict[str, float]:
    return {
        "stutter_count": 0.0,
        "short_pause_count": 0.0,
        "repetition_rate": 0.0,
    }
