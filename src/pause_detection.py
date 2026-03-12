"""
pause_detection.py
Detects pauses in audio and extracts pause-related features.
"""

import numpy as np
import librosa
from typing import Dict


def detect_pauses(
    audio: np.ndarray,
    sr: int,
    top_db: float = 30.0,
    min_pause_duration: float = 0.1,
) -> Dict[str, float]:
    """
    Detect pauses (silence segments) in an audio signal.

    Args:
        audio: Normalized mono audio array.
        sr: Sample rate.
        top_db: Threshold in dB below peak to consider as silence.
        min_pause_duration: Minimum duration (seconds) to count as a pause.

    Returns:
        Dictionary with pause-related features.
    """
    total_duration = len(audio) / sr

    # Split into non-silent intervals
    intervals = librosa.effects.split(audio, top_db=top_db)

    if len(intervals) == 0:
        return _empty_pause_features()

    # Compute pause segments between speech intervals
    pause_durations = []

    # Silence before first speech segment
    if intervals[0][0] > 0:
        dur = intervals[0][0] / sr
        if dur >= min_pause_duration:
            pause_durations.append(dur)

    # Silences between speech segments
    for i in range(len(intervals) - 1):
        gap_start = intervals[i][1]
        gap_end = intervals[i + 1][0]
        dur = (gap_end - gap_start) / sr
        if dur >= min_pause_duration:
            pause_durations.append(dur)

    # Silence after last speech segment
    if intervals[-1][1] < len(audio):
        dur = (len(audio) - intervals[-1][1]) / sr
        if dur >= min_pause_duration:
            pause_durations.append(dur)

    if not pause_durations:
        return _empty_pause_features()

    pause_durations = np.array(pause_durations)
    total_pause_time = pause_durations.sum()

    return {
        "pause_count": float(len(pause_durations)),
        "avg_pause_duration": float(pause_durations.mean()),
        "max_pause_duration": float(pause_durations.max()),
        "total_pause_time": float(total_pause_time),
        "pause_ratio": float(total_pause_time / total_duration)
        if total_duration > 0
        else 0.0,
    }


def _empty_pause_features() -> Dict[str, float]:
    return {
        "pause_count": 0.0,
        "avg_pause_duration": 0.0,
        "max_pause_duration": 0.0,
        "total_pause_time": 0.0,
        "pause_ratio": 0.0,
    }
