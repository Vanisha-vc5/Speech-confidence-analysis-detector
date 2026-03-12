"""
data_loader.py
Loads CREMA-D dataset, maps emotions to confidence labels.
"""

import os
import glob
from pathlib import Path
from typing import List, Tuple


# Emotion → Confidence mapping
EMOTION_TO_CONFIDENCE = {
    "ANG": 2,  # High
    "HAP": 2,  # High
    "NEU": 1,  # Medium
    "SAD": 0,  # Low
    "FEA": 0,  # Low
    "DIS": 0,  # Low
}

CONFIDENCE_LABELS = {0: "Low", 1: "Medium", 2: "High"}


def parse_emotion_from_filename(filename: str) -> str:
    """
    Extract emotion code from CREMA-D filename format:
    ActorID_Sentence_Emotion_Intensity.wav
    """
    stem = Path(filename).stem
    parts = stem.split("_")
    if len(parts) < 3:
        raise ValueError(f"Unexpected filename format: {filename}")
    return parts[2].upper()


def load_dataset(data_dir: str) -> Tuple[List[str], List[int]]:
    """
    Traverse CREMA-D AudioWAV directory and return (file_paths, labels).

    Args:
        data_dir: Path to CREMA-D root or AudioWAV directory.

    Returns:
        file_paths: List of .wav file paths.
        labels: List of integer confidence labels (0=Low, 1=Medium, 2=High).
    """
    # Accept either root dir or AudioWAV subdir
    audio_dir = os.path.join(data_dir, "AudioWAV")
    if not os.path.isdir(audio_dir):
        audio_dir = data_dir

    wav_files = sorted(glob.glob(os.path.join(audio_dir, "*.wav")))

    if not wav_files:
        raise FileNotFoundError(f"No .wav files found in: {audio_dir}")

    file_paths, labels = [], []
    skipped = 0

    for fpath in wav_files:
        try:
            emotion = parse_emotion_from_filename(fpath)
            label = EMOTION_TO_CONFIDENCE.get(emotion)
            if label is None:
                skipped += 1
                continue
            file_paths.append(fpath)
            labels.append(label)
        except ValueError:
            skipped += 1

    print(f"Loaded {len(file_paths)} files | Skipped {skipped} files")
    return file_paths, labels


if __name__ == "__main__":
    import sys
    data_path = sys.argv[1] if len(sys.argv) > 1 else "data/crema_d"
    fps, lbls = load_dataset(data_path)
    from collections import Counter
    print("Label distribution:", Counter(lbls))
