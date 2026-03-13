"""
augmentation.py
Audio data augmentation for CREMA-D training.
"""

import numpy as np
import librosa
from typing import Tuple


def time_stretch(audio: np.ndarray, rate: float | None = None) -> np.ndarray:
    """Stretch or compress audio in time without changing pitch."""
    if rate is None:
        rate = np.random.uniform(0.85, 1.15)
    return librosa.effects.time_stretch(y=audio, rate=rate)


def pitch_shift(audio: np.ndarray, sr: int, n_steps: float | None = None) -> np.ndarray:
    """Shift pitch by n semitones."""
    if n_steps is None:
        n_steps = np.random.uniform(-2.0, 2.0)
    return librosa.effects.pitch_shift(y=audio, sr=sr, n_steps=n_steps)


def add_background_noise(audio: np.ndarray, snr_db: float | None = None) -> np.ndarray:
    """Add Gaussian white noise at a given SNR (dB)."""
    if snr_db is None:
        snr_db = np.random.uniform(15.0, 30.0)
    signal_power = np.mean(audio ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.normal(0, np.sqrt(noise_power), len(audio))
    return (audio + noise).astype(np.float32)


def random_volume_scale(audio: np.ndarray) -> np.ndarray:
    """Randomly scale volume by ±20%."""
    scale = np.random.uniform(0.8, 1.2)
    return (audio * scale).astype(np.float32)


AUGMENTERS = [time_stretch, pitch_shift, add_background_noise, random_volume_scale]


def augment_sample(
    audio: np.ndarray, sr: int, num_augments: int = 1
) -> list[np.ndarray]:
    """
    Generate `num_augments` augmented copies of `audio`.
    Randomly applies 1–2 augmentation strategies per copy.
    """
    augmented = []
    for _ in range(num_augments):
        aug = audio.copy()
        chosen = np.random.choice(len(AUGMENTERS), size=np.random.randint(1, 3), replace=False)
        for idx in chosen:
            fn = AUGMENTERS[idx]
            try:
                if fn.__name__ == "pitch_shift":
                    aug = fn(aug, sr)
                elif fn.__name__ == "time_stretch":
                    aug = fn(aug)
                    # Re-pad/trim to original length
                    if len(aug) > len(audio):
                        aug = aug[:len(audio)]
                    elif len(aug) < len(audio):
                        aug = np.pad(aug, (0, len(audio) - len(aug)))
                else:
                    aug = fn(aug)
            except Exception:
                pass  # Skip failed augmentation silently
        augmented.append(aug.astype(np.float32))
    return augmented


def augment_dataset(
    file_paths: list,
    labels: list,
    sr: int = 22050,
    num_augments_per_sample: int = 1,
) -> Tuple[list, list]:
    """
    Augment an entire dataset in memory.
    Returns extended (file_paths_or_arrays, labels) where augmented
    samples are stored as numpy arrays rather than file paths.

    Returns:
        (audios, labels) where each entry in audios is a (np.ndarray, sr) tuple.
    """
    from tqdm import tqdm
    import librosa as _librosa

    print(f"Augmenting {len(file_paths)} samples (×{num_augments_per_sample + 1} total) …")
    all_audios, all_labels = [], []

    for fpath, label in tqdm(zip(file_paths, labels), total=len(file_paths)):
        try:
            audio, _ = _librosa.load(fpath, sr=sr, mono=True)
            audio = _librosa.util.normalize(audio)
            audio, _ = _librosa.effects.trim(audio)
            all_audios.append((audio, sr))
            all_labels.append(label)

            for aug in augment_sample(audio, sr, num_augments_per_sample):
                all_audios.append((aug, sr))
                all_labels.append(label)
        except Exception as e:
            print(f"  ⚠ Skipped {fpath}: {e}")

    print(f"  Dataset size: {len(file_paths)} → {len(all_audios)} samples")
    return all_audios, all_labels