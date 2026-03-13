"""
train_hybrid.py
Hybrid pipeline: Mel-Spectrogram CNN embeddings + handcrafted acoustic features.

Usage:
    python train_hybrid.py --data_dir /path/to/CREMA-D [--augment] [--epochs 20]
"""

import os
import sys
import argparse
import numpy as np
import joblib
from tqdm import tqdm

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(__file__))
from data_loader import load_dataset, CONFIDENCE_LABELS
from feature_extractor import extract_features_vector, _build_names
from spectrogram_cnn import compute_mel_spectrogram, train_cnn, extract_cnn_embeddings
from augmentation import augment_dataset

import librosa

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODELS_DIR, exist_ok=True)

SR = 22050


def load_audio_safe(path):
    audio, _ = librosa.load(path, sr=SR, mono=True)
    audio = librosa.util.normalize(audio)
    audio, _ = librosa.effects.trim(audio)
    return audio


def build_arrays(audios_and_sr, labels):
    """
    Extract handcrafted features AND spectrograms from a list of (audio, sr) tuples.
    Skips failed samples consistently across both arrays.
    """
    X_hand, X_spec, y_out = [], [], []

    for (audio, sr), label in tqdm(
        zip(audios_and_sr, labels),
        total=len(labels),
        desc="Extracting features + spectrograms",
    ):
        try:
            # Save temp file for feature_extractor (which expects a path)
            import tempfile, soundfile as sf
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                sf.write(tmp.name, audio, sr)
                vec = extract_features_vector(tmp.name)
            os.unlink(tmp.name)

            spec = compute_mel_spectrogram(audio, sr)
            X_hand.append(vec)
            X_spec.append(spec)
            y_out.append(label)
        except Exception as e:
            pass  # skip bad samples silently

    return np.array(X_hand), np.array(X_spec), np.array(y_out)


def train(data_dir: str, augment: bool = False, epochs: int = 20):
    print(f"\n{'='*60}")
    print(" Hybrid CNN + Feature Pipeline — Training")
    print(f"{'='*60}")

    # 1. Load file paths and labels
    print("\n[1/7] Loading dataset …")
    file_paths, labels = load_dataset(data_dir)

    # 2. Optional augmentation
    if augment:
        print("\n[2/7] Augmenting dataset …")
        audios_and_sr, labels = augment_dataset(file_paths, labels, num_augments_per_sample=1)
    else:
        print("\n[2/7] Loading audio (no augmentation) …")
        audios_and_sr = []
        for fp in tqdm(file_paths, desc="Loading audio"):
            try:
                audios_and_sr.append((load_audio_safe(fp), SR))
            except Exception:
                audios_and_sr.append((np.zeros(SR * 3), SR))

    # 3. Extract features & spectrograms
    print("\n[3/7] Extracting handcrafted features and Mel spectrograms …")
    X_hand, X_spec, y = build_arrays(audios_and_sr, labels)
    print(f"  Handcrafted: {X_hand.shape} | Spectrograms: {X_spec.shape}")

    # 4. Train/test split (stratified)
    print("\n[4/7] Splitting (80/20 stratified) …")
    idx = np.arange(len(y))
    idx_train, idx_test = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)

    X_hand_train, X_hand_test = X_hand[idx_train], X_hand[idx_test]
    X_spec_train, X_spec_test = X_spec[idx_train], X_spec[idx_test]
    y_train, y_test = y[idx_train], y[idx_test]

    # 5. Train CNN on spectrograms
    print(f"\n[5/7] Training CNN for {epochs} epochs …")
    cnn_model = train_cnn(X_spec_train, y_train, epochs=epochs, batch_size=32)

    # Extract CNN embeddings
    print("  Extracting CNN embeddings …")
    emb_train = extract_cnn_embeddings(X_spec_train, cnn_model)
    emb_test = extract_cnn_embeddings(X_spec_test, cnn_model)
    print(f"  Embedding shape: {emb_train.shape}")

    # 6. Combine handcrafted + CNN embeddings
    print("\n[6/7] Combining feature vectors …")
    X_hybrid_train = np.concatenate([X_hand_train, emb_train], axis=1)
    X_hybrid_test = np.concatenate([X_hand_test, emb_test], axis=1)
    print(f"  Hybrid feature dim: {X_hybrid_train.shape[1]}")

    # Scale
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_hybrid_train)
    X_te_sc = scaler.transform(X_hybrid_test)

    # 7. Train final classifier
    print("\n[7/7] Training final RandomForest classifier …")
    clf = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)
    clf.fit(X_tr_sc, y_train)

    y_pred = clf.predict(X_te_sc)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n{'='*60}")
    print(f" ✅ Accuracy: {acc:.4f} ({acc*100:.1f}%)")
    print(f"{'='*60}")
    target_names = [CONFIDENCE_LABELS[i] for i in sorted(CONFIDENCE_LABELS)]
    print(classification_report(y_test, y_pred, target_names=target_names))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Save artefacts
    import torch
    torch.save(cnn_model.state_dict(), os.path.join(MODELS_DIR, "cnn_model.pt"))
    joblib.dump(clf, os.path.join(MODELS_DIR, "hybrid_classifier.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "hybrid_scaler.pkl"))
    joblib.dump(
        {"spec_min": X_spec.min(), "spec_max": X_spec.max()},
        os.path.join(MODELS_DIR, "spec_stats.pkl"),
    )

    print(f"\nSaved to {MODELS_DIR}/")
    print("  cnn_model.pt | hybrid_classifier.pkl | hybrid_scaler.pkl | spec_stats.pkl")

    return clf, cnn_model, scaler


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--augment", action="store_true", help="Apply data augmentation")
    parser.add_argument("--epochs", type=int, default=20, help="CNN training epochs")
    args = parser.parse_args()
    train(args.data_dir, augment=args.augment, epochs=args.epochs)