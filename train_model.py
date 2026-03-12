"""
train_model.py
Trains a RandomForest classifier on CREMA-D extracted features.

Usage:
    python train_model.py --data_dir /path/to/CREMA-D
"""

import os
import sys
import argparse
import numpy as np
import joblib
from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# Allow imports from src/
sys.path.insert(0, os.path.dirname(__file__))
from data_loader import load_dataset, CONFIDENCE_LABELS
from feature_extractor import extract_features_vector, _build_names


MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def build_feature_matrix(file_paths, labels):
    """Extract features for all files, skipping any that fail."""
    X, y = [], []
    for fpath, label in tqdm(
        zip(file_paths, labels), total=len(file_paths), desc="Extracting features"
    ):
        try:
            vec = extract_features_vector(fpath)
            X.append(vec)
            y.append(label)
        except Exception as e:
            print(f"  ⚠ Skipped {os.path.basename(fpath)}: {e}")
    return np.array(X), np.array(y)


def train(data_dir: str):
    print(f"\n{'='*60}")
    print(" Speech Confidence Analysis — Training Pipeline")
    print(f"{'='*60}")

    # 1. Load dataset
    print("\n[1/5] Loading dataset …")
    file_paths, labels = load_dataset(data_dir)

    # 2. Feature extraction
    print("\n[2/5] Extracting features …")
    X, y = build_feature_matrix(file_paths, labels)
    print(f"  Feature matrix: {X.shape[0]} samples × {X.shape[1]} features")

    # 3. Train/test split
    print("\n[3/5] Splitting dataset (80/20) …")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 4. Feature scaling
    print("\n[4/5] Scaling features …")
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    # 5. Train model
    print("\n[5/5] Training RandomForest …")
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train_sc, y_train)

    # Evaluate
    y_pred = model.predict(X_test_sc)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n{'='*60}")
    print(f" Accuracy: {acc:.4f} ({acc*100:.1f}%)")
    print(f"{'='*60}")
    print("\nClassification Report:")
    target_names = [CONFIDENCE_LABELS[i] for i in sorted(CONFIDENCE_LABELS)]
    print(classification_report(y_test, y_pred, target_names=target_names))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Save artefacts
    model_path = os.path.join(MODELS_DIR, "confidence_model.pkl")
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    names_path = os.path.join(MODELS_DIR, "feature_names.pkl")

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    joblib.dump(_build_names(), names_path)

    print(f"\nModel saved  → {model_path}")
    print(f"Scaler saved → {scaler_path}")
    return model, scaler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train speech confidence model")
    parser.add_argument(
        "--data_dir",
        required=True,
        help="Path to CREMA-D root directory (must contain AudioWAV/)",
    )
    args = parser.parse_args()
    train(args.data_dir)
