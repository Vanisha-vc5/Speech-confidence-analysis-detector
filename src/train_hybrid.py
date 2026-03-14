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

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, matthews_corrcoef, cohen_kappa_score,
)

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

    # ── CHECKPOINT: save hybrid arrays now — the 2-3 hour work is done ───────
    # Next time run:  python train_hybrid.py --resume
    # to skip straight to classifier comparison without re-extracting anything.
    checkpoint_path = os.path.join(MODELS_DIR, "checkpoint_arrays.npz")
    print(f"\n  💾 Saving checkpoint → {checkpoint_path}")
    np.savez_compressed(
        checkpoint_path,
        X_tr_sc=X_tr_sc,
        X_te_sc=X_te_sc,
        y_train=y_train,
        y_test=y_test,
    )

    # Save CNN + scaler now so --resume can reload them
    import torch
    torch.save(cnn_model.state_dict(), os.path.join(MODELS_DIR, "cnn_model.pt"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "hybrid_scaler.pkl"))
    joblib.dump(
        {"spec_min": X_spec.min(), "spec_max": X_spec.max()},
        os.path.join(MODELS_DIR, "spec_stats.pkl"),
    )

    # 7. Train & compare all classifiers
    print("\n[7/7] Training and comparing classifiers …")
    best_clf = _compare_classifiers(X_tr_sc, X_te_sc, y_train, y_test)

    joblib.dump(best_clf, os.path.join(MODELS_DIR, "hybrid_classifier.pkl"))
    print(f"\nAll artefacts saved to {MODELS_DIR}/")
    print("  cnn_model.pt | hybrid_classifier.pkl | hybrid_scaler.pkl")
    print("  spec_stats.pkl | checkpoint_arrays.npz")

    return best_clf, cnn_model, scaler


# ── Model comparison helper ───────────────────────────────────────────────────

def _compare_classifiers(X_tr_sc, X_te_sc, y_train, y_test):
    """
    Train RandomForest, ExtraTrees, XGBoost, LightGBM, and SVM on the same
    scaled hybrid feature matrix. Print full metrics for every model.
    Save the winner as hybrid_classifier.pkl.
    """
    TARGET_NAMES = [CONFIDENCE_LABELS[i] for i in sorted(CONFIDENCE_LABELS)]

    classifiers = {}

    # ── Random Forest (keep original params) ─────────────────────────────────
    print("\n  ── Random Forest (n=300, max_depth=15) ──")
    rf = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)
    classifiers["RandomForest"] = rf

    # ── Extra Trees ───────────────────────────────────────────────────────────
    print("  ── Extra Trees (n=300, max_depth=15) ──")
    et = ExtraTreesClassifier(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)
    classifiers["ExtraTrees"] = et

    # ── XGBoost ───────────────────────────────────────────────────────────────
    try:
        from xgboost import XGBClassifier
        classifiers["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="mlogloss", random_state=42, n_jobs=-1, verbosity=0,
        )
    except ImportError:
        print("  ⚠  XGBoost not installed — skipping (pip install xgboost)")

    # ── LightGBM ──────────────────────────────────────────────────────────────
    try:
        from lightgbm import LGBMClassifier
        classifiers["LightGBM"] = LGBMClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, n_jobs=-1, verbosity=-1,
        )
    except ImportError:
        print("  ⚠  LightGBM not installed — skipping (pip install lightgbm)")

    # ── SVM (RBF kernel) ──────────────────────────────────────────────────────
    print("  ── SVM (RBF, C=10) ──")
    classifiers["SVM"] = SVC(C=10, kernel="rbf", probability=True, random_state=42)

    # ── Train + evaluate each ─────────────────────────────────────────────────
    results = {}  # name → (clf, acc)
    y_bin = label_binarize(y_test, classes=[0, 1, 2])

    for name, clf in classifiers.items():
        print(f"\n{'='*60}")
        print(f"  {name}")
        print(f"{'='*60}")
        clf.fit(X_tr_sc, y_train)
        y_pred  = clf.predict(X_te_sc)
        y_proba = clf.predict_proba(X_te_sc)

        acc   = accuracy_score(y_test, y_pred)
        mcc   = matthews_corrcoef(y_test, y_pred)
        kappa = cohen_kappa_score(y_test, y_pred)
        try:
            auc = roc_auc_score(y_bin, y_proba, multi_class="ovr", average="macro")
        except Exception:
            auc = float("nan")

        print(f"  Accuracy      : {acc:.4f}  ({acc*100:.2f}%)")
        print(f"  ROC-AUC (OvR) : {auc:.4f}")
        print(f"  MCC           : {mcc:.4f}")
        print(f"  Cohen Kappa   : {kappa:.4f}")
        print()
        print(classification_report(y_test, y_pred, target_names=TARGET_NAMES, digits=4))

        cm = confusion_matrix(y_test, y_pred)
        print("  Confusion Matrix (rows=True, cols=Predicted):")
        header = "  " + "".join(f"{n:>10}" for n in TARGET_NAMES)
        print(header)
        for i, row in enumerate(cm):
            print(f"  {TARGET_NAMES[i]:<8}" + "".join(f"{v:>10}" for v in row))

        # Feature importance for tree models
        if hasattr(clf, "feature_importances_"):
            importances = clf.feature_importances_
            top_idx = np.argsort(importances)[::-1][:10]
            print(f"\n  Top-10 Feature Importances:")
            for rank, idx in enumerate(top_idx, 1):
                print(f"    {rank:2d}. feature_{idx:<4d}  {importances[idx]:.5f}")

        results[name] = (clf, acc)

    # ── Summary table ─────────────────────────────────────────────────────────
    ranked = sorted(results.items(), key=lambda kv: kv[1][1], reverse=True)

    print(f"\n{'='*60}")
    print("  FINAL MODEL COMPARISON")
    print(f"{'='*60}")
    print(f"  {'Rank':<6}  {'Model':<18}  {'Accuracy':>10}")
    print(f"  {'─'*6}  {'─'*18}  {'─'*10}")
    for rank, (name, (clf, acc)) in enumerate(ranked, 1):
        tag = " ← BEST" if rank == 1 else ""
        print(f"  {rank:<6}  {name:<18}  {acc*100:>9.2f}%{tag}")

    best_name, (best_clf, best_acc) = ranked[0]
    print(f"\n  Winner: {best_name}  ({best_acc*100:.2f}%)")
    print(f"  Saved as hybrid_classifier.pkl")

    return best_clf


# ── Resume from checkpoint ────────────────────────────────────────────────────

def resume():
    """Load checkpoint_arrays.npz and re-run only the classifier comparison."""
    checkpoint_path = os.path.join(MODELS_DIR, "checkpoint_arrays.npz")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"No checkpoint found at {checkpoint_path}.\n"
            "Run the full pipeline first (without --resume)."
        )
    print(f"\n[RESUME] Loading checkpoint from {checkpoint_path} …")
    ck = np.load(checkpoint_path)
    X_tr_sc = ck["X_tr_sc"]
    X_te_sc = ck["X_te_sc"]
    y_train = ck["y_train"]
    y_test  = ck["y_test"]
    print(f"  Train: {X_tr_sc.shape} | Test: {X_te_sc.shape}")

    best_clf = _compare_classifiers(X_tr_sc, X_te_sc, y_train, y_test)
    joblib.dump(best_clf, os.path.join(MODELS_DIR, "hybrid_classifier.pkl"))
    print(f"\nSaved hybrid_classifier.pkl → {MODELS_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--augment", action="store_true", help="Apply data augmentation")
    parser.add_argument("--epochs", type=int, default=20, help="CNN training epochs")
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip extraction + CNN, load checkpoint and re-run classifiers only"
    )
    args = parser.parse_args()

    if args.resume:
        resume()
    else:
        if not args.data_dir:
            parser.error("--data_dir is required unless --resume is used")
        train(args.data_dir, augment=args.augment, epochs=args.epochs)