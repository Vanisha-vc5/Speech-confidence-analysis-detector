"""
train_hybrid.py
Hybrid pipeline: Mel-Spectrogram CNN embeddings + handcrafted acoustic features.

v3 changes:
  ── GPU ──────────────────────────────────────────────────────────────────────
  CNN now auto-detects CUDA and uses mixed precision + larger batch size.
  Pass --device cpu to force CPU if needed.

  ── CHECKPOINT (saves 2-3 hours on reruns) ───────────────────────────────────
  After CNN training, scaled hybrid arrays are saved to models/checkpoint_arrays.npz.
  Next run use --resume to skip extraction + CNN and jump straight to classifiers.

  ── CLASSIFIERS ──────────────────────────────────────────────────────────────
  Trains 5 models on the same hybrid feature vector:
    1. Random Forest   (original, params unchanged)
    2. Random Forest   (class_weight='balanced' — fixes Medium class imbalance)
    3. Extra Trees
    4. XGBoost
    5. LightGBM
  Prints full metrics for each. Saves the best as hybrid_classifier.pkl.

  ── METRICS ──────────────────────────────────────────────────────────────────
  Per-model: Accuracy, ROC-AUC (macro OvR), MCC, Cohen's Kappa,
             per-class P/R/F1, labelled confusion matrix,
             top-10 feature importances (tree models only).

Usage:
    # First run — full pipeline:
    python train_hybrid.py --data_dir /path/to/CREMA-D --augment --epochs 40

    # Rerun classifiers only (uses saved checkpoint, takes ~5 min):
    python train_hybrid.py --resume

    # Force CPU:
    python train_hybrid.py --data_dir /path/to/CREMA-D --device cpu
"""

import os
import sys
import argparse
import time
import numpy as np
import joblib
from tqdm import tqdm

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    matthews_corrcoef,
    cohen_kappa_score,
)

sys.path.insert(0, os.path.dirname(__file__))
from data_loader import load_dataset, CONFIDENCE_LABELS
from feature_extractor import extract_features_vector, _build_names
from spectrogram_cnn import compute_mel_spectrogram, train_cnn, extract_cnn_embeddings
from augmentation import augment_dataset

import librosa

MODELS_DIR       = os.path.join(os.path.dirname(__file__), "..", "models")
CHECKPOINT_PATH  = os.path.join(MODELS_DIR, "checkpoint_arrays.npz")
os.makedirs(MODELS_DIR, exist_ok=True)

SR           = 22050
TARGET_NAMES = [CONFIDENCE_LABELS[i] for i in sorted(CONFIDENCE_LABELS)]  # Low, Medium, High


# ════════════════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════════════════

def load_audio_safe(path):
    audio, _ = librosa.load(path, sr=SR, mono=True)
    audio = librosa.util.normalize(audio)
    audio, _ = librosa.effects.trim(audio)
    return audio


def build_arrays(audios_and_sr, labels):
    """
    Extract handcrafted features AND spectrograms from pre-loaded audio.
    Skips failed samples consistently so indices always match.
    """
    X_hand, X_spec, y_out = [], [], []
    skipped = 0

    for (audio, sr), label in tqdm(
        zip(audios_and_sr, labels),
        total=len(labels),
        desc="Extracting features + spectrograms",
    ):
        try:
            import tempfile, soundfile as sf
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                sf.write(tmp.name, audio, sr)
                vec = extract_features_vector(tmp.name)
            os.unlink(tmp.name)

            spec = compute_mel_spectrogram(audio, sr)
            X_hand.append(vec)
            X_spec.append(spec)
            y_out.append(label)
        except Exception:
            skipped += 1

    if skipped:
        print(f"  ⚠  Skipped {skipped} samples during extraction")

    return np.array(X_hand), np.array(X_spec), np.array(y_out)


# ════════════════════════════════════════════════════════════════════════════
# Metrics printer
# ════════════════════════════════════════════════════════════════════════════

def print_metrics(name, y_true, y_pred, y_proba, clf=None):
    """Print a full metrics block for one classifier. Returns accuracy."""
    acc   = accuracy_score(y_true, y_pred)
    mcc   = matthews_corrcoef(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    cm    = confusion_matrix(y_true, y_pred)

    y_bin = label_binarize(y_true, classes=[0, 1, 2])
    try:
        auc = roc_auc_score(y_bin, y_proba, multi_class="ovr", average="macro")
    except Exception:
        auc = float("nan")

    print(f"\n{'='*62}")
    print(f"  {name}")
    print(f"{'='*62}")
    print(f"  Accuracy           : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  ROC-AUC (macro OvR): {auc:.4f}")
    print(f"  MCC                : {mcc:.4f}")
    print(f"  Cohen's Kappa      : {kappa:.4f}")
    print()
    print(classification_report(y_true, y_pred, target_names=TARGET_NAMES, digits=4))

    # Labelled confusion matrix
    col_w = 10
    print("  Confusion Matrix  (rows = True label, cols = Predicted)")
    print("  " + "".join(f"{n:>{col_w}}" for n in [""] + TARGET_NAMES))
    for i, row in enumerate(cm):
        print("  " + f"{TARGET_NAMES[i]:<{col_w}}" + "".join(f"{v:>{col_w}}" for v in row))

    # Top-10 feature importances (tree models)
    if clf is not None and hasattr(clf, "feature_importances_"):
        hand_names = _build_names()
        cnn_names  = [f"cnn_emb_{i}" for i in range(64)]
        feat_names = hand_names + cnn_names
        imps       = clf.feature_importances_
        top_idx    = np.argsort(imps)[::-1][:10]
        print(f"\n  Top-10 Feature Importances:")
        print(f"  {'Rank':>5}  {'Feature':<24}  {'Importance':>10}")
        print(f"  {'─'*5}  {'─'*24}  {'─'*10}")
        for rank, idx in enumerate(top_idx, 1):
            fname = feat_names[idx] if idx < len(feat_names) else f"feat_{idx}"
            print(f"  {rank:5d}  {fname:<24}  {imps[idx]:10.5f}")

    return acc


# ════════════════════════════════════════════════════════════════════════════
# Classifier comparison
# ════════════════════════════════════════════════════════════════════════════

def compare_classifiers(X_tr_sc, X_te_sc, y_train, y_test):
    """
    Train all classifiers, print full metrics, return the best one.
    """
    clfs = {}

    # 1. Random Forest — original (keep params identical)
    clfs["RandomForest"] = RandomForestClassifier(
        n_estimators=300, max_depth=15, random_state=42, n_jobs=-1
    )

    # 2. Random Forest balanced — fixes Medium-class under-representation
    #    Your confusion matrix showed Medium recall was lowest (0.77).
    #    class_weight='balanced' upweights the 435 Medium samples
    #    to match the 1525 Low samples automatically.
    clfs["RandomForest_balanced"] = RandomForestClassifier(
        n_estimators=300, max_depth=15, class_weight="balanced",
        random_state=42, n_jobs=-1
    )

    # 3. Extra Trees — faster, more random splits, often rivals RF
    clfs["ExtraTrees"] = ExtraTreesClassifier(
        n_estimators=300, max_depth=15, class_weight="balanced",
        random_state=42, n_jobs=-1
    )

    # 4. XGBoost — tuned for ~106-dim hybrid features + ~12k samples
    try:
        from xgboost import XGBClassifier
        clfs["XGBoost"] = XGBClassifier(
            n_estimators=500,        # more trees than RF because each is shallow
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,      # prevents overfitting on small classes
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
    except ImportError:
        print("  ⚠  XGBoost not installed — skipping  (pip install xgboost)")

    # 5. LightGBM — usually fastest gradient booster, good on tabular
    try:
        from lightgbm import LGBMClassifier
        clfs["LightGBM"] = LGBMClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )
    except ImportError:
        print("  ⚠  LightGBM not installed — skipping  (pip install lightgbm)")

    # ── Train + evaluate ──────────────────────────────────────────────────────
    results = {}   # name → (clf, accuracy)

    for name, clf in clfs.items():
        print(f"\n  Training {name} …", flush=True)
        t0 = time.time()
        clf.fit(X_tr_sc, y_train)
        elapsed = time.time() - t0
        y_pred  = clf.predict(X_te_sc)
        y_proba = clf.predict_proba(X_te_sc)
        print(f"  Fit time: {elapsed:.1f}s")
        acc = print_metrics(name, y_test, y_pred, y_proba, clf)
        results[name] = (clf, acc)

        # Save every model individually so you can reload any of them later
        out_path = os.path.join(MODELS_DIR, f"clf_{name.lower()}.pkl")
        joblib.dump(clf, out_path)
        print(f"  Saved → {out_path}")

    # ── Summary ───────────────────────────────────────────────────────────────
    ranked = sorted(results.items(), key=lambda kv: kv[1][1], reverse=True)

    print(f"\n{'='*62}")
    print("  FINAL COMPARISON SUMMARY")
    print(f"{'='*62}")
    print(f"  {'Rank':<5}  {'Model':<26}  {'Accuracy':>10}")
    print(f"  {'─'*5}  {'─'*26}  {'─'*10}")
    for rank, (name, (_, acc)) in enumerate(ranked, 1):
        tag = "  ← BEST" if rank == 1 else ""
        print(f"  {rank:<5}  {name:<26}  {acc*100:>9.2f}%{tag}")

    best_name, (best_clf, best_acc) = ranked[0]
    print(f"\n  Winner : {best_name}  ({best_acc*100:.2f}%)")
    print(f"  Saved as hybrid_classifier.pkl")

    return best_clf


# ════════════════════════════════════════════════════════════════════════════
# Main training pipeline
# ════════════════════════════════════════════════════════════════════════════

def train(data_dir: str, augment: bool = False, epochs: int = 20, device: str = "auto"):
    t_start = time.time()
    print(f"\n{'='*62}")
    print("  Hybrid CNN + Feature Pipeline — Training")
    print(f"{'='*62}")

    # [1/7] Load dataset
    print("\n[1/7] Loading dataset …")
    file_paths, labels = load_dataset(data_dir)

    # [2/7] Augmentation / loading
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

    # [3/7] Feature extraction
    print("\n[3/7] Extracting handcrafted features and Mel spectrograms …")
    X_hand, X_spec, y = build_arrays(audios_and_sr, labels)
    print(f"  Handcrafted: {X_hand.shape} | Spectrograms: {X_spec.shape}")

    # [4/7] Train / test split
    print("\n[4/7] Splitting (80/20 stratified) …")
    idx = np.arange(len(y))
    idx_train, idx_test = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)
    X_hand_train, X_hand_test = X_hand[idx_train], X_hand[idx_test]
    X_spec_train, X_spec_test = X_spec[idx_train], X_spec[idx_test]
    y_train, y_test           = y[idx_train], y[idx_test]

    # [5/7] CNN training (GPU if available)
    print(f"\n[5/7] Training CNN for {epochs} epochs …")
    cnn_model = train_cnn(
        X_spec_train, y_train,
        epochs=epochs,
        batch_size=None,      # auto: 128 on GPU, 32 on CPU
        device_str=device,
    )

    # Save CNN weights immediately
    import torch
    torch.save(cnn_model.state_dict(), os.path.join(MODELS_DIR, "cnn_model.pt"))
    joblib.dump(
        {"spec_min": float(X_spec.min()), "spec_max": float(X_spec.max())},
        os.path.join(MODELS_DIR, "spec_stats.pkl"),
    )

    # Extract embeddings
    print("  Extracting CNN embeddings …")
    emb_train = extract_cnn_embeddings(X_spec_train, cnn_model)
    emb_test  = extract_cnn_embeddings(X_spec_test,  cnn_model)
    print(f"  Embedding shape: {emb_train.shape}")

    # [6/7] Combine + scale
    print("\n[6/7] Combining feature vectors …")
    X_hybrid_train = np.concatenate([X_hand_train, emb_train], axis=1)
    X_hybrid_test  = np.concatenate([X_hand_test,  emb_test],  axis=1)
    print(f"  Hybrid feature dim: {X_hybrid_train.shape[1]}")

    scaler     = StandardScaler()
    X_tr_sc    = scaler.fit_transform(X_hybrid_train)
    X_te_sc    = scaler.transform(X_hybrid_test)
    joblib.dump(scaler, os.path.join(MODELS_DIR, "hybrid_scaler.pkl"))

    # ── CHECKPOINT ────────────────────────────────────────────────────────────
    # The 2-3 hour extraction + CNN work is done.
    # Save everything so next run can use --resume and go straight to classifiers.
    print(f"\n  💾 Saving checkpoint → {CHECKPOINT_PATH}")
    np.savez_compressed(
        CHECKPOINT_PATH,
        X_tr_sc=X_tr_sc,
        X_te_sc=X_te_sc,
        y_train=y_train,
        y_test=y_test,
    )
    print(f"  Checkpoint saved. Next time use:  python train_hybrid.py --resume")

    # [7/7] Compare classifiers
    print("\n[7/7] Training and comparing classifiers …")
    best_clf = compare_classifiers(X_tr_sc, X_te_sc, y_train, y_test)
    joblib.dump(best_clf, os.path.join(MODELS_DIR, "hybrid_classifier.pkl"))

    elapsed = time.time() - t_start
    print(f"\n  Total wall time: {elapsed/60:.1f} min")
    print(f"\n  Saved to {MODELS_DIR}/")
    print("  cnn_model.pt | hybrid_classifier.pkl | clf_*.pkl")
    print("  hybrid_scaler.pkl | spec_stats.pkl | checkpoint_arrays.npz")

    return best_clf, cnn_model, scaler


# ════════════════════════════════════════════════════════════════════════════
# Resume from checkpoint
# ════════════════════════════════════════════════════════════════════════════

def resume():
    """
    Load checkpoint_arrays.npz and re-run only the classifier comparison.
    Skips all feature extraction and CNN training (~5 min instead of 2-3 hr).
    """
    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"Checkpoint not found at {CHECKPOINT_PATH}.\n"
            "Run the full pipeline first (without --resume)."
        )
    print(f"\n[RESUME] Loading checkpoint from {CHECKPOINT_PATH} …")
    ck      = np.load(CHECKPOINT_PATH)
    X_tr_sc = ck["X_tr_sc"]
    X_te_sc = ck["X_te_sc"]
    y_train = ck["y_train"]
    y_test  = ck["y_test"]
    print(f"  Train: {X_tr_sc.shape} | Test: {X_te_sc.shape}")

    best_clf = compare_classifiers(X_tr_sc, X_te_sc, y_train, y_test)
    joblib.dump(best_clf, os.path.join(MODELS_DIR, "hybrid_classifier.pkl"))
    print(f"\nSaved hybrid_classifier.pkl → {MODELS_DIR}/")


# ════════════════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train hybrid CNN + feature speech confidence model"
    )
    parser.add_argument("--data_dir", default=None,
                        help="Path to CREMA-D root (required unless --resume)")
    parser.add_argument("--augment", action="store_true",
                        help="Apply data augmentation (doubles dataset size)")
    parser.add_argument("--epochs", type=int, default=40,
                        help="CNN training epochs (default: 40 — was 20)")
    parser.add_argument("--device", default="auto",
                        choices=["auto", "cuda", "cpu"],
                        help="Device for CNN training (default: auto)")
    parser.add_argument("--resume", action="store_true",
                        help="Skip extraction + CNN, load checkpoint and rerun classifiers")
    args = parser.parse_args()

    if args.resume:
        resume()
    else:
        if not args.data_dir:
            parser.error("--data_dir is required unless --resume is used")
        train(
            data_dir=args.data_dir,
            augment=args.augment,
            epochs=args.epochs,
            device=args.device,
        )