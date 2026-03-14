"""
train_hybrid.py
Hybrid pipeline: Mel-Spectrogram CNN embeddings + handcrafted acoustic features.

Classifiers:
  1. Random Forest   (n=300, max_depth=15)
  2. XGBoost         (GridSearchCV tuned)

Plots saved to models/plots/ after every run:
  01. confusion_matrix_<model>.png      raw + normalised heatmap side by side
  02. roc_curves.png                    per-class ROC, both models overlaid
  03. pr_curves.png                     Precision-Recall curves
  04. accuracy_f1_comparison.png        accuracy + macro-F1 grouped bar chart
  05. feature_importance_<model>.png    top-20 importances per model
  06. feature_correlation.png           Pearson heatmap of top-30 features
  07. class_distribution.png            train vs test class balance
  08. metric_radar.png                  Acc / AUC / MCC / Kappa radar
  09. confidence_distribution.png       predicted probability spread per class
  10. xgb_cv_heatmap.png                XGBoost grid-search CV accuracy heatmap

Usage:
    # Full run (first time):
    python train_hybrid.py --data_dir /path/to/CREMA-D --augment --epochs 40

    # Rerun classifiers + plots only (uses checkpoint, ~5-20 min):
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

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    matthews_corrcoef,
    cohen_kappa_score,
    f1_score,
)

sys.path.insert(0, os.path.dirname(__file__))
from data_loader import load_dataset, CONFIDENCE_LABELS
from feature_extractor import extract_features_vector, _build_names
from spectrogram_cnn import compute_mel_spectrogram, train_cnn, extract_cnn_embeddings
from augmentation import augment_dataset

import librosa
import matplotlib
matplotlib.use("Agg")   # non-interactive — safe on Windows / headless
import matplotlib.pyplot as plt
import seaborn as sns

MODELS_DIR      = os.path.join(os.path.dirname(__file__), "..", "models")
PLOTS_DIR       = os.path.join(MODELS_DIR, "plots")
CHECKPOINT_PATH = os.path.join(MODELS_DIR, "checkpoint_arrays.npz")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR,  exist_ok=True)

SR           = 22050
TARGET_NAMES = [CONFIDENCE_LABELS[i] for i in sorted(CONFIDENCE_LABELS)]  # Low, Medium, High
CLASS_COLORS = {"Low": "#E74C3C", "Medium": "#F39C12", "High": "#2ECC71"}
MODEL_COLORS = {"RandomForest": "#3498DB", "XGBoost": "#E74C3C"}


# ════════════════════════════════════════════════════════════════════════════
# Audio + feature helpers  (unchanged from your working version)
# ════════════════════════════════════════════════════════════════════════════

def load_audio_safe(path):
    audio, _ = librosa.load(path, sr=SR, mono=True)
    audio = librosa.util.normalize(audio)
    audio, _ = librosa.effects.trim(audio)
    return audio


def build_arrays(audios_and_sr, labels):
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
        print(f"  WARNING  Skipped {skipped} samples during extraction")
    return np.array(X_hand), np.array(X_spec), np.array(y_out)


# ════════════════════════════════════════════════════════════════════════════
# Metrics printer
# ════════════════════════════════════════════════════════════════════════════

def print_metrics(name, y_true, y_pred, y_proba, clf=None):
    """Print full metrics block. Returns accuracy."""
    acc   = accuracy_score(y_true, y_pred)
    mcc   = matthews_corrcoef(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    cm    = confusion_matrix(y_true, y_pred)
    y_bin = label_binarize(y_true, classes=[0, 1, 2])
    try:
        rauc = roc_auc_score(y_bin, y_proba, multi_class="ovr", average="macro")
    except Exception:
        rauc = float("nan")

    print(f"\n{'='*62}")
    print(f"  {name}")
    print(f"{'='*62}")
    print(f"  Accuracy           : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  ROC-AUC (macro OvR): {rauc:.4f}")
    print(f"  MCC                : {mcc:.4f}")
    print(f"  Cohen's Kappa      : {kappa:.4f}")
    print()
    print(classification_report(y_true, y_pred, target_names=TARGET_NAMES, digits=4))

    col_w = 10
    print("  Confusion Matrix  (rows=True, cols=Predicted)")
    print("  " + "".join(f"{n:>{col_w}}" for n in [""] + TARGET_NAMES))
    for i, row in enumerate(cm):
        print("  " + f"{TARGET_NAMES[i]:<{col_w}}" + "".join(f"{v:>{col_w}}" for v in row))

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
# Plots
# ════════════════════════════════════════════════════════════════════════════

def generate_plots(results, X_tr_sc, y_train, y_test, xgb_cv_results=None):
    """
    results        : dict  name -> (clf, acc, y_pred, y_proba)
    xgb_cv_results : pd.DataFrame from GridSearchCV (for heatmap plot)
    """
    import pandas as pd
    sns.set_theme(style="whitegrid", font_scale=1.1)
    y_bin = label_binarize(y_test, classes=[0, 1, 2])
    saved = []

    def _save(fig, fname):
        path = os.path.join(PLOTS_DIR, fname)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(fname)
        print(f"    {fname}")

    print(f"\n  Saving plots to {PLOTS_DIR}")

    # ── 01. Confusion matrices ────────────────────────────────────────────────
    for name, (clf, acc, y_pred, _) in results.items():
        cm     = confusion_matrix(y_test, y_pred)
        cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, data, fmt, title, cbar_lbl in [
            (axes[0], cm,     "d",   "Raw Counts",     "Count"),
            (axes[1], cm_pct, ".1f", "Normalised (%)", "% of true class"),
        ]:
            sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues",
                        xticklabels=TARGET_NAMES, yticklabels=TARGET_NAMES,
                        linewidths=0.5, ax=ax, cbar_kws={"label": cbar_lbl})
            ax.set_xlabel("Predicted", fontweight="bold")
            ax.set_ylabel("True",      fontweight="bold")
            ax.set_title(title,        fontweight="bold")
        fig.suptitle(f"Confusion Matrix - {name}  (acc={acc*100:.2f}%)",
                     fontsize=13, fontweight="bold")
        fig.tight_layout()
        _save(fig, f"01_confusion_matrix_{name.lower()}.png")

    # ── 02. ROC curves ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ci, class_name in enumerate(TARGET_NAMES):
        ax = axes[ci]
        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random (AUC=0.500)")
        for name, (_, _, _, y_proba) in results.items():
            fpr, tpr, _ = roc_curve(y_bin[:, ci], y_proba[:, ci])
            roc_val     = auc(fpr, tpr)
            ax.plot(fpr, tpr, lw=2.2,
                    color=MODEL_COLORS.get(name, "#888"),
                    label=f"{name}  AUC={roc_val:.3f}")
        ax.fill_between([0, 1], [0, 1], alpha=0.05, color="grey")
        ax.set_title(f"Class: {class_name}", fontweight="bold")
        ax.set_xlabel("False Positive Rate")
        if ci == 0:
            ax.set_ylabel("True Positive Rate")
        ax.legend(fontsize=8.5, loc="lower right")
        ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    fig.suptitle("ROC Curves - One-vs-Rest per Class",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "02_roc_curves.png")

    # ── 03. Precision-Recall curves ───────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ci, class_name in enumerate(TARGET_NAMES):
        ax = axes[ci]
        baseline = float(np.sum(y_test == ci)) / len(y_test)
        ax.axhline(baseline, color="k", linestyle="--", lw=1,
                   alpha=0.5, label=f"No-skill  P={baseline:.2f}")
        for name, (_, _, _, y_proba) in results.items():
            prec, rec, _ = precision_recall_curve(y_bin[:, ci], y_proba[:, ci])
            ap = average_precision_score(y_bin[:, ci], y_proba[:, ci])
            ax.plot(rec, prec, lw=2.2,
                    color=MODEL_COLORS.get(name, "#888"),
                    label=f"{name}  AP={ap:.3f}")
        ax.set_title(f"Class: {class_name}", fontweight="bold")
        ax.set_xlabel("Recall")
        if ci == 0:
            ax.set_ylabel("Precision")
        ax.legend(fontsize=8.5, loc="lower left")
        ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    fig.suptitle("Precision-Recall Curves - One-vs-Rest per Class",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "03_pr_curves.png")

    # ── 04. Accuracy + Macro-F1 grouped bar ───────────────────────────────────
    names_list = list(results.keys())
    accs = [results[n][1] * 100 for n in names_list]
    f1s  = [f1_score(y_test, results[n][2], average="macro") * 100 for n in names_list]
    x    = np.arange(len(names_list))
    w    = 0.35
    fig, ax = plt.subplots(figsize=(7, 5))
    b1 = ax.bar(x - w/2, accs, w, label="Accuracy",
                color=[MODEL_COLORS.get(n, "#888") for n in names_list],
                edgecolor="white", zorder=3)
    b2 = ax.bar(x + w/2, f1s,  w, label="Macro F1",
                color=[MODEL_COLORS.get(n, "#888") for n in names_list],
                edgecolor="white", alpha=0.55, zorder=3)
    ax.bar_label(b1, fmt="%.1f%%", padding=3, fontsize=9, fontweight="bold")
    ax.bar_label(b2, fmt="%.1f%%", padding=3, fontsize=9, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(names_list, fontsize=11)
    ax.set_ylim(max(0, min(accs + f1s) - 10), 100)
    ax.set_ylabel("Score (%)", fontweight="bold")
    ax.set_title("Accuracy vs Macro F1 Comparison", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)
    fig.tight_layout()
    _save(fig, "04_accuracy_f1_comparison.png")

    # ── 05. Feature importance — top-20 per model ─────────────────────────────
    hand_names = _build_names()
    cnn_names  = [f"cnn_emb_{i}" for i in range(64)]
    feat_names = hand_names + cnn_names

    for name, (clf, _, _, _) in results.items():
        if not hasattr(clf, "feature_importances_"):
            continue
        imps      = clf.feature_importances_
        top20_idx = np.argsort(imps)[::-1][:20]
        top20_imp = imps[top20_idx]
        top20_nam = [feat_names[i] if i < len(feat_names) else f"feat_{i}"
                     for i in top20_idx]
        bar_clrs  = [CLASS_COLORS["High"] if "cnn" in n else CLASS_COLORS["Low"]
                     for n in top20_nam]

        fig, ax = plt.subplots(figsize=(9, 7))
        ax.barh(top20_nam[::-1], top20_imp[::-1],
                color=bar_clrs[::-1], edgecolor="white")
        ax.set_xlabel("Feature Importance (Gini)", fontweight="bold")
        ax.set_title(f"Top-20 Feature Importances - {name}", fontweight="bold")
        legend_els = [
            plt.Rectangle((0, 0), 1, 1, fc=CLASS_COLORS["High"], label="CNN embedding"),
            plt.Rectangle((0, 0), 1, 1, fc=CLASS_COLORS["Low"],  label="Handcrafted feature"),
        ]
        ax.legend(handles=legend_els, loc="lower right", fontsize=9)
        ax.xaxis.grid(True, zorder=0); ax.set_axisbelow(True)
        fig.tight_layout()
        _save(fig, f"05_feature_importance_{name.lower()}.png")

    # ── 06. Feature correlation heatmap ───────────────────────────────────────
    n_hand      = min(len(hand_names), X_tr_sc.shape[1])
    X_hand_only = X_tr_sc[:, :n_hand]
    top30_idx   = np.argsort(X_hand_only.var(axis=0))[::-1][:30]
    df_corr     = pd.DataFrame(
        X_hand_only[:, top30_idx],
        columns=[hand_names[i] for i in top30_idx]
    )
    corr = df_corr.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0,
                vmin=-1, vmax=1, annot=False, linewidths=0.3, ax=ax,
                cbar_kws={"shrink": 0.8, "label": "Pearson r"})
    ax.set_title("Feature Correlation - Top-30 Handcrafted Features (lower triangle)",
                 fontweight="bold", pad=12)
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    _save(fig, "06_feature_correlation.png")

    # ── 07. Class distribution — train vs test ────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (split_name, y_split) in zip(axes, [("Train", y_train), ("Test", y_test)]):
        counts = [int(np.sum(y_split == i)) for i in range(3)]
        bars   = ax.bar(TARGET_NAMES, counts,
                        color=[CLASS_COLORS[n] for n in TARGET_NAMES],
                        edgecolor="white", linewidth=0.8, zorder=3)
        ax.bar_label(bars, padding=3, fontsize=11, fontweight="bold")
        total = sum(counts)
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() / 2,
                    f"{count/total*100:.1f}%",
                    ha="center", va="center",
                    fontsize=9, color="white", fontweight="bold")
        ax.set_title(f"{split_name} Set  (n={total})", fontweight="bold")
        ax.set_ylabel("Sample Count")
        ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)
    fig.suptitle("Class Distribution - Train vs Test", fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, "07_class_distribution.png")

    # ── 08. Metric radar chart ─────────────────────────────────────────────────
    metric_labels = ["Accuracy", "ROC-AUC", "MCC (scaled)", "Kappa (scaled)"]
    n_m    = len(metric_labels)
    angles = [n / float(n_m) * 2 * np.pi for n in range(n_m)]
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels, fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=7)
    for name, (_, acc, y_pred, y_proba) in results.items():
        mcc_sc   = (matthews_corrcoef(y_test, y_pred) + 1) / 2
        kappa_sc = (cohen_kappa_score(y_test, y_pred) + 1) / 2
        try:
            rauc = roc_auc_score(
                label_binarize(y_test, classes=[0, 1, 2]),
                y_proba, multi_class="ovr", average="macro"
            )
        except Exception:
            rauc = 0.0
        vals = [acc, rauc, mcc_sc, kappa_sc]
        vals += vals[:1]
        color = MODEL_COLORS.get(name, "#888")
        ax.plot(angles, vals, lw=2.5, color=color, label=name)
        ax.fill(angles, vals, color=color, alpha=0.12)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=10)
    ax.set_title("Metric Radar\n(MCC & Kappa rescaled to [0,1])",
                 fontsize=13, fontweight="bold", pad=20)
    _save(fig, "08_metric_radar.png")

    # ── 09. Predicted probability distributions ────────────────────────────────
    # Shows calibration — good model has tight peaks near 0 and 1
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for row_idx, (name, (_, _, _, y_proba)) in enumerate(results.items()):
        for ci, class_name in enumerate(TARGET_NAMES):
            ax = axes[row_idx][ci]
            mask_correct   = y_test == ci
            mask_incorrect = y_test != ci
            ax.hist(y_proba[mask_correct,   ci], bins=30, alpha=0.75,
                    color=CLASS_COLORS[class_name], label="True class",   density=True)
            ax.hist(y_proba[mask_incorrect, ci], bins=30, alpha=0.45,
                    color="grey",                  label="Other classes", density=True)
            ax.set_title(f"{name}\nP({class_name})", fontsize=9, fontweight="bold")
            ax.set_xlabel("Predicted Probability", fontsize=8)
            if ci == 0:
                ax.set_ylabel("Density")
            ax.legend(fontsize=7)
    fig.suptitle("Predicted Probability Distributions per Class",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save(fig, "09_confidence_distribution.png")

    # ── 10. XGBoost CV heatmap (learning_rate x max_depth) ───────────────────
    if xgb_cv_results is not None:
        try:
            df = xgb_cv_results.copy()
            if "param_learning_rate" in df.columns and "param_max_depth" in df.columns:
                pivot = df.pivot_table(
                    index="param_learning_rate",
                    columns="param_max_depth",
                    values="mean_test_score",
                    aggfunc="max",
                )
                fig, ax = plt.subplots(figsize=(8, 5))
                sns.heatmap(pivot * 100, annot=True, fmt=".2f", cmap="YlGn",
                            ax=ax, cbar_kws={"label": "CV Accuracy (%)"})
                ax.set_xlabel("max_depth", fontweight="bold")
                ax.set_ylabel("learning_rate", fontweight="bold")
                ax.set_title("XGBoost Grid-Search CV Accuracy\n(learning_rate x max_depth, averaged over other params)",
                             fontweight="bold")
                fig.tight_layout()
                _save(fig, "10_xgb_cv_heatmap.png")
        except Exception as e:
            print(f"    XGB heatmap skipped: {e}")

    print(f"\n  {len(saved)} plots saved.")
    return saved


# ════════════════════════════════════════════════════════════════════════════
# Classifiers
# ════════════════════════════════════════════════════════════════════════════

def run_classifiers(X_tr_sc, X_te_sc, y_train, y_test):
    """
    Train RandomForest (fixed) and XGBoost (GridSearchCV tuned).
    Returns:
        results        dict  name -> (clf, acc, y_pred, y_proba)
        xgb_cv_results pd.DataFrame or None
    """
    import pandas as pd
    results        = {}
    xgb_cv_results = None

    # ── Random Forest ─────────────────────────────────────────────────────────
    print("\n  Training RandomForest (n=300, max_depth=15) ...")
    t0     = time.time()
    clf_rf = RandomForestClassifier(
        n_estimators=700, max_depth=10, random_state=42, n_jobs=-1,criterion="gini"
    )
    clf_rf.fit(X_tr_sc, y_train)
    print(f"  Fit time: {time.time()-t0:.1f}s")
    y_pred_rf  = clf_rf.predict(X_te_sc)
    y_proba_rf = clf_rf.predict_proba(X_te_sc)
    acc_rf     = print_metrics("RandomForest", y_test, y_pred_rf, y_proba_rf, clf_rf)
    joblib.dump(clf_rf, os.path.join(MODELS_DIR, "clf_randomforest.pkl"))
    print(f"  Saved -> clf_randomforest.pkl")
    results["RandomForest"] = (clf_rf, acc_rf, y_pred_rf, y_proba_rf)

    # ── XGBoost GridSearchCV ──────────────────────────────────────────────────
    # ── XGBoost (fixed configuration) ─────────────────────────────────────────
    try:
        from xgboost import XGBClassifier

        print("\n  Training XGBoost (fixed params) ...")
        t0 = time.time()

        clf_xgb = XGBClassifier(
            n_estimators=900,        # more trees than RF because each is shallow
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,      # prevents overfitting on small classes
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )

        clf_xgb.fit(X_tr_sc, y_train)

        print(f"  Fit time: {time.time()-t0:.1f}s")

        y_pred_xgb  = clf_xgb.predict(X_te_sc)
        y_proba_xgb = clf_xgb.predict_proba(X_te_sc)

        acc_xgb = print_metrics("XGBoost", y_test, y_pred_xgb, y_proba_xgb, clf_xgb)

        joblib.dump(clf_xgb, os.path.join(MODELS_DIR, "clf_xgboost.pkl"))
        print("  Saved -> clf_xgboost.pkl")

        results["XGBoost"] = (clf_xgb, acc_xgb, y_pred_xgb, y_proba_xgb)

    except ImportError:
        print("  WARNING  XGBoost not installed - skipping (pip install xgboost)")

    # ── Summary ───────────────────────────────────────────────────────────────
    ranked = sorted(results.items(), key=lambda kv: kv[1][1], reverse=True)
    print(f"\n{'='*62}")
    print("  FINAL COMPARISON SUMMARY")
    print(f"{'='*62}")
    print(f"  {'Rank':<5}  {'Model':<22}  {'Accuracy':>10}")
    print(f"  {'─'*5}  {'─'*22}  {'─'*10}")
    for rank, (name, (_, acc, _, _)) in enumerate(ranked, 1):
        tag = "  <- BEST" if rank == 1 else ""
        print(f"  {rank:<5}  {name:<22}  {acc*100:>9.2f}%{tag}")

    best_name, (best_clf, best_acc, _, _) = ranked[0]
    print(f"\n  Winner : {best_name}  ({best_acc*100:.2f}%)")

    return results, None


# ════════════════════════════════════════════════════════════════════════════
# Main training pipeline
# ════════════════════════════════════════════════════════════════════════════

def train(data_dir: str, augment: bool = False, epochs: int = 40, device: str = "auto"):
    t_start = time.time()
    print(f"\n{'='*62}")
    print("  Hybrid CNN + Feature Pipeline - Training")
    print(f"{'='*62}")

    print("\n[1/7] Loading dataset ...")
    file_paths, labels = load_dataset(data_dir)

    if augment:
        print("\n[2/7] Augmenting dataset ...")
        audios_and_sr, labels = augment_dataset(file_paths, labels, num_augments_per_sample=1)
    else:
        print("\n[2/7] Loading audio (no augmentation) ...")
        audios_and_sr = []
        for fp in tqdm(file_paths, desc="Loading audio"):
            try:
                audios_and_sr.append((load_audio_safe(fp), SR))
            except Exception:
                audios_and_sr.append((np.zeros(SR * 3), SR))

    print("\n[3/7] Extracting handcrafted features and Mel spectrograms ...")
    X_hand, X_spec, y = build_arrays(audios_and_sr, labels)
    print(f"  Handcrafted: {X_hand.shape} | Spectrograms: {X_spec.shape}")

    print("\n[4/7] Splitting (80/20 stratified) ...")
    idx = np.arange(len(y))
    idx_train, idx_test = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)
    X_hand_train, X_hand_test = X_hand[idx_train], X_hand[idx_test]
    X_spec_train, X_spec_test = X_spec[idx_train], X_spec[idx_test]
    y_train, y_test           = y[idx_train], y[idx_test]

    print(f"\n[5/7] Training CNN for {epochs} epochs ...")
    cnn_model = train_cnn(
        X_spec_train, y_train,
        epochs=epochs,
        batch_size=None,    # auto: 128 on GPU, 32 on CPU
        device_str=device,
    )
    import torch
    torch.save(cnn_model.state_dict(), os.path.join(MODELS_DIR, "cnn_model.pt"))
    joblib.dump(
        {"spec_min": float(X_spec.min()), "spec_max": float(X_spec.max())},
        os.path.join(MODELS_DIR, "spec_stats.pkl"),
    )

    print("  Extracting CNN embeddings ...")
    emb_train = extract_cnn_embeddings(X_spec_train, cnn_model)
    emb_test  = extract_cnn_embeddings(X_spec_test,  cnn_model)
    print(f"  Embedding shape: {emb_train.shape}")

    print("\n[6/7] Combining feature vectors ...")
    X_hybrid_train = np.concatenate([X_hand_train, emb_train], axis=1)
    X_hybrid_test  = np.concatenate([X_hand_test,  emb_test],  axis=1)
    print(f"  Hybrid feature dim: {X_hybrid_train.shape[1]}")

    scaler  = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_hybrid_train)
    X_te_sc = scaler.transform(X_hybrid_test)
    joblib.dump(scaler, os.path.join(MODELS_DIR, "hybrid_scaler.pkl"))

    print(f"\n  Saving checkpoint -> {CHECKPOINT_PATH}")
    np.savez_compressed(
        CHECKPOINT_PATH,
        X_tr_sc=X_tr_sc, X_te_sc=X_te_sc,
        y_train=y_train,  y_test=y_test,
    )
    print("  Done. Next time run:  python train_hybrid.py --resume")

    print("\n[7/7] Training classifiers ...")
    results, xgb_cv_results = run_classifiers(X_tr_sc, X_te_sc, y_train, y_test)

    ranked   = sorted(results.items(), key=lambda kv: kv[1][1], reverse=True)
    best_clf = ranked[0][1][0]
    joblib.dump(best_clf, os.path.join(MODELS_DIR, "hybrid_classifier.pkl"))

    generate_plots(results, X_tr_sc, y_train, y_test, xgb_cv_results)

    elapsed = time.time() - t_start
    print(f"\n  Total wall time: {elapsed/60:.1f} min")
    print(f"\n  Saved to {MODELS_DIR}/")
    print("  cnn_model.pt | hybrid_classifier.pkl")
    print("  clf_randomforest.pkl | clf_xgboost_tuned.pkl")
    print("  hybrid_scaler.pkl | spec_stats.pkl | checkpoint_arrays.npz")
    print(f"  plots/  (10 plots)")

    return best_clf, cnn_model, scaler


# ════════════════════════════════════════════════════════════════════════════
# Resume from checkpoint
# ════════════════════════════════════════════════════════════════════════════

def resume():
    """
    Load checkpoint_arrays.npz and re-run classifiers + plots only.
    Skips all feature extraction and CNN training (~5-20 min instead of 2-3 hr).
    """
    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"Checkpoint not found at {CHECKPOINT_PATH}.\n"
            "Run the full pipeline first (without --resume)."
        )
    print(f"\n[RESUME] Loading checkpoint from {CHECKPOINT_PATH} ...")
    ck      = np.load(CHECKPOINT_PATH)
    X_tr_sc = ck["X_tr_sc"]
    X_te_sc = ck["X_te_sc"]
    y_train = ck["y_train"]
    y_test  = ck["y_test"]
    print(f"  Train: {X_tr_sc.shape} | Test: {X_te_sc.shape}")

    results, xgb_cv_results = run_classifiers(X_tr_sc, X_te_sc, y_train, y_test)

    ranked   = sorted(results.items(), key=lambda kv: kv[1][1], reverse=True)
    best_clf = ranked[0][1][0]
    joblib.dump(best_clf, os.path.join(MODELS_DIR, "hybrid_classifier.pkl"))
    print(f"\n  Saved hybrid_classifier.pkl -> {MODELS_DIR}/")

    generate_plots(results, X_tr_sc, y_train, y_test, xgb_cv_results)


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
                        help="CNN training epochs (default: 40)")
    parser.add_argument("--device", default="auto",
                        choices=["auto", "cuda", "cpu"],
                        help="Device for CNN training (default: auto)")
    parser.add_argument("--resume", action="store_true",
                        help="Skip extraction + CNN, load checkpoint, rerun classifiers + plots")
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