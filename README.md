# Speech Confidence Analysis — Hybrid Pipeline

Predict **speaker confidence** from audio using a hybrid approach:
**Mel Spectrogram CNN embeddings + handcrafted acoustic features**.

---

## Architecture

```
Audio
  │
  ├── Handcrafted Features (~42)    ├── Mel Spectrogram (128×128)
  │   MFCC × 13 (mean + std)        │
  │   Pitch, Volume, ZCR            └── CNN (4× Conv + Dense)
  │   Pause metrics × 5                  → Embedding (64-dim)
  │   Speech Rate, Stutter × 3      │
  │                                  │
  └──────────── Concatenate ─────────┘
                    │
              ~106 features
                    │
         RandomForest / XGBoost Classifier
                    │
       Confidence: Low / Medium / High
```

---

## Expected Accuracy

| Method | Accuracy |
|---|---|
| Handcrafted features only | ~70–78% |
| Mel Spectrogram CNN only | ~75–82% |
| **Hybrid (this pipeline)** | **~80–90%** |

---

## Setup

```bash
pip install -r requirements.txt

# Baseline model (fast)
python src/train_model.py --data_dir data/crema_d

# Hybrid model (recommended)
python src/train_hybrid.py --data_dir data/crema_d --augment --epochs 20

# Predict
python src/predict.py --audio audio.wav
python src/predict.py --audio audio.wav --hybrid

# Web UI
streamlit run app/streamlit_app.py
```

---

## Project Structure

```
speech-confidence-analysis/
├── data/crema_d/
├── models/
├── src/
│   ├── data_loader.py
│   ├── feature_extractor.py
│   ├── pause_detection.py
│   ├── stutter_detection.py
│   ├── spectrogram_cnn.py      ← NEW: CNN on Mel spectrograms
│   ├── augmentation.py         ← NEW: time stretch / pitch shift / noise
│   ├── train_model.py          ← baseline
│   ├── train_hybrid.py         ← NEW: hybrid training
│   └── predict.py              ← supports --hybrid flag
├── app/streamlit_app.py        ← model toggle + spectrogram display
└── requirements.txt
```