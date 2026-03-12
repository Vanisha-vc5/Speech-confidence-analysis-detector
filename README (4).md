# Speech Confidence Analysis

Predict **speaker confidence** from audio using acoustic features, pause analysis, volume, and stutter detection. Trained on the [CREMA-D dataset](https://github.com/CheyneyComputerScience/CREMA-D).

---

## Confidence Labels

| Emotion (CREMA-D) | Confidence |
|---|---|
| Angry, Happy | **High** |
| Neutral | **Medium** |
| Sad, Fear, Disgust | **Low** |

---

## Features Extracted (~38 total)

| Group | Features |
|---|---|
| MFCC (×13) | mean + std = 26 |
| Pitch | mean, variance |
| Volume (RMS) | mean, variance, max |
| ZCR | mean |
| Spectral Centroid | mean |
| Pause Analysis | count, avg dur, max dur, total, ratio |
| Speech Rate | onsets/sec |
| Stutter | stutter count, short pauses, repetition rate |

---

## Setup

```bash
# 1. Clone / download CREMA-D dataset
#    https://github.com/CheyneyComputerScience/CREMA-D
#    Place AudioWAV/ inside data/crema_d/

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model
python src/train_model.py --data_dir data/crema_d

# 4. Predict on a new file
python src/predict.py --audio path/to/audio.wav

# 5. Launch the Streamlit app
streamlit run app/streamlit_app.py
```

---

## Project Structure

```
speech-confidence-analysis/
├── data/crema_d/           ← Place CREMA-D dataset here
├── models/                 ← Saved model & scaler (after training)
├── src/
│   ├── data_loader.py      ← Dataset loading & emotion→label mapping
│   ├── feature_extractor.py← All acoustic feature extraction
│   ├── pause_detection.py  ← Pause / silence analysis
│   ├── stutter_detection.py← Stutter approximation
│   ├── train_model.py      ← Training pipeline
│   └── predict.py          ← Prediction pipeline
├── app/
│   └── streamlit_app.py    ← Interactive web UI
└── requirements.txt
```

---

## Expected Accuracy

```
~70–85% on CREMA-D test set
```

### 💡 Tip to boost accuracy ~10–15%

Add **delta and delta-delta MFCCs** to the feature vector:

```python
delta_mfcc  = librosa.feature.delta(mfcc)
delta2_mfcc = librosa.feature.delta(mfcc, order=2)
```

This captures how MFCCs change over time — a strong signal for emotional prosody — without adding complexity.
