# Speech Confidence Analysis — Project Documentation

## Overview
This project predicts speaker confidence from audio using a hybrid pipeline that combines handcrafted acoustic features and learned spectrogram embeddings.

The hybrid model is designed to capture both:
- explicit speech characteristics such as pauses, pitch, and speech rate
- deep spectral patterns learned from Mel spectrograms using a CNN

This combination improves robustness and helps reduce false positives compared to using only handcrafted or only deep features.

## Architecture

### Data Flow
1. Load audio and normalize it.
2. Trim leading/trailing silence.
3. Extract handcrafted acoustic features.
4. Generate a Mel spectrogram and compute a CNN embedding.
5. Concatenate handcrafted features + CNN embedding.
6. Train a tree-based classifier on the combined feature vector.

### Hybrid Pipeline
```
Audio
  │
  ├── Handcrafted Features (~38)
  │     ├─ MFCC mean/std
  │     ├─ Pitch
  │     ├─ Volume
  │     ├─ Spectral centroid / ZCR
  │     ├─ Pause metrics
  │     ├─ Speech rate
  │     └─ Stutter indicators
  │
  ├── Mel Spectrogram CNN → 64-dim embedding
  │
  └── Feature Concatenation → Classifier
         └─ RandomForest / XGBoost
```

## Dataset and Labeling

### Dataset
The project uses the CREMA-D dataset.

### Confidence Mapping
CREMA-D emotion labels are mapped to confidence classes as follows:
- **Low Confidence**: `SAD`, `FEA`, `DIS`
- **Medium Confidence**: `NEU`
- **High Confidence**: `ANG`, `HAP`

This mapping is implemented in `src/data_loader.py`.

## Audio Preprocessing

### Why preprocessing matters
Raw audio contains silence, variable duration, and volume differences. Preprocessing standardizes the input, making feature extraction more reliable.

### Steps
- **Load audio at 22,050 Hz**: fixed sample rate simplifies feature extraction.
- **Normalize amplitude**: eliminates differences caused by recording level.
- **Trim silence**: removes leading/trailing silence that does not contribute to confidence estimation.
- **Fixed-length spectrogram input**: the CNN expects a stable input shape, so audio is padded or trimmed to 3 seconds.

## Handcrafted Features
The handcrafted feature set is designed to capture speech signals related to confidence:

### MFCCs
- 13 MFCC coefficients
- mean and standard deviation for each coefficient
- total: 26 features

### Prosodic Features
- `pitch_mean`
- `pitch_variance`

### Volume / Energy
- `volume_mean`
- `volume_variance`
- `volume_max`

### Spectral Features
- `zcr_mean` (zero-crossing rate)
- `spectral_centroid_mean`

### Pause Features
- `pause_count`
- `avg_pause_duration`
- `max_pause_duration`
- `total_pause_time`
- `pause_ratio`

### Speech Rate
- `speech_rate` estimated from onset rate

### Stutter / Disfluency
- `stutter_count`
- `short_pause_count`
- `repetition_rate`

These handcrafted features are extracted in `src/feature_extractor.py`, `src/pause_detection.py`, and `src/stutter_detection.py`.

## CNN Feature Extraction

### Why use a CNN?
A CNN can learn complex spectral patterns from audio that handcrafted features may miss. Confidence-related cues often appear in the spectro-temporal structure of speech, such as tone variation, stress, and spectral shape.

### Spectrogram Processing
- Input: 3-second mono audio
- Spectrogram: Mel spectrogram with 128 Mel bins
- Transform: log-power scale and resize to 128×128

### CNN Architecture
The CNN in `src/spectrogram_cnn.py` includes:
- 4 convolutional blocks with BatchNorm, ReLU, and max pooling
- Adaptive average pooling to produce a fixed-size representation
- Fully connected layers to produce a 64-dimensional embedding

### Feature Extraction
The CNN is used as a feature extractor, not as the final classifier in the hybrid model:
- `compute_mel_spectrogram()` generates the spectrogram
- `extract_cnn_embeddings()` returns the 64-dim embedding
- Embedding is concatenated with handcrafted features

## Model Training

### Baseline model
- Uses only handcrafted features
- Trained with RandomForest classifier
- Stored as `models/confidence_model.pkl`

### Hybrid model
- Uses handcrafted features + CNN embeddings
- Trained with tree-based classifiers such as RandomForest or XGBoost
- Feature scaling with `StandardScaler`
- Stored classifier artifact: `models/hybrid_classifier.pkl`

### Why tree-based classifiers?
Tree-based models handle feature heterogeneity well, are robust to irrelevant features, and can capture nonlinear interactions between handcrafted measures and learned embeddings.

## Prediction Pipeline

### Baseline prediction
- Extract handcrafted features
- Scale features
- Predict with the saved baseline classifier

### Hybrid prediction
- Extract handcrafted features
- Compute spectrogram + CNN embedding
- Concatenate feature vector
- Scale combined vector
- Predict with the hybrid classifier

Prediction is implemented in `src/predict.py`.

## Theory Behind the Design

### Hybrid learning principle
Confidence is a multi-faceted signal. Some aspects are well captured by handcrafted acoustic descriptors, while others emerge only when the raw audio pattern is modeled directly.

### Advantages of hybrid models
- Handcrafted features provide interpretable cues and domain knowledge.
- CNN embeddings capture nuanced spectro-temporal representations.
- Combining both reduces reliance on a single feature source and improves generalization.

### Why this setup is appropriate
- **Handcrafted features** help the model learn explicit indicators like pauses and pitch variation.
- **CNN-derived features** allow the model to learn deeper signal structure without manual feature engineering for every pattern.
- **Tree-based classifiers** can integrate these heterogeneous inputs effectively.

## Practical Notes
- This architecture helps reduce false positives by merging domain knowledge with learned representations.
- The feature set is intentionally diverse to capture both vocal production (pitch, volume) and speaking behavior (pauses, stutter, rate).
- The CREMA-D mapping is not a perfect proxy for natural confidence, but it offers a consistent supervised signal for training.


## Summary
This project uses a hybrid approach because confidence is both a measurable acoustic phenomenon and a complex speech behavior. By combining signal-based features with CNN embeddings, the model can leverage the best of both handcrafted and learned representations.
