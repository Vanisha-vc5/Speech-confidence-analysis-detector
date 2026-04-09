# Speech Confidence Analysis Pipeline - Feature Documentation

## Overview
This document details all the acoustic and speech-analysis features extracted in the speech confidence analysis pipeline, supporting both baseline (handcrafted features) and hybrid (CNN + features) models.

## Handcrafted Acoustic Features (38 total)

### MFCC Features (26 features)
- 13 MFCC coefficients × 2 statistics each (mean + standard deviation)
- Features: `mfcc1_mean`, `mfcc1_std`, `mfcc2_mean`, ..., `mfcc13_std`

### Pitch Features (2 features)
- `pitch_mean`: Average fundamental frequency
- `pitch_variance`: Variance in fundamental frequency

### Volume/RMS Features (3 features)
- `volume_mean`: Average root-mean-square energy
- `volume_variance`: Variance in RMS energy
- `volume_max`: Maximum RMS energy

### Spectral Features (2 features)
- `zcr_mean`: Zero-crossing rate (mean)
- `spectral_centroid_mean`: Spectral centroid (brightness indicator)

### Pause Detection Features (5 features)
- `pause_count`: Number of pauses detected
- `avg_pause_duration`: Average pause length in seconds
- `max_pause_duration`: Longest pause duration
- `total_pause_time`: Total time spent in pauses
- `pause_ratio`: Fraction of total audio time that is pauses

### Speech Rate Feature (1 feature)
- `speech_rate`: Syllables per second (estimated via onset detection)

### Stutter Detection Features (3 features)
- `stutter_count`: Number of stutter-like onset bursts detected
- `short_pause_count`: Number of very short pauses (0.05-0.2 seconds)
- `repetition_rate`: Rate of repetitive sound bursts per second

## Deep Learning Features (Hybrid Model Only)

### CNN Spectrogram Embeddings (64 features)
- The hybrid model uses a Convolutional Neural Network that processes Mel spectrograms
- Input: 128×128 Mel spectrogram (3 seconds of audio, resized)
- Output: 64-dimensional embedding vector from the CNN's final layer
- Combined with the 38 handcrafted features for a total of 102 features

## Feature Extraction Pipeline

1. **Audio Preprocessing**: Load, normalize, and trim silence from audio
2. **Acoustic Feature Extraction**: MFCCs, pitch, volume, spectral features
3. **Speech Analysis**: Pause detection, speech rate, stutter indicators
4. **Optional CNN Processing**: Generate spectrogram embeddings for hybrid model
5. **Feature Concatenation**: Combine all features into a single vector

## Models Supported

- **Baseline Model**: Uses only the 38 handcrafted features with XGBoost classifier
- **Hybrid Model**: Combines 64 CNN embeddings + 38 handcrafted features (102 total) with another classifier

## Technical Details

### Audio Processing
- Sample Rate: 22,050 Hz
- Mono channel processing
- Audio normalization and silence trimming

### Feature Extraction Libraries
- **librosa**: For MFCC, pitch, spectral features, onset detection
- **numpy**: For numerical computations
- **PyTorch**: For CNN spectrogram processing (hybrid model)

### Pause Detection Algorithm
- Uses librosa's `effects.split()` with top_db=30.0
- Minimum pause duration: 0.1 seconds
- Detects silences between speech segments

### Stutter Detection Algorithm
- Based on onset burst detection within 0.5-second windows
- Short pauses: 0.05-0.2 seconds
- Burst threshold: 3+ onsets per window

### CNN Architecture (Hybrid Model)
- Input: 128×128 Mel spectrogram
- Convolutional layers with batch normalization
- Final embedding dimension: 64
- Trained on fixed 3-second audio segments

## Feature Categories Summary

| Category | Count | Description |
|----------|-------|-------------|
| MFCC | 26 | Mel-frequency cepstral coefficients |
| Pitch | 2 | Fundamental frequency statistics |
| Volume | 3 | RMS energy measurements |
| Spectral | 2 | Zero-crossing rate, spectral centroid |
| Pause | 5 | Silence segment analysis |
| Speech Rate | 1 | Speaking tempo estimation |
| Stutter | 3 | Disfluency indicators |
| **Handcrafted Total** | **38** | **Acoustic + speech features** |
| CNN Embeddings | 64 | Deep spectrogram features |
| **Hybrid Total** | **102** | **Combined features** |

The pipeline provides a comprehensive analysis of speech patterns, including acoustic properties, speaking behavior (pauses, rate), and potential speech disfluencies, all of which contribute to confidence level prediction.