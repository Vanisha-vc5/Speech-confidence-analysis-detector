"""
spectrogram_cnn.py
Generates Mel spectrograms and trains a CNN to produce audio embeddings.
"""

import os
import numpy as np
import librosa

# ── Constants ────────────────────────────────────────────────────────────────
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
SR = 22050
TARGET_SHAPE = (128, 128)   # CNN input size
FIXED_DURATION = 3.0        # seconds — normalise all clips to this length
EMBEDDING_DIM = 64


# ── Spectrogram helpers ──────────────────────────────────────────────────────

def audio_to_fixed_length(audio: np.ndarray, sr: int, duration: float = FIXED_DURATION) -> np.ndarray:
    """Pad or trim audio to exactly `duration` seconds."""
    target_len = int(sr * duration)
    if len(audio) >= target_len:
        return audio[:target_len]
    return np.pad(audio, (0, target_len - len(audio)), mode="constant")


def compute_mel_spectrogram(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Compute log-power Mel spectrogram resized to TARGET_SHAPE.

    Returns:
        Array of shape (128, 128) — float32.
    """
    audio = audio_to_fixed_length(audio, sr)
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)

    # Resize to TARGET_SHAPE via simple interpolation
    from PIL import Image
    img = Image.fromarray(log_mel.astype(np.float32))
    img = img.resize((TARGET_SHAPE[1], TARGET_SHAPE[0]))  # (width, height)
    return np.array(img, dtype=np.float32)


# ── CNN model (PyTorch) ───────────────────────────────────────────────────────

def build_cnn():
    """
    Simple CNN that produces a 64-dim embedding from a 128×128 spectrogram.
    """
    import torch.nn as nn

    class SpectrogramCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                # Block 1
                nn.Conv2d(1, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d(2),          # → 64×64

                # Block 2
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2),          # → 32×32

                # Block 3
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.MaxPool2d(2),          # → 16×16

                # Block 4
                nn.Conv2d(128, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((4, 4)),  # → 4×4 regardless of input size
            )
            self.embedding = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128 * 4 * 4, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, EMBEDDING_DIM),
            )
            self.classifier = nn.Linear(EMBEDDING_DIM, 3)

        def forward(self, x, return_embedding=False):
            x = self.features(x)
            emb = self.embedding(x)
            if return_embedding:
                return emb
            return self.classifier(emb)

    return SpectrogramCNN()


# ── Training helper ───────────────────────────────────────────────────────────

def train_cnn(
    spectrograms: np.ndarray,
    labels: np.ndarray,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-3,
    device_str: str = "auto",
) -> object:
    """
    Train the CNN on pre-computed spectrograms.

    Args:
        spectrograms: Array of shape (N, 128, 128).
        labels: Integer labels (0/1/2), shape (N,).
        epochs: Training epochs.
        batch_size: Mini-batch size.
        lr: Learning rate.
        device_str: 'cpu', 'cuda', or 'auto'.

    Returns:
        Trained SpectrogramCNN model (on CPU).
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    from sklearn.model_selection import train_test_split

    # Device
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    print(f"  CNN training on: {device}")

    # Normalise spectrogram values to [0, 1]
    spec_min, spec_max = spectrograms.min(), spectrograms.max()
    specs_norm = (spectrograms - spec_min) / (spec_max - spec_min + 1e-8)

    # Add channel dim → (N, 1, 128, 128)
    X_t = torch.tensor(specs_norm[:, None], dtype=torch.float32)
    y_t = torch.tensor(labels, dtype=torch.long)

    # Train / val split (10% val for early stopping)
    idx_tr, idx_val = train_test_split(
        np.arange(len(labels)), test_size=0.1, random_state=42, stratify=labels
    )
    ds_train = TensorDataset(X_t[idx_tr], y_t[idx_tr])
    ds_val = TensorDataset(X_t[idx_val], y_t[idx_val])
    dl_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True)
    dl_val = DataLoader(ds_val, batch_size=batch_size)

    model = build_cnn().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_val_acc, best_state = 0.0, None

    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        for xb, yb in dl_train:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        # Validate
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in dl_val:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb).argmax(dim=1)
                correct += (preds == yb).sum().item()
                total += len(yb)
        val_acc = correct / total
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs} | val_acc={val_acc:.4f}")

    print(f"  Best val accuracy: {best_val_acc:.4f}")
    model.load_state_dict(best_state)
    return model.cpu()


# ── Embedding extraction ──────────────────────────────────────────────────────

def extract_cnn_embeddings(
    spectrograms: np.ndarray, model, batch_size: int = 64
) -> np.ndarray:
    """
    Extract EMBEDDING_DIM-dimensional vectors from trained CNN.

    Args:
        spectrograms: (N, 128, 128) float array.
        model: Trained SpectrogramCNN.

    Returns:
        (N, EMBEDDING_DIM) numpy array.
    """
    import torch
    from torch.utils.data import TensorDataset, DataLoader

    spec_min, spec_max = spectrograms.min(), spectrograms.max()
    specs_norm = (spectrograms - spec_min) / (spec_max - spec_min + 1e-8)
    X_t = torch.tensor(specs_norm[:, None], dtype=torch.float32)
    ds = TensorDataset(X_t)
    dl = DataLoader(ds, batch_size=batch_size)

    model.eval()
    embeddings = []
    with torch.no_grad():
        for (xb,) in dl:
            emb = model(xb, return_embedding=True)
            embeddings.append(emb.numpy())
    return np.concatenate(embeddings, axis=0)