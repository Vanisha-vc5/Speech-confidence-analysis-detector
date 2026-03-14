"""
spectrogram_cnn.py
Generates Mel spectrograms and trains a CNN to produce audio embeddings.

v3 changes (GPU support):
  - Auto-detects CUDA. When GPU is available:
      * batch_size automatically scaled up to 128 (was 32 on CPU)
      * pin_memory=True + num_workers=2 for faster host→GPU transfers
      * Mixed precision (torch.cuda.amp) for ~2x speed on modern GPUs
  - Prints train_loss + val_loss + val_acc every epoch (not every 5)
  - CNN architecture unchanged — same weights are compatible
"""

import os
import numpy as np
import librosa

# ── Constants ────────────────────────────────────────────────────────────────
N_FFT          = 2048
HOP_LENGTH     = 512
N_MELS         = 128
SR             = 22050
TARGET_SHAPE   = (128, 128)
FIXED_DURATION = 3.0
EMBEDDING_DIM  = 64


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
    Returns float32 array of shape (128, 128).
    """
    audio   = audio_to_fixed_length(audio, sr)
    mel     = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)

    from PIL import Image
    img = Image.fromarray(log_mel.astype(np.float32))
    img = img.resize((TARGET_SHAPE[1], TARGET_SHAPE[0]))  # (width, height)
    return np.array(img, dtype=np.float32)


# ── CNN model (PyTorch) — architecture unchanged from v2 ─────────────────────

def build_cnn():
    """
    4-block CNN → 64-dim embedding.
    Architecture identical to v2 so saved weights remain compatible.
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
                nn.AdaptiveAvgPool2d((4, 4)),  # → 4×4
            )
            self.embedding = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128 * 4 * 4, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, EMBEDDING_DIM),
            )
            self.classifier = nn.Linear(EMBEDDING_DIM, 3)

        def forward(self, x, return_embedding: bool = False):
            x   = self.features(x)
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
    batch_size: int = None,   # None = auto (128 on GPU, 32 on CPU)
    lr: float = 1e-3,
    device_str: str = "auto",
) -> object:
    """
    Train the CNN on pre-computed spectrograms.

    GPU behaviour (when CUDA is available):
      - batch_size auto-set to 128 for faster throughput
      - pin_memory=True speeds up host→GPU tensor transfers
      - Mixed precision (AMP) halves memory and speeds up ~1.5-2x on modern GPUs
      - num_workers=2 for background data loading

    Args:
        spectrograms : (N, 128, 128) float array
        labels       : integer labels (0/1/2), shape (N,)
        epochs       : training epochs
        batch_size   : mini-batch size (auto if None)
        lr           : initial learning rate
        device_str   : 'auto' | 'cuda' | 'cpu'

    Returns:
        Trained SpectrogramCNN (always returned on CPU).
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    from sklearn.model_selection import train_test_split

    # ── Device selection ──────────────────────────────────────────────────────
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    on_gpu = device.type == "cuda"

    if on_gpu:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem  = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  CNN training on GPU: {gpu_name}  ({gpu_mem:.1f} GB VRAM)")
    else:
        print(f"  CNN training on: CPU  (no CUDA device found)")

    # ── Auto batch size ───────────────────────────────────────────────────────
    if batch_size is None:
        batch_size = 128 if on_gpu else 32
    print(f"  Batch size: {batch_size} | Epochs: {epochs} | LR: {lr}")

    # ── Normalise spectrograms to [0, 1] ──────────────────────────────────────
    spec_min, spec_max = spectrograms.min(), spectrograms.max()
    specs_norm = (spectrograms - spec_min) / (spec_max - spec_min + 1e-8)

    # ── Build tensors ─────────────────────────────────────────────────────────
    X_t = torch.tensor(specs_norm[:, None], dtype=torch.float32)   # (N,1,128,128)
    y_t = torch.tensor(labels, dtype=torch.long)

    # 90/10 internal CNN split (stratified)
    idx_tr, idx_val = train_test_split(
        np.arange(len(labels)), test_size=0.1, random_state=42, stratify=labels
    )

    loader_kwargs = dict(pin_memory=on_gpu, num_workers=2 if on_gpu else 0)
    dl_train = DataLoader(
        TensorDataset(X_t[idx_tr], y_t[idx_tr]),
        batch_size=batch_size, shuffle=True, **loader_kwargs
    )
    dl_val = DataLoader(
        TensorDataset(X_t[idx_val], y_t[idx_val]),
        batch_size=batch_size, **loader_kwargs
    )

    # ── Model, optimiser, scheduler ───────────────────────────────────────────
    model     = build_cnn().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    # Mixed-precision scaler (no-op on CPU)
    scaler_amp = torch.cuda.amp.GradScaler(enabled=on_gpu)

    best_val_acc, best_state = 0.0, None

    print(f"\n  {'Epoch':>6}  {'TrainLoss':>10}  {'ValLoss':>8}  {'ValAcc':>7}  {'Best':>6}")
    print(f"  {'─'*6}  {'─'*10}  {'─'*8}  {'─'*7}  {'─'*6}")

    for epoch in range(1, epochs + 1):

        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        tr_loss, tr_n = 0.0, 0
        for xb, yb in dl_train:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=on_gpu):
                out  = model(xb)
                loss = criterion(out, yb)
            scaler_amp.scale(loss).backward()
            scaler_amp.step(optimizer)
            scaler_amp.update()
            tr_loss += loss.item() * len(yb)
            tr_n    += len(yb)
        scheduler.step()
        train_loss = tr_loss / tr_n

        # ── Validate ──────────────────────────────────────────────────────────
        model.eval()
        val_loss_sum, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in dl_val:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=on_gpu):
                    out  = model(xb)
                    loss = criterion(out, yb)
                val_loss_sum += loss.item() * len(yb)
                correct += (out.argmax(dim=1) == yb).sum().item()
                total   += len(yb)
        val_loss = val_loss_sum / total
        val_acc  = correct / total

        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(f"  {epoch:6d}  {train_loss:10.4f}  {val_loss:8.4f}  {val_acc:7.4f}  {'  ✓' if is_best else ''}")

    print(f"\n  Best val accuracy: {best_val_acc:.4f}")
    model.load_state_dict(best_state)
    return model.cpu()


# ── Embedding extraction ──────────────────────────────────────────────────────

def extract_cnn_embeddings(
    spectrograms: np.ndarray,
    model,
    batch_size: int = 64,
) -> np.ndarray:
    """
    Extract EMBEDDING_DIM-dimensional vectors from trained CNN.

    Args:
        spectrograms : (N, 128, 128) float array
        model        : Trained SpectrogramCNN (will be moved to GPU if available)
        batch_size   : inference batch size

    Returns:
        (N, EMBEDDING_DIM) numpy array (always on CPU)
    """
    import torch
    from torch.utils.data import TensorDataset, DataLoader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = model.to(device)

    spec_min, spec_max = spectrograms.min(), spectrograms.max()
    specs_norm = (spectrograms - spec_min) / (spec_max - spec_min + 1e-8)

    X_t = torch.tensor(specs_norm[:, None], dtype=torch.float32)
    dl  = DataLoader(TensorDataset(X_t), batch_size=batch_size,
                     pin_memory=(device.type == "cuda"))

    model.eval()
    embeddings = []
    with torch.no_grad():
        for (xb,) in dl:
            xb  = xb.to(device, non_blocking=True)
            emb = model(xb, return_embedding=True)
            embeddings.append(emb.cpu().numpy())

    model.cpu()   # free GPU memory after extraction
    return np.concatenate(embeddings, axis=0)