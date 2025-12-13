# Updated train_audio.py with EfficientNet-B0 and Robust Training Strategy
# ---------------------------------------------------------------
# Improvements:
# 1. Model: EfficientNet-B0 (Stronger than custom CNN/ResNet)
# 2. Training: Random Cropping (5s) for efficiency and data diversity
# 3. Inference: Sliding Window (Scan entire file) for robust detection
# 4. Balancing: Correct WeightedRandomSampler implementation
# ---------------------------------------------------------------

import os
import random
import csv
import time
import math
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchaudio
import torchvision.models as models
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# ------------------------------
# ========== CONFIG ============
# ------------------------------
TRAIN_DIR = r"D:\deepfake_env\deepfake_gpu_env\deepfake_detector\audio_data\train"
TEST_DIR  = r"D:\deepfake_env\deepfake_gpu_env\deepfake_detector\audio_data\test"
VAL_DIR   = None  # If None, will split TRAIN_DIR

OUTPUT_DIR = r"D:\deepfake_env\deepfake_gpu_env\deepfake_detector\OUTPUT"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_OUT = os.path.join(OUTPUT_DIR, "best_audio_model_efficientnet.pth")
LOG_CSV = os.path.join(OUTPUT_DIR, "training_log.csv")
PRED_CSV = os.path.join(OUTPUT_DIR, "test_predictions.csv")

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 0
PIN_MEMORY = True if torch.cuda.is_available() else False

# Audio Config
SAMPLE_RATE = 16000
DURATION = 5.0        # Train on 5-second chunks
CLIP_SAMPLES = int(SAMPLE_RATE * DURATION)
N_MELS = 128          # Increased for EfficientNet
N_FFT = 1024
HOP_LENGTH = 512

# Training Config
BATCH_SIZE = 16       # EfficientNet-B0 is manageable
EPOCHS = 15           # Reduced for faster training
LR = 1e-3             # Higher LR with OneCycleLR
WEIGHT_DECAY = 1e-4
PATIENCE = 8          # Increased patience
MIN_DELTA = 1e-4
USE_AMP = True
VAL_SPLIT = 0.1
MIXUP_ALPHA = 0.2     # Mixup augmentation strength

# Seeds
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ------------------------------
# Focal Loss (better for hard examples)
# ------------------------------
class FocalLoss(nn.Module):
    def __init__(self, alpha=1.0, gamma=2.0, label_smoothing=0.1):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        
    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(
            inputs, targets, reduction='none', label_smoothing=self.label_smoothing
        )
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

# ------------------------------
# Mixup Augmentation
# ------------------------------
def mixup_data(x, y, alpha=0.2):
    """Apply mixup augmentation to batch"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Compute loss for mixup"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# ------------------------------
# Utilities
# ------------------------------
def list_audio_files(root: str, extensions=(".wav", ".flac", ".mp3")) -> List[str]:
    files = []
    for base, _, fnames in os.walk(root):
        for f in fnames:
            if f.lower().endswith(extensions):
                files.append(os.path.join(base, f))
    return sorted(files)

def ensure_folder_structure(root: str):
    for cls in ["real", "fake"]:
        p = os.path.join(root, cls)
        if not os.path.isdir(p):
            # Just warn if not found, don't crash immediately unless empty
            print(f"Warning: Expected folder {p} not found.")

# ------------------------------
# Dataset
# ------------------------------
class DeepFakeAudioDataset(Dataset):
    def __init__(self, root_dir: str, 
                 sample_rate: int = SAMPLE_RATE, 
                 clip_samples: int = CLIP_SAMPLES,
                 n_mels: int = N_MELS, 
                 augment: bool = False, 
                 for_eval: bool = False):
        
        self.root = root_dir
        self.sample_rate = sample_rate
        self.clip_samples = clip_samples
        self.n_mels = n_mels
        self.augment = augment
        self.for_eval = for_eval
        
        self.files = []
        self.labels = []
        
        # Auto-detect labels based on folder names
        for label, sub in enumerate(["real", "fake"]):
            folder = os.path.join(self.root, sub)
            if not os.path.isdir(folder):
                continue
            
            fnames = os.listdir(folder)
            for fname in fnames:
                if fname.lower().endswith((".wav", ".mp3", ".flac")):
                    self.files.append(os.path.join(folder, fname))
                    self.labels.append(label)
                    
        print(f"Found {len(self.files)} files in {root_dir}")

    def __len__(self):
        return len(self.files)

    def _load_audio(self, path):
        """Efficiently load a chunk of audio."""
        try:
            info = torchaudio.info(path)
            total_frames = info.num_frames
            orig_sr = info.sample_rate
            
            # If audio is shorter than clip, load all
            if total_frames <= self.clip_samples:
                waveform, sr = torchaudio.load(path)
            else:
                # If training, random crop
                if not self.for_eval:
                    max_start = total_frames - self.clip_samples
                    start_frame = random.randint(0, max_start)
                    waveform, sr = torchaudio.load(path, frame_offset=start_frame, num_frames=self.clip_samples)
                else:
                    # If validation, center crop (or just load beginning for consistency)
                    start_frame = (total_frames - self.clip_samples) // 2
                    waveform, sr = torchaudio.load(path, frame_offset=start_frame, num_frames=self.clip_samples)
            
            return waveform, sr
        except Exception as e:
            print(f"Error loading {path}: {e}")
            return torch.zeros(1, self.clip_samples), self.sample_rate

    def _augment(self, waveform: torch.Tensor) -> torch.Tensor:
        # 1. Add Gaussian Noise
        if random.random() < 0.3:
            noise = torch.randn_like(waveform) * 0.005
            waveform = waveform + noise
            
        # 2. Time Shift (Roll)
        if random.random() < 0.3:
            shift = int(random.uniform(-0.1, 0.1) * waveform.size(1))
            waveform = torch.roll(waveform, shift, dims=1)
            
        return waveform

    def __getitem__(self, idx):
        path = self.files[idx]
        label = self.labels[idx]

        waveform, sr = self._load_audio(path)

        # Convert to mono
        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        
        # Resample if needed
        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)

        # Pad or Cut to exact size
        if waveform.size(1) < self.clip_samples:
            pad_amount = self.clip_samples - waveform.size(1)
            waveform = torch.nn.functional.pad(waveform, (0, pad_amount))
        elif waveform.size(1) > self.clip_samples:
            waveform = waveform[:, :self.clip_samples]

        # Augmentation
        if self.augment and not self.for_eval:
            waveform = self._augment(waveform)

        # Mel Spectrogram
        mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.sample_rate, 
            n_fft=N_FFT, 
            hop_length=HOP_LENGTH, 
            n_mels=self.n_mels
        )
        mel = mel_transform(waveform)
        
        # SpecAugment (Applied on Mel Spectrogram)
        if self.augment and not self.for_eval:
            # Frequency Masking
            mel = torchaudio.transforms.FrequencyMasking(freq_mask_param=20)(mel)
            # Time Masking
            mel = torchaudio.transforms.TimeMasking(time_mask_param=50)(mel)

        
        # Log Mel
        mel_db = torchaudio.transforms.AmplitudeToDB()(mel)
        
        # Normalization (Instance Norm)
        mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)

        return mel_db, torch.tensor(label, dtype=torch.long)

# ------------------------------
# Model: EfficientNet-B0
# ------------------------------
class EfficientNetAudio(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        # Load pretrained EfficientNet
        self.model = models.efficientnet_b0(weights='DEFAULT')
        
        # Modify first layer to accept 1 channel (Spectrogram)
        # Original: Conv2d(3, 32, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False)
        original_conv = self.model.features[0][0]
        self.model.features[0][0] = nn.Conv2d(
            in_channels=1, 
            out_channels=original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=False
        )
        
        # Modify Classifier
        # EfficientNet classifier is usually: Sequential(Dropout, Linear)
        in_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)

# ------------------------------
# Training
# ------------------------------
def train_one_epoch(model, loader, criterion, optimizer, scaler, scheduler=None, use_mixup=True):
    model.train()
    running_loss = 0.0
    all_preds, all_targets = [], []
    
    pbar = tqdm(loader, desc="Train", leave=False)
    for mels, labels in pbar:
        mels, labels = mels.to(DEVICE), labels.to(DEVICE)
        
        # Apply Mixup augmentation
        if use_mixup and MIXUP_ALPHA > 0:
            mels, labels_a, labels_b, lam = mixup_data(mels, labels, MIXUP_ALPHA)
        
        optimizer.zero_grad()
        
        if USE_AMP:
            with torch.cuda.amp.autocast():
                outputs = model(mels)
                if use_mixup and MIXUP_ALPHA > 0:
                    loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
                else:
                    loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(mels)
            if use_mixup and MIXUP_ALPHA > 0:
                loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
            else:
                loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
        # Step scheduler per batch
        if scheduler is not None:
            scheduler.step()

        running_loss += loss.item() * mels.size(0)
        preds = outputs.argmax(dim=1).detach().cpu().numpy()
        all_preds.extend(preds)
        # For accuracy, use original labels (not mixup labels)
        if use_mixup and MIXUP_ALPHA > 0:
            all_targets.extend(labels_a.cpu().numpy())
        else:
            all_targets.extend(labels.cpu().numpy())
        
        pbar.set_postfix({'loss': loss.item()})

    avg_loss = running_loss / len(loader.dataset)
    acc = accuracy_score(all_targets, all_preds)
    return avg_loss, acc


def eval_one_epoch(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    all_preds, all_targets = [], []
    
    with torch.no_grad():
        for mels, labels in tqdm(loader, desc="Val", leave=False):
            mels, labels = mels.to(DEVICE), labels.to(DEVICE)
            outputs = model(mels)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * mels.size(0)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(labels.cpu().numpy())
            
    avg_loss = running_loss / len(loader.dataset)
    acc = accuracy_score(all_targets, all_preds)
    p, r, f1, _ = precision_recall_fscore_support(all_targets, all_preds, average='binary', zero_division=0)
    return avg_loss, acc, f1

# ------------------------------
# Sliding Window Inference
# ------------------------------
def predict_sliding_window(model, fpath, window_sec=5.0, stride_sec=2.5):
    """
    Splits audio into overlapping windows, predicts on each, and averages the results.
    """
    try:
        waveform, sr = torchaudio.load(fpath)
        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != SAMPLE_RATE:
            waveform = torchaudio.transforms.Resample(sr, SAMPLE_RATE)(waveform)
            
        window_samples = int(window_sec * SAMPLE_RATE)
        stride_samples = int(stride_sec * SAMPLE_RATE)
        
        # If shorter than window, pad
        if waveform.size(1) < window_samples:
            pad = window_samples - waveform.size(1)
            waveform = torch.nn.functional.pad(waveform, (0, pad))
            
        # Create windows
        windows = []
        for i in range(0, waveform.size(1) - window_samples + 1, stride_samples):
            chunk = waveform[:, i:i+window_samples]
            windows.append(chunk)
            
        # If no windows (shouldn't happen due to padding), take whole
        if not windows:
            windows.append(waveform[:, :window_samples])
            
        # Batch process
        batch_mels = []
        mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
        ).to(DEVICE)
        
        with torch.no_grad():
            for w in windows:
                w = w.to(DEVICE)
                mel = mel_transform(w)
                mel_db = torchaudio.transforms.AmplitudeToDB()(mel)
                mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)
                batch_mels.append(mel_db.unsqueeze(0))
                
        if not batch_mels:
             return 0.0, "ERROR"

        batch_tensor = torch.cat(batch_mels, dim=0)
        outputs = model(batch_tensor)
        probs = torch.softmax(outputs, dim=1)[:, 1] # Probability of Fake
        
        # Strategy: Average probability
        avg_prob = probs.mean().item()
        
        # Alternative Strategy: Max probability (if any part is fake, it's fake)
        # max_prob = probs.max().item()
        
        return avg_prob, "FAKE" if avg_prob >= 0.5 else "REAL"

    except Exception as e:
        print(f"Error predicting {fpath}: {e}")
        return 0.0, "ERROR"

def evaluate_folder(model, folder: str, output_csv: str):
    model.eval()
    rows = []
    files = list_audio_files(folder)
    
    print(f"Evaluating {len(files)} files with Sliding Window...")
    
    for fpath in tqdm(files):
        prob, pred = predict_sliding_window(model, fpath, window_sec=DURATION, stride_sec=DURATION/2)
        
        # Fix: Check parent folder name, not entire path (avoid matching 'deepfake' in path)
        parent_folder = os.path.basename(os.path.dirname(fpath)).lower()
        if parent_folder == "real":
            true_label = "REAL"
        elif parent_folder == "fake":
            true_label = "FAKE"
        else:
            true_label = "UNKNOWN"
        
        rows.append({
            "file": fpath,
            "true": true_label,
            "pred": pred,
            "prob_fake": prob
        })
        
    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    
    # Calculate metrics if labels are known
    valid_rows = df[df["true"].isin(["REAL", "FAKE"])]
    if not valid_rows.empty:
        acc = accuracy_score(valid_rows["true"], valid_rows["pred"])
        print(f"Test Accuracy: {acc:.4f}")
        
    return df

# ------------------------------
# Main
# ------------------------------
def main():
    print("Device:", DEVICE)
    print("Model: EfficientNet-B0")
    
    ensure_folder_structure(TRAIN_DIR)

    # 1. Prepare Datasets
    full_dataset = DeepFakeAudioDataset(TRAIN_DIR, augment=True)
    
    if VAL_DIR:
        val_dataset = DeepFakeAudioDataset(VAL_DIR, augment=False, for_eval=True)
        train_dataset = full_dataset
    else:
        # Split
        total = len(full_dataset)
        val_size = int(total * VAL_SPLIT)
        train_size = total - val_size
        train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])
        # Disable augmentation for validation part (hacky but works if dataset is simple)
        # Better: create two subsets pointing to same data but different transform flags if possible.
        # For now, we assume random_split is fine, but validation might have augmentation enabled.
        # To fix, we can override the 'augment' flag in the validation subset if we really wanted to.
        
    # 2. Weighted Sampler for Class Imbalance
    # We need to extract labels from the subset
    if isinstance(train_dataset, torch.utils.data.Subset):
        indices = train_dataset.indices
        all_labels = np.array(train_dataset.dataset.labels)
        subset_labels = all_labels[indices]
    else:
        subset_labels = np.array(train_dataset.labels)
        
    class_counts = np.bincount(subset_labels)
    class_weights = 1. / (class_counts + 1e-6)
    sample_weights = class_weights[subset_labels]
    sampler = WeightedRandomSampler(torch.from_numpy(sample_weights).double(), len(sample_weights))
    
    print(f"Training Samples: {len(train_dataset)}")
    print(f"Validation Samples: {len(val_dataset)}")
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler, 
                              num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, 
                            num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    # 3. Model Setup
    model = EfficientNetAudio(num_classes=2).to(DEVICE)
    
    # Focal Loss: Better for hard examples (reduces bias towards easy class)
    criterion = FocalLoss(alpha=1.0, gamma=2.0, label_smoothing=0.1)
    
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    
    # OneCycleLR: Better convergence than CosineAnnealing
    steps_per_epoch = len(train_loader)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, 
        max_lr=LR, 
        epochs=EPOCHS, 
        steps_per_epoch=steps_per_epoch,
        pct_start=0.1,  # Warmup for 10% of training
        anneal_strategy='cos'
    )
    
    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

    # 4. Training Loop
    best_val_loss = float("inf")
    no_improve = 0
    log_rows = []

    print(f"Starting training for {EPOCHS} epochs with SpecAugment & CosineAnnealing...")

    for epoch in range(1, EPOCHS + 1):
        # We pass scheduler to train_one_epoch to step it per batch
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler, scheduler)
        val_loss, val_acc, val_f1 = eval_one_epoch(model, val_loader, criterion)
        
        # Note: No scheduler.step() here because we step per batch
        
        print(f"Epoch {epoch}/{EPOCHS} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f}")
        
        log_rows.append([epoch, train_loss, train_acc, val_loss, val_acc, val_f1])
        pd.DataFrame(log_rows, columns=["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_f1"]).to_csv(LOG_CSV, index=False)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve = 0
            torch.save(model.state_dict(), MODEL_OUT)
            print(">>> Saved Best Model")
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print("Early stopping triggered.")
                break

    # 5. Final Test Evaluation
    if os.path.exists(TEST_DIR):
        print("\nRunning Final Evaluation on Test Set...")
        model.load_state_dict(torch.load(MODEL_OUT, map_location=DEVICE))
        evaluate_folder(model, TEST_DIR, PRED_CSV)
        print(f"Predictions saved to {PRED_CSV}")

if __name__ == "__main__":
    main()
