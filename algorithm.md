# 🎭 DeepFake Detection System - Algorithm
## Complete Project Documentation

---

## System Overview

| Component | Model | Accuracy | Purpose |
|-----------|-------|----------|---------|
| **Image Detection** | MobileNet_V2 | 99.42% | Detect fake face images |
| **Video Detection** | EfficientNet-B0 | ~95% | Detect fake videos (frame-by-frame) |
| **Audio Detection** | EfficientNet-B0 | 95%+ | Detect synthetic/cloned audio |
| **Web Interface** | Streamlit | - | User-friendly detection app |

> **Note:** Image uses **MobileNet_V2** (99.42%), Video & Audio use **EfficientNet-B0**.

---

## 1️⃣ Image & Video Detection Algorithm

### Input
- Image file (JPG, PNG) OR Video file (MP4, AVI, MOV)

### Output
- Classification: REAL or FAKE
- Confidence percentage

### Algorithm Steps

```
ALGORITHM ImageVideoDeepfakeDetection

Step 1: INITIALIZATION
    1.1 Load pretrained MobileNet_V2 model (from torchvision)
    1.2 Modify classifier for 2-class classification (FAKE/REAL)
    1.3 Load trained weights from "best_model.pth" (99.42% accuracy)
    1.4 Set device (GPU if available, else CPU)
    1.5 Initialize Haar Cascade face detector

Step 2: PREPROCESSING (For Images)
    2.1 Read input image
    2.2 Detect faces using Haar Cascade
    2.3 Crop detected face region
    2.4 Resize to 224 × 224 pixels
    2.5 Normalize using ImageNet stats:
        - mean = [0.485, 0.456, 0.406]
        - std = [0.229, 0.224, 0.225]

Step 3: PREPROCESSING (For Videos)
    3.1 Open video file
    3.2 Get video properties (FPS, total frames)
    3.3 Set frame skip interval (every Nth frame)
    3.4 FOR each selected frame:
        - Extract frame
        - Detect faces using Haar Cascade
        - Crop and resize face to 224 × 224
        - Normalize using ImageNet stats

Step 4: PREDICTION
    4.1 Pass preprocessed face(s) through MobileNet_V2
    4.2 Apply Softmax activation (2 classes)
    4.3 IF Class 0 (fake) > Class 1 (real): Classify as FAKE
    4.4 ELSE: Classify as REAL
    4.5 For videos: Average all frame predictions

Step 5: TRAINING (MobileNet_V2)
    5.1 Dataset: 140K Real vs Fake Faces (Balanced 1:1)
    5.2 Augmentations:
        - Random horizontal flip
        - Random rotation (±15°)
        - Color jitter
        - Random affine
        - Random grayscale
    5.3 Loss Function: CrossEntropyLoss
    5.4 Optimizer: AdamW (lr=1e-4, weight_decay=1e-4)
    5.5 Scheduler: ReduceLROnPlateau
    5.6 Mixed Precision Training (AMP)
    5.7 Early Stopping (patience=5)
    5.8 Final Accuracy: 99.42%

END ALGORITHM
```

---

## 2️⃣ Audio Detection Algorithm

### Input
- Audio file (WAV, MP3, FLAC)

### Output
- Classification: REAL or FAKE
- Confidence percentage

### Algorithm Steps

```
ALGORITHM AudioDeepfakeDetection

Step 1: INITIALIZATION
    1.1 Load pretrained EfficientNet-B0 model
    1.2 Modify input layer for 1 channel (spectrogram)
    1.3 Modify output layer for 2 classes (Real/Fake)
    1.4 Load trained weights from "best_audio_model_efficientnet.pth"

Step 2: AUDIO PREPROCESSING
    2.1 Load audio waveform
    2.2 Resample to 16000 Hz
    2.3 Convert stereo to mono
    2.4 Crop or pad to 5 seconds
    2.5 Apply augmentations (training only):
        - Add Gaussian noise (p=0.3)
        - Time shift (p=0.3)

Step 3: FEATURE EXTRACTION
    3.1 Compute Mel Spectrogram:
        - n_mels = 128
        - n_fft = 1024
        - hop_length = 512
    3.2 Apply SpecAugment (training only):
        - Frequency masking (20 bands)
        - Time masking (50 frames)
    3.3 Convert to decibels (dB scale)
    3.4 Normalize: (x - mean) / std

Step 4: PREDICTION (Sliding Window)
    4.1 Split audio into 5-second windows
    4.2 Use 2.5-second stride (50% overlap)
    4.3 FOR each window:
        - Extract Mel spectrogram
        - Pass through model
        - Get probability of FAKE
    4.4 Average all window probabilities
    4.5 IF average >= 0.5: Return FAKE
    4.6 ELSE: Return REAL

Step 5: TRAINING
    5.1 Loss Function: Focal Loss (gamma=2.0, label_smoothing=0.1)
    5.2 Augmentation: Mixup (alpha=0.2)
    5.3 Sampler: WeightedRandomSampler for class balance
    5.4 Scheduler: OneCycleLR
    5.5 Mixed Precision Training (AMP)
    5.6 Early Stopping (patience=8)

END ALGORITHM
```

---

## 3️⃣ Web Application Algorithm (Streamlit)

```
ALGORITHM StreamlitDeepfakeApp

Step 1: INITIALIZATION
    1.1 Load EfficientNet-B0 model for Image/Video
    1.2 Load EfficientNet-B0 model for Audio
    1.3 Initialize Haar Cascade face detector
    1.4 Set up Streamlit UI

Step 2: USER INTERACTION
    2.1 User selects mode (Image/Video/Audio)
    2.2 User uploads file
    2.3 Validate file type

Step 3: PROCESSING
    IF mode == "Image":
        - Detect face → Predict → Display result
    IF mode == "Video":
        - Extract frames → Detect faces → Predict each → Aggregate
    IF mode == "Audio":
        - Sliding window → Mel spectrogram → Predict → Average

Step 4: DISPLAY RESULTS
    4.1 Show prediction (REAL/FAKE)
    4.2 Show confidence percentage
    4.3 Color code: Green=REAL, Red=FAKE

END ALGORITHM
```

---

## Key Techniques Summary

| Technique | Purpose | Used In |
|-----------|---------|---------|
| **MobileNet_V2** | Base architecture for Image/Video | Image/Video |
| **EfficientNet-B0** | Base architecture for Audio | Audio |
| **Transfer Learning** | Use ImageNet pretrained weights | All |
| **Mel Spectrogram** | Convert audio to visual features | Audio |
| **SpecAugment** | Audio data augmentation | Audio |
| **Mixup** | Training regularization | Audio |
| **Focal Loss** | Handle class imbalance | Audio |
| **CrossEntropyLoss** | Multi-class classification | Image/Video |
| **Haar Cascade** | Face detection | Image/Video |
| **Sliding Window** | Robust audio inference | Audio |
| **Mixed Precision (AMP)** | Faster GPU training | All |
| **Early Stopping** | Prevent overfitting | All |

---

## Data Flow

```
Input File → Preprocessing → Feature Extraction → MobileNet_V2/EfficientNet-B0 → Softmax → REAL/FAKE
```
