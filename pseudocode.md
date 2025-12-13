# 🎭 DeepFake Detection System - Pseudocode
## Complete Implementation Documentation

> **Note:** Image uses **MobileNet_V2** (99.42%), Video & Audio use **EfficientNet-B0**.

---

## 1️⃣ Image & Video Detection Pseudocode

```
ALGORITHM ImageVideoDeepfakeDetection

// ============ CONFIGURATION ============
CONSTANTS:
    IMAGE_SIZE = 224
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]

// ============ INITIALIZATION ============
FUNCTION Initialize():
    device = GPU IF cuda_available ELSE CPU
    
    // Load MobileNet_V2 from torchvision
    model = MobileNet_V2(pretrained=False)
    model.classifier = Sequential(
        Dropout(0.4),
        Linear(1280, 256),
        ReLU(),
        BatchNorm1d(256),
        Dropout(0.3),
        Linear(256, 2)  // 2 classes: FAKE, REAL
    )
    model.load_weights("best_model.pth")  // 99.42% accuracy
    model.to(device)
    model.set_mode(EVALUATION)
    
    face_cascade = LoadHaarCascade("haarcascade_frontalface_default.xml")
    
    RETURN model, face_cascade

// ============ FACE DETECTION ============
FUNCTION DetectFaces(image):
    gray = ConvertToGrayscale(image)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    RETURN faces

// ============ PREPROCESSING ============
FUNCTION PreprocessFace(face_image):
    face_resized = Resize(face_image, (IMAGE_SIZE, IMAGE_SIZE))
    tensor = ToTensor(face_resized)
    tensor = Normalize(tensor, mean=MEAN, std=STD)
    RETURN tensor.unsqueeze(0)

// ============ PREDICTION ============
FUNCTION Predict(model, face_tensor):
    WITH no_gradients:
        output = model(face_tensor)
        probs = Softmax(output, dim=1)
        pred_class = ArgMax(probs).item()
        confidence = probs[0][pred_class].item()
        
        // class 0 = FAKE, class 1 = REAL
        IF pred_class == 0:
            RETURN "FAKE", confidence * 100
        ELSE:
            RETURN "REAL", confidence * 100

// ============ IMAGE ANALYSIS ============
FUNCTION AnalyzeImage(image_path):
    model, face_cascade = Initialize()
    image = LoadImage(image_path)
    faces = DetectFaces(image)
    
    IF length(faces) == 0:
        RETURN "No face detected", 0
    
    (x, y, w, h) = faces[0]
    face_crop = CropImage(image, x, y, w, h)
    tensor = PreprocessFace(face_crop)
    prediction, confidence = Predict(model, tensor)
    
    RETURN prediction, confidence

// ============ VIDEO ANALYSIS ============
FUNCTION AnalyzeVideo(video_path, skip_interval=10):
    model, face_cascade = Initialize()
    video = OpenVideo(video_path)
    
    predictions = []
    frame_count = 0
    
    WHILE video.hasFrames():
        frame = video.readFrame()
        frame_count++
        
        IF frame_count MOD skip_interval != 0:
            CONTINUE
        
        faces = DetectFaces(frame)
        IF length(faces) > 0:
            (x, y, w, h) = faces[0]
            face = CropImage(frame, x, y, w, h)
            tensor = PreprocessFace(face)
            _, prob = Predict(model, tensor)
            APPEND prob TO predictions
    
    IF length(predictions) > 0:
        avg_prob = Average(predictions)
        IF avg_prob >= 50:
            RETURN "FAKE", avg_prob
        ELSE:
            RETURN "REAL", 100 - avg_prob
    
    RETURN "UNKNOWN", 0

END ALGORITHM
```

---

## 2️⃣ Audio Detection Pseudocode

```
ALGORITHM AudioDeepfakeDetection

// ============ CONFIGURATION ============
CONSTANTS:
    SAMPLE_RATE = 16000
    DURATION = 5.0
    CLIP_SAMPLES = SAMPLE_RATE * DURATION
    N_MELS = 128
    N_FFT = 1024
    HOP_LENGTH = 512

// ============ MODEL CLASS ============
CLASS EfficientNetAudio:
    FUNCTION __init__(num_classes=2):
        self.model = EfficientNetB0(pretrained=True)
        
        // Modify input: 3 channels → 1 channel
        self.model.features[0][0] = Conv2d(
            in_channels=1, out_channels=32,
            kernel_size=3, stride=2, padding=1
        )
        
        // Modify output: 1000 → 2 classes
        self.model.classifier[1] = Linear(1280, num_classes)
    
    FUNCTION forward(x):
        RETURN self.model(x)

// ============ INITIALIZATION ============
FUNCTION Initialize():
    device = GPU IF cuda_available ELSE CPU
    model = EfficientNetAudio(num_classes=2)
    model.load_weights("best_audio_model_efficientnet.pth")
    model.to(device)
    model.set_mode(EVALUATION)
    RETURN model

// ============ AUDIO LOADING ============
FUNCTION LoadAudio(audio_path):
    waveform, sr = torchaudio.load(audio_path)
    
    IF waveform.channels > 1:
        waveform = Mean(waveform, dim=0, keepdim=True)
    
    IF sr != SAMPLE_RATE:
        waveform = Resample(waveform, sr, SAMPLE_RATE)
    
    RETURN waveform

// ============ MEL SPECTROGRAM ============
FUNCTION ExtractMelSpectrogram(waveform):
    mel = MelSpectrogram(waveform, 
        sample_rate=SAMPLE_RATE,
        n_fft=N_FFT, 
        hop_length=HOP_LENGTH, 
        n_mels=N_MELS
    )
    mel_db = AmplitudeToDB(mel)
    mel_normalized = (mel_db - Mean(mel_db)) / (Std(mel_db) + 1e-6)
    RETURN mel_normalized

// ============ SLIDING WINDOW ============
FUNCTION SlidingWindowPredict(model, audio_path):
    waveform = LoadAudio(audio_path)
    
    window_samples = INT(5.0 * SAMPLE_RATE)
    stride_samples = INT(2.5 * SAMPLE_RATE)
    
    // Pad if too short
    IF waveform.length < window_samples:
        waveform = Pad(waveform, window_samples - waveform.length)
    
    probabilities = []
    
    FOR i FROM 0 TO waveform.length - window_samples STEP stride_samples:
        chunk = waveform[:, i : i + window_samples]
        mel = ExtractMelSpectrogram(chunk)
        
        WITH no_gradients:
            output = model(mel.unsqueeze(0))
            probs = Softmax(output, dim=1)
            fake_prob = probs[0][1].item()
            APPEND fake_prob TO probabilities
    
    RETURN Average(probabilities)

// ============ MAIN FUNCTION ============
FUNCTION AnalyzeAudio(audio_path):
    model = Initialize()
    probability = SlidingWindowPredict(model, audio_path)
    
    IF probability >= 0.5:
        RETURN "FAKE", probability * 100
    ELSE:
        RETURN "REAL", (1 - probability) * 100

END ALGORITHM
```

---

## 3️⃣ Training Pseudocode

```
ALGORITHM TrainEfficientNetModel

// ============ FOR IMAGE/VIDEO ============
FUNCTION TrainImageVideoModel():
    // Dataset - 140K Real vs Fake (Balanced)
    train_data = ImageFolder(train_dir, transform=augmentations)
    val_data = ImageFolder(val_dir, transform=normalize_only)
    
    // Model - MobileNet_V2
    model = MobileNet_V2(pretrained=True)
    model.classifier = Sequential(
        Dropout(0.4), Linear(1280, 256), ReLU(), BatchNorm1d(256),
        Dropout(0.3), Linear(256, 2)
    )
    
    // Training setup
    criterion = CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, patience=2)
    scaler = GradScaler()  // Mixed precision
    
    // Training loop
    FOR epoch FROM 1 TO 8:
        // Train
        FOR batch IN train_loader:
            WITH autocast():
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        
        // Validate
        val_loss = Evaluate(model, val_loader)
        scheduler.step(val_loss)
        
        // Early stopping
        IF no_improvement_for(5 epochs):
            BREAK
    
    SaveModel(model, "best_model.pth")  // 99.42% accuracy

// ============ FOR AUDIO ============
FUNCTION TrainAudioModel():
    // Dataset with weighted sampler
    dataset = AudioDataset(train_dir)
    sampler = WeightedRandomSampler(class_weights)
    
    // Model
    model = EfficientNetAudio(num_classes=2)
    
    // Training setup
    criterion = FocalLoss(gamma=2.0, label_smoothing=0.1)
    optimizer = AdamW(model.parameters(), lr=1e-3)
    scheduler = OneCycleLR(optimizer, max_lr=1e-3)
    
    // Training loop
    FOR epoch FROM 1 TO 15:
        FOR batch IN train_loader:
            // Apply Mixup
            mixed_x, y_a, y_b, lam = Mixup(x, y, alpha=0.2)
            
            WITH autocast():
                outputs = model(mixed_x)
                loss = lam * criterion(outputs, y_a) + (1-lam) * criterion(outputs, y_b)
            
            loss.backward()
            optimizer.step()
            scheduler.step()
        
        // Validate
        val_loss = Evaluate(model, val_loader)
        
        // Early stopping
        IF no_improvement_for(8 epochs):
            BREAK
    
    SaveModel(model, "best_audio_model_efficientnet.pth")

END ALGORITHM
```

---

## 4️⃣ Streamlit App Pseudocode

```
ALGORITHM StreamlitApp

FUNCTION Main():
    // Initialize
    device = GPU IF available ELSE CPU
    image_video_model = LoadModel("best_model.pth")  // MobileNet_V2 - 99.42%
    audio_model = LoadModel("best_audio_model_efficientnet.pth")
    face_cascade = LoadHaarCascade()
    
    // UI
    DisplayTitle("🎭 DeepFake AI Detector")
    mode = DisplayModeButtons(["Image", "Video", "Audio"])
    uploaded_file = FileUploader(mode)
    
    IF uploaded_file:
        ShowProgressBar()
        
        IF mode == "Image":
            result = AnalyzeImage(uploaded_file, image_video_model)
        ELSE IF mode == "Video":
            result = AnalyzeVideo(uploaded_file, image_video_model)
        ELSE IF mode == "Audio":
            result = AnalyzeAudio(uploaded_file, audio_model)
        
        // Display result
        IF result.prediction == "FAKE":
            DisplayRedCard("🚨 FAKE", result.confidence)
        ELSE:
            DisplayGreenCard("✅ REAL", result.confidence)

END ALGORITHM
```

---

## Summary

| Component | Model | Training File | Weights File |
|-----------|-------|---------------|--------------|
| Image | MobileNet_V2 | train_images.py | best_model.pth (99.42%) |
| Video | EfficientNet-B0 | train_videos.py | faceforensics_final.pth |
| Audio | EfficientNet-B0 | train_audio.py | best_audio_model_efficientnet.pth |
