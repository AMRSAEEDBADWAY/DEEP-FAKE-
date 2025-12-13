# 🎭 DeepFake Detection System - Flowcharts
## Complete System Flow Diagrams

---

## 1️⃣ Main System Flowchart

```mermaid
flowchart TD
    A[🚀 Start Application] --> B[Load Detection Models]
    B --> B1[MobileNet_V2 for Images - 99.42%]
    B --> B2[EfficientNet-B0 for Videos]
    B --> B3[EfficientNet-B0 for Audio]
    B1 --> C[Initialize Streamlit UI]
    B2 --> C
    B3 --> C
    C --> D{User Selects Mode}
    
    D -->|📷 Image| E[Image Detection]
    D -->|🎬 Video| F[Video Detection]
    D -->|🎤 Audio| G[Audio Detection]
    
    E --> H[Display Result]
    F --> H
    G --> H
    
    H --> I{Upload Another?}
    I -->|Yes| D
    I -->|No| J[🏁 End]
```

---

## 2️⃣ Image Detection Flowchart

```mermaid
flowchart TD
    A[📷 Upload Image] --> B[Load Image File]
    B --> C[Detect Faces - Haar Cascade]
    C --> D{Face Found?}
    
    D -->|No| E[⚠️ No Face Detected]
    D -->|Yes| F[Crop Face Region]
    
    F --> G[Resize to 224x224]
    G --> H[Normalize - ImageNet Stats]
    H --> I[🧠 EfficientNet-B0 Model]
    
    I --> J[Sigmoid Activation]
    J --> K{Probability >= 0.5?}
    
    K -->|Yes| L[🚨 FAKE]
    K -->|No| M[✅ REAL]
    
    L --> N[Draw Red Bounding Box]
    M --> O[Draw Green Bounding Box]
    
    N --> P[Display Result with Confidence]
    O --> P
    E --> P
```

---

## 3️⃣ Video Detection Flowchart

```mermaid
flowchart TD
    A[🎬 Upload Video] --> B[Open Video File]
    B --> C[Get Video Properties]
    C --> D[Set Frame Skip Interval]
    
    D --> E[Initialize Frame Counter]
    E --> F{More Frames?}
    
    F -->|No| G[Calculate Average Probability]
    F -->|Yes| H[Extract Frame]
    
    H --> I[Detect Faces in Frame]
    I --> J{Face Detected?}
    
    J -->|No| K[Skip Frame]
    J -->|Yes| L[Crop and Resize to 224x224]
    
    L --> M[Normalize - ImageNet Stats]
    M --> N[🧠 EfficientNet-B0 Model]
    N --> O[Sigmoid Activation]
    O --> P[Store Prediction]
    P --> Q[Draw Bounding Box on Frame]
    
    Q --> R[Increment Counter]
    K --> R
    R --> F
    
    G --> S{Average >= 0.5?}
    S -->|Yes| T[🚨 VIDEO IS FAKE]
    S -->|No| U[✅ VIDEO IS REAL]
    
    T --> V[Display Processed Video]
    U --> V
```

---

## 4️⃣ Audio Detection Flowchart

```mermaid
flowchart TD
    A[🎤 Upload Audio] --> B[Load Audio Waveform]
    B --> C[Resample to 16kHz]
    C --> D[Convert to Mono]
    D --> E[Pad/Crop to Fixed Duration]
    
    E --> F[Create Sliding Windows]
    F --> G[Window: 5s, Stride: 2.5s]
    
    G --> H[Initialize Window List]
    H --> I{More Windows?}
    
    I -->|No| J[Average All Probabilities]
    I -->|Yes| K[Extract Window Segment]
    
    K --> L[Compute Mel Spectrogram]
    L --> M[Convert to Decibels]
    M --> N[Normalize Spectrogram]
    N --> O[🧠 EfficientNet-B0 Model]
    O --> P[Softmax - Get FAKE Probability]
    P --> Q[Store Probability]
    Q --> I
    
    J --> R{Average >= 0.5?}
    R -->|Yes| S[🚨 AUDIO IS FAKE]
    R -->|No| T[✅ AUDIO IS REAL]
    
    S --> U[Display Result]
    T --> U
```

---

## 5️⃣ Model Training Flowchart

```mermaid
flowchart TD
    A[🎯 Start Training] --> B[Load Dataset]
    B --> C[Split: Train/Validation]
    C --> D[Apply Data Augmentation]
    D --> E[Create DataLoaders]
    
    E --> F[Initialize MobileNet_V2 - Pretrained]
    F --> G[Modify Classifier: 2 Classes]
    G --> H[Set Loss Function]
    
    H --> I[epoch = 1]
    I --> J{epoch <= max_epochs?}
    
    J -->|No| K[💾 Save Final Model]
    J -->|Yes| L[Training Phase]
    
    L --> M[FOR each batch]
    M --> N[Forward Pass with AMP]
    N --> O[Calculate Loss]
    O --> P[Backward Pass]
    P --> Q[Update Weights]
    Q --> R{More batches?}
    R -->|Yes| M
    R -->|No| S[Validation Phase]
    
    S --> T[Evaluate on Val Set]
    T --> U{Loss Improved?}
    
    U -->|Yes| V[💾 Save Best Model]
    V --> W[Reset Patience]
    
    U -->|No| X[Increment Patience]
    X --> Y{Patience > Limit?}
    Y -->|Yes| Z[⏹️ Early Stopping]
    Y -->|No| W
    
    W --> AA[epoch++]
    AA --> J
    Z --> K
    
    K --> AB[🏁 Training Complete]
```

---

## 6️⃣ Complete System Architecture

```mermaid
flowchart LR
    subgraph Input["📥 Input Layer"]
        A1[Image File]
        A2[Video File]
        A3[Audio File]
    end
    
    subgraph Processing["⚙️ Processing Layer"]
        B1[Face Detection]
        B2[Frame Extraction + Face Detection]
        B3[Audio Preprocessing]
    end
    
    subgraph Features["🔬 Feature Extraction"]
        C1[Resize 224x224 + Normalize]
        C2[Resize 224x224 + Normalize]
        C3[Mel Spectrogram 128 bins]
    end
    
    subgraph Models["🧠 Deep Learning Models"]
        D1[MobileNet_V2 - Images - 99.42%]
        D1b[EfficientNet-B0 - Videos]
        D2[EfficientNet-B0 - Audio]
    end
    
    subgraph Output["📤 Output"]
        E1[REAL / FAKE]
    end
    
    A1 --> B1 --> C1 --> D1 --> E1
    A2 --> B2 --> C2 --> D1
    A3 --> B3 --> C3 --> D2 --> E1
```

---

## 7️⃣ Streamlit App User Flow

```mermaid
flowchart TD
    A[🌐 Open Web App] --> B[Display Main Interface]
    B --> C[Show Mode Selection]
    
    C --> D[📷 Image]
    C --> E[🎬 Video]
    C --> F[🎤 Audio]
    
    D --> G[Upload File]
    E --> G
    F --> G
    
    G --> H{File Valid?}
    H -->|No| I[Show Error]
    I --> G
    
    H -->|Yes| J[Process with MobileNet_V2 / EfficientNet-B0]
    J --> K{Result?}
    
    K -->|FAKE| L[🔴 Display FAKE]
    K -->|REAL| M[🟢 Display REAL]
    
    L --> N[Show Confidence %]
    M --> N
    N --> O[Display Media]
```
