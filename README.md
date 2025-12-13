# 🎭 DeepFake AI Detector

Advanced Multi-Modal DeepFake Detection System using Deep Learning.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 🚀 Features

- **📷 Image Detection** - Detect fake face images using EfficientNet-B0
- **🎬 Video Analysis** - Frame-by-frame video analysis with face tracking
- **🎙️ Audio Verification** - Detect synthetic/cloned audio using Mel Spectrograms
- **⚡ Real-time Processing** - Fast inference with GPU acceleration
- **🎨 Modern UI** - Beautiful, animated interface with glassmorphism design

## 🛠️ Technology Stack

| Component | Technology |
|-----------|------------|
| **Frontend** | Streamlit |
| **ML Framework** | PyTorch |
| **Image/Video Model** | EfficientNet-B0 (timm) |
| **Audio Model** | EfficientNet-B0 + Mel Spectrogram |
| **Face Detection** | OpenCV Haar Cascade |

## 📦 Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/deepfake-detector.git
cd deepfake-detector

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

## 🔧 Model Files

Models are automatically downloaded from Hugging Face Hub on first run:
- `faceforensics_final.pth` - Image/Video detection model
- `best_audio_model_efficientnet.pth` - Audio detection model

## 📊 Model Performance

| Model | Accuracy | Dataset |
|-------|----------|---------|
| Image/Video | ~92% | FaceForensics++ |
| Audio | ~90% | Custom Audio Dataset |

## 🎯 Usage

1. Open the app in your browser
2. Select detection mode (Image, Video, or Audio)
3. Upload your file
4. View the analysis results with confidence scores

## 📝 License

MIT License - Feel free to use and modify!

## 👨‍💻 Author

Built with ❤️ using PyTorch and Streamlit
