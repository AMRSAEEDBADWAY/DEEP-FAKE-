# app_streamlit_deepfake.py
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import cv2
import numpy as np
import tempfile
import os
import time
import base64
from pathlib import Path

# -------------------------
# تكوين الصفحة
# -------------------------
st.set_page_config(
    page_title="DeepFake AI Detector",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# استيراد torchaudio للصوت
try:
    import torchaudio
    TORCHAUDIO_AVAILABLE = True
except ImportError:
    TORCHAUDIO_AVAILABLE = False

# Custom CSS للواجهة الاحترافية المتقدمة
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@400;500;700&display=swap');
    
    /* Animated Background */
    .stApp {
        background: linear-gradient(-45deg, #0f0c29, #302b63, #24243e, #0f0c29);
        background-size: 400% 400%;
        animation: gradientBG 15s ease infinite;
    }
    
    @keyframes gradientBG {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Floating Particles Effect */
    .stApp::before {
        content: '';
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background-image: 
            radial-gradient(circle at 20% 80%, rgba(120, 119, 198, 0.3) 0%, transparent 50%),
            radial-gradient(circle at 80% 20%, rgba(255, 119, 198, 0.2) 0%, transparent 50%),
            radial-gradient(circle at 40% 40%, rgba(120, 219, 255, 0.2) 0%, transparent 40%);
        pointer-events: none;
        z-index: 0;
    }
    
    div.block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        position: relative;
        z-index: 1;
    }
    
    /* Hero Title Container */
    .title-container {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.2) 0%, rgba(118, 75, 162, 0.2) 100%);
        padding: 2.5rem 3rem;
        border-radius: 24px;
        backdrop-filter: blur(20px);
        margin-bottom: 2rem;
        text-align: center;
        border: 2px solid rgba(255,255,255,0.1);
        box-shadow: 
            0 8px 32px rgba(0, 0, 0, 0.4),
            inset 0 0 32px rgba(255, 255, 255, 0.05),
            0 0 60px rgba(102, 126, 234, 0.3);
        position: relative;
        overflow: hidden;
    }
    
    .title-container::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: linear-gradient(
            45deg,
            transparent,
            rgba(255, 255, 255, 0.03),
            transparent
        );
        animation: shimmer 3s infinite;
    }
    
    @keyframes shimmer {
        0% { transform: translateX(-100%) rotate(45deg); }
        100% { transform: translateX(100%) rotate(45deg); }
    }
    
    .title-container h1 {
        font-family: 'Orbitron', sans-serif !important;
        font-size: 3rem !important;
        font-weight: 900 !important;
        background: linear-gradient(90deg, #00d4ff, #7b2ff7, #f107a3, #00d4ff);
        background-size: 300% 300%;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        animation: gradientText 4s ease infinite;
        text-shadow: 0 0 30px rgba(0, 212, 255, 0.5);
        margin-bottom: 0.5rem;
    }
    
    @keyframes gradientText {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Result Boxes with Pulse Animation */
    .result-box {
        padding: 2.5rem;
        border-radius: 20px;
        margin: 1rem 0;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
        font-family: 'Rajdhani', sans-serif;
        position: relative;
        overflow: hidden;
    }
    
    .result-real {
        background: linear-gradient(135deg, #00b09b 0%, #96c93d 100%);
        color: white;
        box-shadow: 
            0 10px 40px rgba(0, 176, 155, 0.4),
            0 0 60px rgba(150, 201, 61, 0.3),
            inset 0 0 30px rgba(255, 255, 255, 0.1);
        animation: pulseReal 2s ease-in-out infinite;
    }
    
    @keyframes pulseReal {
        0%, 100% { box-shadow: 0 10px 40px rgba(0, 176, 155, 0.4), 0 0 60px rgba(150, 201, 61, 0.3); }
        50% { box-shadow: 0 10px 60px rgba(0, 176, 155, 0.6), 0 0 100px rgba(150, 201, 61, 0.5); }
    }
    
    .result-fake {
        background: linear-gradient(135deg, #f5365c 0%, #f56036 100%);
        color: white;
        box-shadow: 
            0 10px 40px rgba(245, 54, 92, 0.4),
            0 0 60px rgba(245, 96, 54, 0.3),
            inset 0 0 30px rgba(255, 255, 255, 0.1);
        animation: pulseFake 1.5s ease-in-out infinite;
    }
    
    @keyframes pulseFake {
        0%, 100% { box-shadow: 0 10px 40px rgba(245, 54, 92, 0.4), 0 0 60px rgba(245, 96, 54, 0.3); }
        50% { box-shadow: 0 10px 60px rgba(245, 54, 92, 0.7), 0 0 100px rgba(245, 96, 54, 0.6); }
    }
    
    .result-box span {
        display: block;
        font-size: 4rem !important;
        font-weight: 900;
        font-family: 'Orbitron', sans-serif;
        text-shadow: 0 0 20px rgba(255,255,255,0.5);
    }
    
    /* Stats Card */
    .stats-card {
        background: linear-gradient(135deg, rgba(255,255,255,0.1) 0%, rgba(255,255,255,0.05) 100%);
        padding: 1.5rem;
        border-radius: 16px;
        backdrop-filter: blur(20px);
        border: 1px solid rgba(255,255,255,0.15);
        margin: 1rem 0;
        box-shadow: 
            0 8px 32px rgba(0, 0, 0, 0.2),
            inset 0 0 20px rgba(255, 255, 255, 0.02);
        font-family: 'Rajdhani', sans-serif;
        color: rgba(255,255,255,0.9);
        transition: all 0.3s ease;
    }
    
    .stats-card:hover {
        transform: translateY(-5px);
        box-shadow: 
            0 15px 40px rgba(0, 0, 0, 0.3),
            0 0 30px rgba(102, 126, 234, 0.2);
    }
    
    /* Glowing Buttons */
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 1rem 2rem;
        font-size: 1.1rem;
        font-weight: 700;
        font-family: 'Rajdhani', sans-serif;
        border-radius: 12px;
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        box-shadow: 
            0 4px 15px rgba(102, 126, 234, 0.4),
            0 0 30px rgba(118, 75, 162, 0.2);
        text-transform: uppercase;
        letter-spacing: 2px;
        position: relative;
        overflow: hidden;
    }
    
    .stButton>button::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(
            90deg,
            transparent,
            rgba(255, 255, 255, 0.2),
            transparent
        );
        transition: left 0.5s;
    }
    
    .stButton>button:hover::before {
        left: 100%;
    }
    
    .stButton>button:hover {
        transform: translateY(-4px) scale(1.02);
        box-shadow: 
            0 10px 30px rgba(102, 126, 234, 0.5),
            0 0 50px rgba(118, 75, 162, 0.4),
            0 0 80px rgba(102, 126, 234, 0.2);
    }
    
    .stButton>button:active {
        transform: translateY(-2px) scale(1.01);
    }
    
    /* Headers */
    h1, h2, h3 {
        color: white !important;
        font-family: 'Orbitron', sans-serif !important;
    }
    
    h2, h3 {
        text-shadow: 0 0 20px rgba(102, 126, 234, 0.5);
    }
    
    /* Progress Bar */
    .stProgress > div > div {
        background: linear-gradient(90deg, #00d4ff, #7b2ff7, #f107a3);
        background-size: 200% 100%;
        animation: progressGlow 2s linear infinite;
        border-radius: 10px;
        box-shadow: 0 0 20px rgba(123, 47, 247, 0.5);
    }
    
    @keyframes progressGlow {
        0% { background-position: 0% 0%; }
        100% { background-position: 200% 0%; }
    }
    
    /* File Uploader */
    .stFileUploader {
        border: 2px dashed rgba(102, 126, 234, 0.5);
        border-radius: 16px;
        padding: 2rem;
        background: rgba(255,255,255,0.03);
        transition: all 0.3s ease;
    }
    
    .stFileUploader:hover {
        border-color: rgba(102, 126, 234, 0.8);
        background: rgba(102, 126, 234, 0.1);
        box-shadow: 0 0 30px rgba(102, 126, 234, 0.2);
    }
    
    /* Sidebar */
    .css-1d391kg, [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(15, 12, 41, 0.95) 0%, rgba(48, 43, 99, 0.95) 100%);
        backdrop-filter: blur(20px);
    }
    
    /* Info/Warning/Error boxes */
    .stAlert {
        border-radius: 12px;
        border: none;
        backdrop-filter: blur(10px);
    }
    
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
    }
    
    /* Mode Selection Buttons Enhancement */
    div[data-testid="column"] .stButton>button {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.3) 0%, rgba(118, 75, 162, 0.3) 100%);
        border: 2px solid rgba(102, 126, 234, 0.5);
        backdrop-filter: blur(10px);
    }
    
    div[data-testid="column"] .stButton>button:hover {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-color: transparent;
    }
    
    /* Metric styling */
    [data-testid="stMetric"] {
        background: rgba(255,255,255,0.05);
        padding: 1rem;
        border-radius: 12px;
        border: 1px solid rgba(255,255,255,0.1);
    }
    
    [data-testid="stMetricValue"] {
        font-family: 'Orbitron', sans-serif !important;
        color: #00d4ff !important;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------
# إعداد الجهاز
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------
# تحميل الموديلات من Hugging Face Hub (للـ Cloud) أو المسار المحلي
# -------------------------
# ⚠️ غيّر هذا لاسم الـ repo الخاص بك على Hugging Face
HF_REPO_ID = "AMRSAEEDBADWEY/deepfake-models"  # ✅ تم تحديد الـ repo

# المسارات المحلية (للتطوير فقط)
LOCAL_IMAGE_MODEL = r"D:\deepfake_env\deepfake_gpu_env\deepfake_detector\best_model.pth"  # موديل MobileNet_V2 الجديد (99.42%)
LOCAL_VIDEO_MODEL = r"D:\deepfake_env\faceforensics_final.pth"  # موديل EfficientNet-B0 القديم للفيديو
LOCAL_AUDIO_MODEL = r"D:\deepfake_env\deepfake_gpu_env\deepfake_detector\OUTPUT\best_audio_model_efficientnet.pth"

@st.cache_resource(show_spinner=False)
def get_model_path(model_name: str, local_path: str) -> str:
    """
    يحاول تحميل الموديل من Hugging Face Hub أولاً، وإذا فشل يستخدم المسار المحلي.
    """
    # أولاً: حاول التحميل من Hugging Face Hub
    try:
        from huggingface_hub import hf_hub_download
        cached_path = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=model_name,
            cache_dir=".model_cache"
        )
        st.sidebar.success(f"✅ Loaded {model_name} from HF Hub")
        return cached_path
    except Exception as e:
        pass  # سيتم التحقق من المسار المحلي
    
    # ثانياً: تحقق من المسار المحلي
    if os.path.exists(local_path):
        st.sidebar.info(f"📁 Using local model: {model_name}")
        return local_path
    
    # ثالثاً: إذا فشل كل شيء
    st.sidebar.error(f"❌ Model not found: {model_name}")
    return local_path

# تحديد مسارات الموديلات - 3 موديلات منفصلة
IMAGE_MODEL_PATH = get_model_path("best_image_model_mobilenet.pth", LOCAL_IMAGE_MODEL)  # MobileNet_V2 - 99.42%
VIDEO_MODEL_PATH = get_model_path("faceforensics_final.pth", LOCAL_VIDEO_MODEL)  # EfficientNet-B0 - القديم
AUDIO_MODEL_PATH = get_model_path("best_audio_model_efficientnet.pth", LOCAL_AUDIO_MODEL)

# -------------------------
# تعريف Audio Model Architecture - EfficientNet-B0 مطابق للتدريب
# -------------------------
import torchvision.models as models

class EfficientNetAudio(nn.Module):
    """نموذج الصوت المطابق للتدريب - EfficientNet-B0 من train_audio.py"""
    def __init__(self, num_classes=2):
        super().__init__()
        # Load pretrained EfficientNet
        self.model = models.efficientnet_b0(weights=None)  # لا نحتاج pretrained للـ inference
        
        # Modify first layer to accept 1 channel (Spectrogram)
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
        in_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)
# -------------------------
# دوال تحميل النماذج
# -------------------------
@st.cache_resource(show_spinner=False)
def load_image_model(path):
    """تحميل موديل MobileNet_V2 للصور (99.42% accuracy)"""
    if not os.path.exists(path):
        return None
    try:
        from torchvision.models import mobilenet_v2
        model = mobilenet_v2(weights=None)
        num_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),
            nn.Linear(256, 2)
        )
        state = torch.load(path, map_location='cpu', weights_only=False)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        st.sidebar.success(f"✅ Image model loaded (MobileNet_V2 - 99.42%)")
        return model
    except Exception as e:
        st.sidebar.error(f"Image model error: {str(e)[:100]}")
        return None

@st.cache_resource(show_spinner=False)
def load_video_model(path):
    """تحميل موديل EfficientNet-B0 للفيديو (القديم)"""
    if not os.path.exists(path):
        return None
    try:
        import timm
        model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=1)
        state = torch.load(path, map_location='cpu', weights_only=False)
        if isinstance(state, dict):
            if 'model_state' in state:
                state = state['model_state']
            elif 'state_dict' in state:
                state = state['state_dict']
        model.load_state_dict(state, strict=False)
        model.to(device)
        model.eval()
        st.sidebar.success(f"✅ Video model loaded (EfficientNet-B0)")
        return model
    except Exception as e:
        st.sidebar.error(f"Video model error: {str(e)[:100]}")
        return None

@st.cache_resource(show_spinner=False)
def load_audio_model(path):
    if not os.path.exists(path):
        st.sidebar.error(f"❌ Audio model not found: {path}")
        return None
    try:
        model = EfficientNetAudio(num_classes=2)
        state = torch.load(path, map_location='cpu', weights_only=False)
        
        # معالجة checkpoint
        if isinstance(state, dict):
            if 'model_state_dict' in state:
                state = state['model_state_dict']
            elif 'state_dict' in state:
                state = state['state_dict']
            elif 'model_state' in state:
                state = state['model_state']
        
        # تحميل الأوزان
        model.load_state_dict(state)
        
        model.to(device)
        model.eval()
        st.sidebar.success(f"✅ Audio model loaded (EfficientNet-B0)")
        return model
    except Exception as e:
        st.sidebar.error(f"Audio model error: {str(e)[:200]}")
        import traceback
        st.sidebar.code(traceback.format_exc()[:500])
        return None

# -------------------------
# دوال مساعدة
# -------------------------
def predict_from_output(output, is_audio=False):
    """تحويل المخرجات إلى تسمية واحتمالية"""
    if isinstance(output, torch.Tensor):
        out = output.detach().cpu()
    else:
        out = torch.tensor(output)
    
    if is_audio or out.numel() > 1:
        # multi-class (audio model outputs 2 classes)
        probs = F.softmax(out, dim=-1)
        if probs.dim() > 1:
            probs = probs[0]
        pred_idx = int(torch.argmax(probs).item())
        prob = float(probs[pred_idx].item())
        # class 0 = fake, class 1 = real
        label = "Real" if pred_idx == 1 else "DeepFake"
        return label, prob
    else:
        # single logit (image/video models)
        prob = float(torch.sigmoid(out).item())
        label = "Real" if prob >= 0.5 else "DeepFake"
        return label, prob

img_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# كاشف الوجه والملامح
@st.cache_resource
def load_face_detector():
    try:
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
        return face_cascade, eye_cascade
    except:
        return None, None

def draw_face_landmarks(img, face, eyes=None):
    """رسم إطار الوجه والملامح"""
    x, y, w, h = face
    # رسم مستطيل الوجه
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 3)
    
    # رسم نقاط على أركان المستطيل
    corners = [(x, y), (x+w, y), (x, y+h), (x+w, y+h)]
    for corner in corners:
        cv2.circle(img, corner, 5, (255, 0, 0), -1)
    
    # رسم خط في منتصف الوجه
    cv2.line(img, (x+w//2, y), (x+w//2, y+h), (0, 255, 255), 2)
    
    # رسم العيون إذا تم اكتشافها
    if eyes is not None and len(eyes) > 0:
        for (ex, ey, ew, eh) in eyes[:2]:  # أول عينين فقط
            cv2.rectangle(img, (ex, ey), (ex+ew, ey+eh), (255, 255, 0), 2)
            cv2.circle(img, (ex+ew//2, ey+eh//2), 3, (0, 0, 255), -1)
    
    # إضافة نص "FACE DETECTED"
    cv2.putText(img, "FACE DETECTED", (x, y-10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    return img

def get_video_html(video_path):
    """تحويل الفيديو لـ base64 لعرضه في HTML"""
    try:
        with open(video_path, 'rb') as f:
            video_bytes = f.read()
        video_base64 = base64.b64encode(video_bytes).decode()
        return f"""
        <video width="100%" controls autoplay muted>
            <source src="data:video/mp4;base64,{video_base64}" type="video/mp4">
        </video>
        """
    except:
        return None

# -------------------------
# الواجهة الرئيسية
# -------------------------
st.markdown("""
<div class="title-container">
    <h1>🎭 DeepFake AI Detector</h1>
    <p style="font-size: 1.3rem; color: rgba(255,255,255,0.85); font-family: 'Rajdhani', sans-serif; letter-spacing: 2px; margin-top: 0.5rem;">
        ⚡ ADVANCED MULTI-MODAL DETECTION SYSTEM ⚡
    </p>
    <p style="font-size: 1rem; color: rgba(255,255,255,0.6); font-family: 'Rajdhani', sans-serif; margin-top: 1rem;">
        📷 Image Detection &nbsp;•&nbsp; 🎬 Video Analysis &nbsp;•&nbsp; 🎙️ Audio Verification
    </p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ System Information")
    st.markdown(f"""
    <div class="stats-card">
        <b>🖥️ Device:</b> {device}<br>
        <b>🔧 Models Status:</b><br>
        • Image: {'✅' if os.path.exists(IMAGE_MODEL_PATH) else '❌'}<br>
        • Video: {'✅' if os.path.exists(VIDEO_MODEL_PATH) else '❌'}<br>
        • Audio: {'✅' if os.path.exists(AUDIO_MODEL_PATH) else '❌'}
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 📊 Detection Features")
    st.markdown("""
    - ✨ Face Detection & Landmarks
    - 🎯 Multi-class Classification
    - 📈 Confidence Scoring
    - 🎬 Fast Frame Analysis
    - 🔊 Audio Spectrogram Analysis
    """)
    
    # إعدادات السرعة
    st.markdown("### ⚡ Performance Settings")
    video_speed = st.select_slider(
        "Video Analysis Speed",
        options=[2, 5, 10, 15, 20],
        value=10,
        help="Process every N frames (higher = faster)"
    )

# اختيار الوضع
col_mode1, col_mode2, col_mode3 = st.columns(3)
with col_mode1:
    if st.button("📷 Image Analysis", use_container_width=True):
        st.session_state.mode = "Image"
with col_mode2:
    if st.button("🎬 Video Analysis", use_container_width=True):
        st.session_state.mode = "Video"
with col_mode3:
    if st.button("🎙️ Audio Analysis", use_container_width=True):
        st.session_state.mode = "Audio"

mode = st.session_state.get('mode', 'Image')

# رفع الملف
file_types = {
    "Image": ["png", "jpg", "jpeg"],
    "Video": ["mp4", "avi", "mov"],
    "Audio": ["wav", "mp3"]
}

uploaded = st.file_uploader(
    f"📤 Upload {mode} File",
    type=file_types[mode],
    help=f"Supported formats: {', '.join(file_types[mode])}"
)

# تحميل كاشفات الوجه
face_cascade, eye_cascade = load_face_detector()

# الأعمدة الرئيسية
col1, col2 = st.columns([1.5, 1])

if uploaded is None:
    with col1:
        st.info("🎯 Please upload a file to start analysis")
else:
    # حفظ الملف المؤقت
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded.name.split('.')[-1]}") as tfile:
        tfile.write(uploaded.getbuffer())
        tmp_path = tfile.name

    try:
        # ====================== IMAGE MODE ======================
        if mode == "Image":
            img = Image.open(tmp_path).convert("RGB")
            
            with col1:
                st.markdown("### 📸 Input Image")
                
                # تحميل النموذج
                model = load_image_model(IMAGE_MODEL_PATH)
                
                if model is None:
                    st.error("❌ Image model not found!")
                else:
                    start_time = time.time()
                    
                    # معالجة الصورة
                    cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
                    
                    # كشف الوجه
                    faces = []
                    if face_cascade is not None:
                        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60,60))
                    
                    display_img = cv_img.copy()
                    
                    if len(faces) > 0:
                        # أكبر وجه
                        x, y, w, h = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)[0]
                        face_crop = cv_img[y:y+h, x:x+w]
                        face_img = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))
                        
                        # كشف العيون
                        eyes = []
                        if eye_cascade is not None:
                            roi_gray = gray[y:y+h, x:x+w]
                            eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 3)
                            eyes = [(x+ex, y+ey, ew, eh) for (ex, ey, ew, eh) in eyes]
                        
                        # رسم الملامح
                        display_img = draw_face_landmarks(display_img, (x,y,w,h), eyes)
                    else:
                        face_img = img
                    
                    # عرض الصورة مع الملامح
                    st.image(cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB), use_container_width=True)
                    
                    # التنبؤ السريع
                    inp = img_transform(face_img).unsqueeze(0).to(device)
                    with torch.no_grad():
                        out = model(inp)
                    label, prob = predict_from_output(out)
                    
                    processing_time = time.time() - start_time
                    
                    # عرض النتيجة
                    with col2:
                        st.markdown("### 🎯 Analysis Result")
                        
                        if label == "Real":
                            st.markdown(f"""
                            <div class="result-box result-real">
                                ✅ AUTHENTIC<br>
                                <span style="font-size: 3rem;">{prob:.1%}</span><br>
                                Confidence
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown(f"""
                            <div class="result-box result-fake">
                                ⚠️ DEEPFAKE DETECTED<br>
                                <span style="font-size: 3rem;">{prob:.1%}</span><br>
                                Confidence
                            </div>
                            """, unsafe_allow_html=True)
                        
                        # معلومات إضافية
                        st.markdown(f"""
                        <div class="stats-card">
                            <b>📊 Detection Stats:</b><br>
                            • Faces Found: {len(faces)}<br>
                            • Processing Time: {processing_time:.2f}s<br>
                            • Model: EfficientNet-B0
                        </div>
                        """, unsafe_allow_html=True)

        # ====================== VIDEO MODE ======================
        elif mode == "Video":
            with col1:
                st.markdown("### 🎬 Video Processing")
                
                model = load_video_model(VIDEO_MODEL_PATH)  # EfficientNet-B0
                
                if model is None:
                    st.error("❌ Video model not found!")
                else:
                    start_time = time.time()
                    cap = cv2.VideoCapture(tmp_path)
                    
                    # معلومات الفيديو
                    fps = cap.get(cv2.CAP_PROP_FPS) or 25
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    
                    st.info(f"📹 Video: {width}x{height} @ {fps:.0f} FPS | {total_frames} frames")
                    
                    # عرض أول إطار كمعاينة
                    ret, first_frame = cap.read()
                    if ret:
                        st.image(cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB), caption="First Frame", use_container_width=True)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # العودة للبداية
                    
                    # إنشاء ملف الإخراج
                    out_path = tmp_path.replace(Path(tmp_path).suffix, '_annotated.mp4')
                    
                    # استخدام H.264 codec للتوافق الأفضل
                    fourcc = cv2.VideoWriter_fourcc(*'avc1')
                    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
                    
                    # معالجة الإطارات
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    preview_placeholder = st.empty()
                    
                    frame_interval = video_speed
                    preds = []
                    frames_processed = 0
                    idx = 0
                    
                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        
                        idx += 1
                        annotated = frame.copy()
                        
                        if idx % frame_interval == 0:
                            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                            
                            if face_cascade is not None:
                                faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60,60))
                            else:
                                faces = []
                            
                            if len(faces) > 0:
                                x, y, w, h = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)[0]
                                
                                # كشف العيون
                                eyes = []
                                if eye_cascade is not None:
                                    roi_gray = gray[y:y+h, x:x+w]
                                    eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 3)
                                    eyes = [(x+ex, y+ey, ew, eh) for (ex, ey, ew, eh) in eyes]
                                
                                # رسم الملامح
                                annotated = draw_face_landmarks(annotated, (x,y,w,h), eyes)
                                
                                face = frame[y:y+h, x:x+w]
                                face_rgb = cv2.cvtColor(cv2.resize(face, (224,224)), cv2.COLOR_BGR2RGB)
                                pil = Image.fromarray(face_rgb)
                            else:
                                roi = cv2.resize(frame, (224,224))
                                pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
                            
                            # التنبؤ
                            try:
                                inp = img_transform(pil).unsqueeze(0).to(device)
                                with torch.no_grad():
                                    out = model(inp)
                                label, prob = predict_from_output(out)
                                preds.append(prob)
                                frames_processed += 1
                                
                                # كتابة النتيجة على الإطار
                                color = (0, 255, 0) if label == "Real" else (0, 0, 255)
                                cv2.putText(annotated, f"{label} {prob:.1%}", 
                                          (10, 40), cv2.FONT_HERSHEY_DUPLEX, 1.2, color, 3)
                            except Exception as e:
                                pass
                        
                        writer.write(annotated)
                        
                        # تحديث التقدم
                        if idx % 30 == 0:  # تحديث كل 30 إطار
                            progress = idx / total_frames
                            progress_bar.progress(min(progress, 1.0))
                            status_text.text(f"⚡ Processing: {idx}/{total_frames} frames | Analyzed: {frames_processed}")
                            # عرض معاينة سريعة
                            if idx % 60 == 0:
                                preview_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), 
                                                         caption=f"Frame {idx}", use_container_width=True)
                    
                    cap.release()
                    writer.release()
                    progress_bar.progress(1.0)
                    status_text.empty()
                    preview_placeholder.empty()
                    
                    processing_time = time.time() - start_time
                    
                    # عرض النتيجة
                    with col2:
                        st.markdown("### 🎯 Analysis Result")
                        
                        if len(preds) > 0:
                            avg = float(np.mean(preds))
                            label = "Real" if avg >= 0.5 else "DeepFake"
                            
                            if label == "Real":
                                st.markdown(f"""
                                <div class="result-box result-real">
                                    ✅ AUTHENTIC<br>
                                    <span style="font-size: 3rem;">{avg:.1%}</span><br>
                                    Average Confidence
                                </div>
                                """, unsafe_allow_html=True)
                            else:
                                st.markdown(f"""
                                <div class="result-box result-fake">
                                    ⚠️ DEEPFAKE DETECTED<br>
                                    <span style="font-size: 3rem;">{avg:.1%}</span><br>
                                    Average Confidence
                                </div>
                                """, unsafe_allow_html=True)
                            
                            # الرسم البياني
                            st.line_chart({"Confidence": preds})
                            
                            st.markdown(f"""
                            <div class="stats-card">
                                <b>📊 Detection Stats:</b><br>
                                • Frames Analyzed: {len(preds)}<br>
                                • Total Frames: {total_frames}<br>
                                • Processing Time: {processing_time:.1f}s<br>
                                • Min: {min(preds):.1%} | Max: {max(preds):.1%}
                            </div>
                            """, unsafe_allow_html=True)
                    
                    # عرض الفيديو
                    with col1:
                        st.markdown("### 📹 Annotated Video")
                        
                        # محاولة عرض الفيديو بطرق متعددة
                        if os.path.exists(out_path):
                            try:
                                # الطريقة 1: st.video العادية
                                with open(out_path, 'rb') as video_file:
                                    video_bytes = video_file.read()
                                    st.video(video_bytes)
                            except Exception as e:
                                try:
                                    # الطريقة 2: HTML مباشرة
                                    video_html = get_video_html(out_path)
                                    if video_html:
                                        st.markdown(video_html, unsafe_allow_html=True)
                                except:
                                    st.warning("⚠️ Cannot preview video in browser. Download to view.")
                            
                            # زر التحميل
                            with open(out_path, 'rb') as f:
                                st.download_button(
                                    "⬇️ Download Annotated Video",
                                    f,
                                    file_name=f"deepfake_analysis_{int(time.time())}.mp4",
                                    mime="video/mp4"
                                )

        # ====================== AUDIO MODE ======================
        elif mode == "Audio":
            with col1:
                st.markdown("### 🎙️ Audio Analysis")
                st.audio(tmp_path)
                
                if not TORCHAUDIO_AVAILABLE:
                    st.error("❌ torchaudio is not installed. Please install: pip install torchaudio")
                    with col2:
                        st.error("⚠️ Cannot process audio")
                else:
                    model = load_audio_model(AUDIO_MODEL_PATH)
                    
                    if model is None:
                        st.error("❌ Audio model not found!")
                        with col2:
                            st.error("⚠️ Cannot process audio")
                    else:
                        # تهيئة المتغيرات - مطابقة لـ train_audio.py
                        label = "Error"
                        prob = 0.0
                        deepfake_prob = 0.0
                        real_prob = 0.0
                        processing_time = 0.0
                        
                        # Audio Processing Parameters (مطابقة للتدريب)
                        SAMPLE_RATE = 16000
                        DURATION = 5.0  # 5 ثواني مثل التدريب
                        N_MELS = 128
                        N_FFT = 1024
                        HOP_LENGTH = 512
                        
                        sr = SAMPLE_RATE
                        max_duration = DURATION
                        
                        start_time = time.time()
                        
                        with st.spinner("🔊 Processing audio..."):
                            try:
                                # استخدام torchaudio للمعالجة (نفس طريقة التدريب)
                                waveform, orig_sr = torchaudio.load(tmp_path)
                                
                                # تحويل لـ mono
                                if waveform.shape[0] > 1:
                                    waveform = torch.mean(waveform, dim=0, keepdim=True)
                                
                                # إعادة العينة إلى 16kHz
                                if orig_sr != SAMPLE_RATE:
                                    waveform = torchaudio.transforms.Resample(orig_sr, SAMPLE_RATE)(waveform)
                                
                                # توحيد المدة (5 ثواني مثل التدريب في train_audio.py)
                                clip_samples = int(SAMPLE_RATE * DURATION)
                                if waveform.shape[1] < clip_samples:
                                    waveform = torch.nn.functional.pad(waveform, (0, clip_samples - waveform.shape[1]))
                                else:
                                    # أخذ الجزء الأوسط
                                    start_idx = (waveform.shape[1] - clip_samples) // 2
                                    waveform = waveform[:, start_idx:start_idx + clip_samples]
                                
                                # Mel Spectrogram بنفس الإعدادات من train_audio.py
                                mel_transform = torchaudio.transforms.MelSpectrogram(
                                    sample_rate=SAMPLE_RATE,
                                    n_fft=N_FFT,
                                    hop_length=HOP_LENGTH,
                                    n_mels=N_MELS
                                )
                                mel = mel_transform(waveform)
                                
                                # تحويل لـ dB ثم تطبيع (نفس طريقة التدريب)
                                mel_db = torchaudio.transforms.AmplitudeToDB()(mel)
                                mel_normalized = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)
                                
                                # إضافة batch dimension وإرسال للجهاز
                                mel_input = mel_normalized.unsqueeze(0).to(device)  # Shape: (1, 1, n_mels, time)
                                
                                # التنبؤ
                                with torch.no_grad():
                                    out = model(mel_input)
                                    probs = torch.softmax(out, dim=1).cpu()
                                    
                                    # class 0 = REAL, class 1 = FAKE (حسب التدريب)
                                    real_prob = float(probs[0, 0].item())
                                    deepfake_prob = float(probs[0, 1].item())
                                
                                # تحديد النتيجة باستخدام threshold 0.80 للدقة الأعلى (90%+)
                                AUDIO_THRESHOLD = 0.80
                                label = "DeepFake" if deepfake_prob >= AUDIO_THRESHOLD else "Real"
                                prob = deepfake_prob if label == "DeepFake" else real_prob
                                
                                processing_time = time.time() - start_time
                                
                                # عرض Spectrogram
                                import matplotlib.pyplot as plt
                                fig, ax = plt.subplots(figsize=(10, 4), facecolor='#1e3c72')
                                mel_np = mel_normalized[0].cpu().numpy()
                                img_plot = ax.imshow(mel_np, aspect='auto', origin='lower', cmap='plasma')
                                ax.set_title("Mel Spectrogram Analysis", color='white', fontsize=14, fontweight='bold')
                                ax.set_xlabel("Time Frames", color='white')
                                ax.set_ylabel("Mel Frequency Bins", color='white')
                                ax.tick_params(colors='white')
                                cbar = plt.colorbar(img_plot, ax=ax, format='%+2.0f dB')
                                cbar.ax.yaxis.set_tick_params(color='white')
                                plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
                                plt.tight_layout()
                                st.pyplot(fig)
                                plt.close()
                                
                            except Exception as e:
                                st.error(f"Audio processing error: {e}")
                                import traceback
                                st.code(traceback.format_exc())
                                label = "Error"
                                prob = 0.0
                                deepfake_prob = 0.0
                                real_prob = 0.0
                                processing_time = time.time() - start_time
                        
                        # النتيجة
                        with col2:
                            st.markdown("### 🎯 Analysis Result")
                            
                            if label == "Real":
                                st.markdown(f"""
                                <div class="result-box result-real">
                                    ✅ AUTHENTIC<br>
                                    <span style="font-size: 3rem;">{prob:.1%}</span><br>
                                    Confidence
                                </div>
                                """, unsafe_allow_html=True)
                            elif label == "DeepFake":
                                st.markdown(f"""
                                <div class="result-box result-fake">
                                    ⚠️ DEEPFAKE DETECTED<br>
                                    <span style="font-size: 3rem;">{prob:.1%}</span><br>
                                    Confidence
                                </div>
                                """, unsafe_allow_html=True)
                            else:
                                st.error("⚠️ Analysis Failed")
                            
                            if label != "Error":
                                st.markdown(f"""
                                <div class="stats-card">
                                    <b>📊 Audio Stats:</b><br>
                                    • Duration: {max_duration:.1f}s<br>
                                    • Sample Rate: {sr} Hz<br>
                                    • Processing Time: {processing_time:.2f}s<br>
                                    • Real Probability: {real_prob:.1%}<br>
                                    • DeepFake Probability: {deepfake_prob:.1%}<br>
                                    • Model: EfficientNet-B0
                                </div>
                                """, unsafe_allow_html=True)

    except Exception as e:
        st.error(f"❌ Error: {e}")
        import traceback
        with st.expander("🔍 Error Details"):
            st.code(traceback.format_exc())
    finally:
        # تنظيف الملفات المؤقتة
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except:
            pass

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: rgba(255,255,255,0.7); padding: 2rem;">
    <b>🔒 DeepFake AI Detector</b><br>
    Powered by Deep Learning & Computer Vision<br>
    © 2025 | Advanced Media Forensics System
</div>
""", unsafe_allow_html=True)