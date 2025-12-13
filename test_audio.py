import os
import torch
import torchaudio
import torchaudio.transforms as T
import pandas as pd
from tqdm import tqdm
import torch.nn as nn
import torchvision.models as models

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------------------------------
# 1) تعريف الموديل (نفس المستخدم في التدريب)
# ----------------------------------------------------
class EfficientNetAudio(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        # Load pretrained EfficientNet
        self.model = models.efficientnet_b0(weights='DEFAULT')
        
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

# تحميل الموديل
model = EfficientNetAudio(num_classes=2)
model_path = r"D:\deepfake_env\deepfake_gpu_env\deepfake_detector\OUTPUT\best_audio_model_efficientnet.pth"

if os.path.exists(model_path):
    # weights_only=False to avoid the warning/error, though True is safer if we trust the source
    # Since we created it, it's fine.
    try:
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
        print(f"تم تحميل الموديل من: {model_path}")
    except TypeError:
         # Fallback for older torch versions
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"تم تحميل الموديل من: {model_path}")
else:
    print(f"تحذير: ملف الموديل غير موجود في {model_path}")

model.to(device)
model.eval()

# ----------------------------------------------------
# 2) إعدادات الصوت (نفس التدريب)
# ----------------------------------------------------
SAMPLE_RATE = 16000
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 128
DURATION = 5.0 # ثواني

# ----------------------------------------------------
# 3) دالة التوقع (Sliding Window)
# ----------------------------------------------------
def predict_file(fpath):
    try:
        waveform, sr = torchaudio.load(fpath)
        
        # تحويل لـ Mono
        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
            
        # Resample
        if sr != SAMPLE_RATE:
            waveform = T.Resample(sr, SAMPLE_RATE)(waveform)
            
        window_samples = int(DURATION * SAMPLE_RATE)
        stride_samples = int(window_samples / 2)
        
        # Pad if short
        if waveform.size(1) < window_samples:
            pad = window_samples - waveform.size(1)
            waveform = torch.nn.functional.pad(waveform, (0, pad))
            
        # تقسيم الملف لنوافذ (Windows)
        windows = []
        for i in range(0, waveform.size(1) - window_samples + 1, stride_samples):
            chunk = waveform[:, i:i+window_samples]
            windows.append(chunk)
            
        if not windows:
            windows.append(waveform[:, :window_samples])
            
        # تجهيز الـ Mel Spectrogram
        mel_transform = T.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
        ).to(device)
        
        batch_mels = []
        with torch.no_grad():
            for w in windows:
                w = w.to(device)
                mel = mel_transform(w)
                mel_db = T.AmplitudeToDB()(mel)
                mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)
                batch_mels.append(mel_db.unsqueeze(0))
                
        if not batch_mels:
             return "ERROR", 0.0

        batch_tensor = torch.cat(batch_mels, dim=0)
        outputs = model(batch_tensor)
        probs = torch.softmax(outputs, dim=1)[:, 1] # احتمال الـ Fake
        
        # المتوسط
        avg_prob = probs.mean().item()
        
        label = "FAKE" if avg_prob >= 0.5 else "REAL"
        return label, avg_prob

    except Exception as e:
        print(f"Error predicting {fpath}: {e}")
        return "ERROR", 0.0


# ----------------------------------------------------
# 4) اختبار فولدر كامل
# ----------------------------------------------------
def test_folder(folder_path, output_csv="test_results.csv"):
    if not os.path.exists(folder_path):
        print(f"المجلد غير موجود: {folder_path}")
        return

    # البحث في المجلدات الفرعية (Recursive Search)
    files = []
    for root, _, fnames in os.walk(folder_path):
        for f in fnames:
            if f.lower().endswith((".wav", ".mp3", ".flac")):
                files.append(os.path.join(root, f))

    results = []
    print(f"جاري فحص {len(files)} ملف...")

    for fpath in tqdm(files, desc="Processing"):
        # fpath is already full path
        label, prob = predict_file(fpath)
        fname = os.path.basename(fpath) # اسم الملف فقط للعرض

        results.append({
            "filename": fname,
            "full_path": fpath,
            "prediction": label,
            "fake_probability": prob
        })

    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)

    print(f"\nتم حفظ النتائج في: {output_csv}")
    
    # حساب الدقة لو الملفات فيها كلمة Real/Fake
    real_count = 0
    fake_count = 0
    correct = 0
    total_labeled = 0
    
    for _, row in df.iterrows():
        # نحاول نعرف الليبل الحقيقي من اسم الملف او اسم الفولدر
        path_upper = row['full_path'].upper()
        pred = row['prediction']
        
        true_label = None
        if "REAL" in path_upper: true_label = "REAL"
        if "FAKE" in path_upper: true_label = "FAKE"
        
        if true_label:
            total_labeled += 1
            if true_label == pred:
                correct += 1
    
    if total_labeled > 0:
        print(f"Accuracy on labeled files: {correct/total_labeled:.2%}")

    return df


# ----------------------------------------------------
# 5) تشغيل الاختبار
# ----------------------------------------------------
if __name__ == "__main__":
    folder = r"D:\deepfake_env\deepfake_gpu_env\deepfake_detector\audio_data\test"
    test_folder(folder, r"D:\deepfake_env\deepfake_gpu_env\deepfake_detector\OUTPUT\test_results.csv")
