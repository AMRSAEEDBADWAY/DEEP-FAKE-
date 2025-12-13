import cv2
import os
from tqdm import tqdm

# ==============================
# إعداد المسارات
# ==============================
base_input_dir = r"D:\deepfake_env\deepfake_gpu_env\deepfake_detector\datasets\FaceForensics++_C23\videos"
base_output_dir = r"D:\deepfake_env\deepfake_gpu_env\deepfake_detector\datasets\FaceForensics++_C23_frames"

# إنشاء مجلد الإخراج لو مش موجود
os.makedirs(base_output_dir, exist_ok=True)

# ==============================
# دالة استخراج الإطارات من الفيديو
# ==============================
def extract_frames(video_path, output_folder, frame_interval=10):
    os.makedirs(output_folder, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_interval == 0:
            frame_filename = os.path.join(output_folder, f"frame_{saved_count:04d}.jpg")
            cv2.imwrite(frame_filename, frame)
            saved_count += 1
        frame_count += 1

    cap.release()
    return saved_count

# ==============================
# تنفيذ العملية على real و fake
# ==============================
for category in ["real", "fake"]:
    input_dir = os.path.join(base_input_dir, category)
    output_dir = os.path.join(base_output_dir, category)
    os.makedirs(output_dir, exist_ok=True)

    video_files = [f for f in os.listdir(input_dir) if f.endswith(('.mp4', '.avi'))]

    for video_file in tqdm(video_files, desc=f"Extracting frames ({category})"):
        video_path = os.path.join(input_dir, video_file)
        output_folder = os.path.join(output_dir, os.path.splitext(video_file)[0])
        total = extract_frames(video_path, output_folder)
        print(f"{category.upper()}: Extracted {total} frames from {video_file}")

print("✅ تم استخراج الإطارات من كل الفيديوهات بنجاح!")
