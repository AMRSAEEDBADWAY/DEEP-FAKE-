import os
import cv2
from tqdm import tqdm

# =====================================================
# إعداد المسارات
# =====================================================
frames_base_dir = r"D:\deepfake_env\deepfake_gpu_env\deepfake_detector\datasets\FaceForensics++_C23_frames"
faces_base_dir  = r"D:\deepfake_env\deepfake_gpu_env\deepfake_detector\datasets\FaceForensics++_C23_faces"

splits = ["train", "val"]
classes = ["real", "fake"]

# تأكد من وجود المجلدات
for split in splits:
    for cls in classes:
        os.makedirs(os.path.join(faces_base_dir, split, cls), exist_ok=True)

# =====================================================
# تحميل موديل كشف الوجه (Haar Cascade)
# =====================================================
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# =====================================================
# دالة قص الوجوه من الصور
# =====================================================
def extract_faces_from_images(input_dir, output_dir):
    img_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.jpg','.png','.jpeg'))]

    for img_file in tqdm(img_files, desc=f"Processing {os.path.basename(input_dir)}"):
        img_path = os.path.join(input_dir, img_file)
        img = cv2.imread(img_path)
        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50,50))

        for i, (x, y, w, h) in enumerate(faces):
            face = img[y:y+h, x:x+w]
            save_path = os.path.join(output_dir, f"{os.path.splitext(img_file)[0]}_face{i}.jpg")
            cv2.imwrite(save_path, face)

# =====================================================
# معالجة كل الفئات لكل split
# =====================================================
for split in splits:
    for cls in classes:
        frames_dir = os.path.join(frames_base_dir, split, cls)
        faces_dir  = os.path.join(faces_base_dir, split, cls)
        if not os.path.exists(frames_dir):
            print(f"⚠️ Folder not found: {frames_dir}")
            continue

        extract_faces_from_images(frames_dir, faces_dir)

print("✅ Finished extracting faces for all splits!")
