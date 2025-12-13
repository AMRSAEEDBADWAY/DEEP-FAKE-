from multiprocessing import freeze_support
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
from tqdm import tqdm
import matplotlib.pyplot as plt

if __name__ == "__main__":
    freeze_support()

    # ==========================================================
    # إعداد الجهاز
    # ==========================================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    if device.type == "cuda":
        print("GPU Name:", torch.cuda.get_device_name(0))

    # ==========================================================
    # إعداد البيانات (وجوه مقصوصة)
    # ==========================================================
    data_dir = r"D:\deepfake_env\deepfake_gpu_env\deepfake_detector\datasets\FaceForensics++_C23_faces"
    train_dir = os.path.join(data_dir, "train")
    val_dir   = os.path.join(data_dir, "val")

    img_size = 224
    batch_size = 8
    num_workers = 0

    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],
                             [0.229,0.224,0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],
                             [0.229,0.224,0.225])
    ])

    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    # ==========================================================
    # بناء النموذج
    # ==========================================================
    model = timm.create_model('efficientnet_b0', pretrained=True, num_classes=1)
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.3, patience=3, min_lr=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    num_epochs = 8
    patience = 3  # عدد epochs قبل الإيقاف المبكر إذا لم يتحسن loss
    best_val_loss = float('inf')
    epochs_no_improve = 0

    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []

    # ==========================================================
    # حلقة التدريب
    # ==========================================================
    for epoch in range(num_epochs):
        model.train()
        running_loss, correct_train, total_train = 0.0, 0, 0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Training]")

        for inputs, labels in loop:
            inputs, labels = inputs.to(device), labels.float().unsqueeze(1).to(device)
            optimizer.zero_grad()

            with torch.cuda.amp.autocast(enabled=True):
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            preds = torch.sigmoid(outputs) > 0.5
            correct_train += (preds == labels.byte()).sum().item()
            total_train += labels.size(0)
            running_loss += loss.item() * inputs.size(0)

            loop.set_postfix({
                "Loss": f"{loss.item():.4f}",
                "Acc": f"{100 * correct_train / total_train:.2f}%"
            })

        avg_train_loss = running_loss / total_train
        train_acc = correct_train / total_train
        train_losses.append(avg_train_loss)
        train_accuracies.append(train_acc)

        # ---- Validation ---- مع شريط تقدم لكل الصور
        model.eval()
        val_loss_sum, correct_val, total_val = 0, 0, 0
        loop_val = tqdm(total=len(val_loader.dataset), desc=f"Epoch {epoch+1}/{num_epochs} [Validation Progress]", unit="img")

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.float().unsqueeze(1).to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss_sum += loss.item() * inputs.size(0)
                preds = torch.sigmoid(outputs) > 0.5
                correct_val += (preds == labels.byte()).sum().item()
                total_val += labels.size(0)
                loop_val.update(inputs.size(0))
                loop_val.set_postfix({
                    "Batch Loss": f"{loss.item():.4f}",
                    "Batch Acc": f"{100 * correct_val / total_val:.2f}%"
                })
        loop_val.close()

        avg_val_loss = val_loss_sum / total_val
        val_acc = correct_val / total_val
        val_losses.append(avg_val_loss)
        val_accuracies.append(val_acc)

        scheduler.step(avg_val_loss)

        print(f"\n📘 Epoch {epoch+1}/{num_epochs}")
        print(f"Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val Loss:   {avg_val_loss:.4f} | Val Acc:   {val_acc:.4f}")

        # ---- حفظ النموذج ----
        torch.save(model.state_dict(), f"faceforensics_epoch{epoch+1}.pth")

        # ---- Early Stopping ----
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"\n⚠️ Early stopping triggered after {epoch+1} epochs without improvement.")
                break

    # ==========================================================
    # رسم بياني نهائي
    # ==========================================================
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss', color='blue')
    plt.plot(val_losses, label='Val Loss', color='red')
    plt.title('Loss over Epochs')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies, label='Train Accuracy', color='green')
    plt.plot(val_accuracies, label='Val Accuracy', color='orange')
    plt.title('Accuracy over Epochs')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    torch.save(model.state_dict(), "faceforensics_final.pth")
    print("✅ Training completed successfully. All models and results saved.")
