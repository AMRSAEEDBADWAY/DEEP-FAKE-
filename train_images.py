# تمرين ال model - Optimized Version
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.cuda.amp import GradScaler, autocast
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import winsound
import ctypes

if __name__ == "__main__":
    # =====================================================
    # 1️⃣ إعداد المسارات - New Balanced Dataset
    # =====================================================
    base_dir = r"D:\deepfake_env\deepfake_gpu_env\deepfake_detector\datasets\real_vs_fake\real-vs-fake"
    train_dir = os.path.join(base_dir, "train")
    valid_dir = os.path.join(base_dir, "valid")  # Use validation set
    test_dir  = os.path.join(base_dir, "test")
    checkpoint_path = "training_checkpoint_v2.pth"  # New checkpoint for new dataset

    # =====================================================
    # 2️⃣ التحويلات (Augmentation موسّع) - 224x224 for better accuracy
    # =====================================================
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),  # Resize slightly larger first
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),  # 224x224 for MobileNet
        transforms.RandomGrayscale(p=0.1),  # Sometimes convert to grayscale
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],  # ImageNet normalization
                             std=[0.229, 0.224, 0.225])
    ])
    
    # Test transform without augmentation
    test_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # =====================================================
    # 3️⃣ تحميل البيانات - Optimized DataLoader
    # =====================================================
    train_data = datasets.ImageFolder(root=train_dir, transform=train_transform)
    valid_data = datasets.ImageFolder(root=valid_dir, transform=test_transform)
    test_data = datasets.ImageFolder(root=test_dir, transform=test_transform)
    
    # Optimized batch size and workers (Windows/CUDA compatible)
    batch_size = 16  # Reduced for GPU memory
    num_workers = 0  # Stable on Windows
    
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, 
                              num_workers=num_workers, pin_memory=False)
    valid_loader = DataLoader(valid_data, batch_size=batch_size, shuffle=False, 
                              num_workers=num_workers, pin_memory=False)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False, 
                             num_workers=num_workers, pin_memory=False)
    
    print(f"📊 Dataset Info (New Balanced Dataset):")
    print(f"   Training samples: {len(train_data)}")
    print(f"   Validation samples: {len(valid_data)}")
    print(f"   Test samples: {len(test_data)}")
    print(f"   Classes: {train_data.classes}")
    print(f"   ✅ Classes are BALANCED (1:1 ratio)")

    # =====================================================
    # 4️⃣ إعداد الموديل - Enhanced Classifier
    # =====================================================
    from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
    model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    num_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),  # Slightly reduced dropout
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.BatchNorm1d(256),
        nn.Dropout(0.3),
        nn.Linear(256, 2)
    )

    # No class weights needed - dataset is balanced (1:1)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=1e-4)
    
    # Learning Rate Scheduler - reduces LR when validation loss plateaus
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, verbose=True)
    
    # Mixed Precision Training for faster GPU performance
    scaler = GradScaler()

    # =====================================================
    # 5️⃣ GPU Detection
    # =====================================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"🚀 Using device: {device}")
    if device.type == 'cuda':
        print(f"🔹 GPU Name: {torch.cuda.get_device_name(0)}")
        print(f"🔹 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # =====================================================
    # 6️⃣ استئناف التدريب لو في Checkpoint
    # =====================================================
    start_epoch = 0
    best_acc = 0.0
    patience = 5  # عدد المرات اللي نسمح فيها بعدم التحسّن
    trigger = 0
    overfit_warned = False

    if os.path.exists(checkpoint_path):
        print("🔄 Loading previous checkpoint...")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state'])
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        start_epoch = checkpoint['epoch'] + 1
        best_acc = checkpoint['best_acc']
        print(f"✅ Resumed from epoch {start_epoch}, best accuracy {best_acc:.2f}%")

    # =====================================================
    # 7️⃣ التدريب + التقييم + EarlyStopping + حفظ تلقائي
    # =====================================================
    epochs = 15  # Training epochs with early stopping
    train_losses, val_losses, val_accuracies = [], [], []

    for epoch in range(start_epoch, epochs):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", colour='green'):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            
            # Mixed Precision Training
            with autocast():
                outputs = model(imgs)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            total_train += labels.size(0)
            correct_train += (preds == labels).sum().item()

        train_acc = 100 * correct_train / total_train
        
        # === التقييم على Validation Set ===
        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for imgs, labels in valid_loader:  # Use validation set
                imgs, labels = imgs.to(device), labels.to(device)
                with autocast():
                    outputs = model(imgs)
                    loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (preds == labels).sum().item()
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        avg_train_loss = running_loss / len(train_loader)
        avg_val_loss = val_loss / len(valid_loader)
        acc = 100 * correct / total

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        val_accuracies.append(acc)
        
        # Update learning rate based on validation loss
        scheduler.step(avg_val_loss)
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\n📘 Epoch [{epoch+1}/{epochs}]")
        print(f"   Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"   Val Loss: {avg_val_loss:.4f} | Val Acc: {acc:.2f}%")
        print(f"   Learning Rate: {current_lr:.6f}")

        # ⚠️ تحذير Overfitting
        if avg_train_loss < avg_val_loss * 0.5 and not overfit_warned and epoch > 3:
            print("⚠️ Overfitting Detected! Validation loss >> Training loss.")
            winsound.Beep(700, 500)
            ctypes.windll.user32.MessageBoxW(0, "⚠️ Overfitting Detected!\nModel might be memorizing the data.", "AI Training Alert", 0x30)
            overfit_warned = True

        # Early Stopping
        if acc > best_acc:
            best_acc = acc
            trigger = 0
            torch.save(model.state_dict(), "best_model.pth")
            print("💾 Best model saved!")
        else:
            trigger += 1
            if trigger >= patience:
                print("🛑 Early Stopping Activated! No improvement for several epochs.")
                break

        # حفظ Checkpoint بعد كل Epoch
        torch.save({
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'best_acc': best_acc
        }, checkpoint_path)
        print("💾 Checkpoint saved!")

    # =====================================================
    # 8️⃣ رسم النتائج
    # =====================================================
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train Loss", marker='o')
    plt.plot(val_losses, label="Val Loss", marker='s')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Loss Over Epochs")
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies, label="Validation Accuracy", color='orange', marker='o')
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.title("Accuracy Over Epochs")
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("training_results.png", dpi=150)
    plt.show()

    # =====================================================
    # 9️⃣ Confusion Matrix and Classification Report
    # =====================================================
    from sklearn.metrics import confusion_matrix, classification_report
    import numpy as np
    
    print("\n� Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=train_data.classes))
    
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(len(train_data.classes))
    plt.xticks(tick_marks, train_data.classes, rotation=45)
    plt.yticks(tick_marks, train_data.classes)
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.show()

    # �🔔 إشعار النهاية
    winsound.Beep(1000, 700)
    ctypes.windll.user32.MessageBoxW(0, f"✅ Training Finished!\nBest Accuracy: {best_acc:.2f}%", "Training Complete", 0x40)

    print(f"\n✅ Training Finished! Best Accuracy: {best_acc:.2f}%")
    print(f"📁 Model saved to: best_model.pth")
    print(f"📊 Training plots saved to: training_results.png")
    print(f"📊 Confusion matrix saved to: confusion_matrix.png")