import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision.models as models
import numpy as np
import os
from PIL import Image
import matplotlib.pyplot as plt
import random
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

set_seed(42)

class TrashDataset(Dataset):
    def __init__(self, data_dir, transform=None, mode="full", train_split=0.8):
        self.data_dir = data_dir
        self.transform = transform
        self.mode = mode
        self.classes = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        device_name = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device_name}")

        all_samples = []
        for class_name in self.classes:
            class_dir = os.path.join(data_dir, class_name)
            if os.path.exists(class_dir):
                images = [
                    os.path.join(class_dir, img)
                    for img in os.listdir(class_dir)
                    if img.lower().endswith(('.png', '.jpg', '.jpeg'))
                ]
                print(f"  {class_name}: {len(images)} images")
                random.shuffle(images)

                if mode == "full":
                    
                    all_samples.extend(
                        [(img, self.class_to_idx[class_name]) for img in images]
                    )
                else:
                    split_idx = int(len(images) * train_split)
                    if mode == "train":
                        all_samples.extend(
                            [(img, self.class_to_idx[class_name]) for img in images[:split_idx]]
                        )
                    else:  # val
                        all_samples.extend(
                            [(img, self.class_to_idx[class_name]) for img in images[split_idx:]]
                        )

        self.samples = all_samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label



class CustomizedMobileNetV2(nn.Module):
    def __init__(self, num_classes=6):
        super(CustomizedMobileNetV2, self).__init__()
        self.model = models.mobilenet_v2(weights="DEFAULT")
        # ปรับเปลี่ยน Classifier Head ตามบทความ
        self.model.classifier = nn.Sequential(
            nn.Dropout(p=0.5),           # Dropout 0.5
            nn.Linear(1280, 512),        # FC 512 units
            nn.ReLU(inplace=True),       # ReLU Activation
            nn.Linear(512, num_classes)  # Output 6 units
        )

    def forward(self, x):
        return self.model(x)



def plot_dataset_samples(dataset, save_path="dataset_samples.png"):
    plt.figure(figsize=(12, 6))
    indices = random.sample(range(len(dataset)), 8)
    for i, idx in enumerate(indices):
        img, label = dataset[idx]
        img = img.numpy().transpose((1, 2, 0))
        img = np.array([0.229, 0.224, 0.225]) * img + np.array([0.485, 0.456, 0.406])
        img = np.clip(img, 0, 1)
        plt.subplot(2, 4, i + 1)
        plt.imshow(img)
        plt.title(dataset.classes[label])
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved dataset samples to {save_path}")


def plot_history(history, fold_idx, save_path=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle(f"Training History — Fold {fold_idx}", fontsize=14)
    ax1.plot(history["train_acc"], label="Train Acc")
    ax1.plot(history["val_acc"],   label="Val Acc")
    ax1.set_title("Accuracy History"); ax1.legend()
    ax2.plot(history["train_loss"], label="Train Loss")
    ax2.plot(history["val_loss"],   label="Val Loss")
    ax2.set_title("Loss History"); ax2.legend()
    path = save_path or f"training_history_fold{fold_idx}.png"
    plt.savefig(path)
    plt.close()


def plot_cm(y_true, y_pred, classes, fold_idx, save_path=None):
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title(f"Confusion Matrix — Fold {fold_idx}")
    plt.ylabel("Actual"); plt.xlabel("Predicted")
    path = save_path or f"confusion_matrix_fold{fold_idx}.png"
    plt.savefig(path)
    plt.close()



def train_one_fold(train_loader, val_loader, device, n_classes=6, n_epochs=30, fold_idx=1):
    """ฝึกโมเดล 1 รอบ (1 Fold) คืนค่า val_accuracy, all_preds, all_labels"""

    model = CustomizedMobileNetV2(num_classes=n_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda e: 1.0 if e < 5 else 0.90 ** (e - 4)
    )

    history = {"train_acc": [], "val_acc": [], "train_loss": [], "val_loss": []}

    for epoch in range(n_epochs):
        # ── Train ──────────────────────────────────────────
        model.train()
        t_loss, t_correct, t_total = 0, 0, 0
        for imgs, lbls in tqdm(train_loader,
                               desc=f"  Fold {fold_idx} | Epoch {epoch+1}/{n_epochs}",
                               leave=False):
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            out  = model(imgs)
            loss = criterion(out, lbls)
            loss.backward()
            optimizer.step()
            t_loss   += loss.item()
            t_total  += lbls.size(0)
            t_correct += out.max(1)[1].eq(lbls).sum().item()

        # ── Validation ─────────────────────────────────────
        model.eval()
        v_loss, v_correct, v_total = 0, 0, 0
        all_p, all_l = [], []
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                out   = model(imgs)
                v_loss   += criterion(out, lbls).item()
                v_total  += lbls.size(0)
                preds = out.max(1)[1]
                v_correct += preds.eq(lbls).sum().item()
                all_p.extend(preds.cpu().numpy())
                all_l.extend(lbls.cpu().numpy())

        scheduler.step()
        history["train_acc"].append(100. * t_correct / t_total)
        history["val_acc"].append(100. * v_correct / v_total)
        history["train_loss"].append(t_loss / len(train_loader))
        history["val_loss"].append(v_loss / len(val_loader))

        print(f"  Fold {fold_idx} | Epoch {epoch+1:2d}/{n_epochs}: "
              f"Train={history['train_acc'][-1]:.2f}%  "
              f"Val={history['val_acc'][-1]:.2f}%")

    val_acc = history["val_acc"][-1]
    return val_acc, history, all_p, all_l



def run_kfold_cv(data_dir, device, n_splits=10, n_epochs=30, batch_size=64):
    """รัน Stratified K-Fold Cross Validation และสรุปผล"""

    # ── Transforms ─────────────────────────────────────────
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    print("\n=== Loading Full Dataset ===")
    full_dataset = TrashDataset(data_dir, transform=train_transform, mode="full")
    labels_all   = np.array([label for _, label in full_dataset.samples])

    print(f"\nTotal samples: {len(full_dataset)}")
    print(f"Classes      : {full_dataset.classes}")


    plot_dataset_samples(full_dataset)


    model_info = CustomizedMobileNetV2(num_classes=6)
    total_params = sum(p.numel() for p in model_info.parameters())
    print(f"\nTotal Parameters : {total_params:,}")
    print(f"Model Size       : {(total_params * 4) / (1024**2):.2f} MB")

   
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_accuracies   = []
    last_preds, last_labels = [], []
    last_fold = n_splits

    print(f"\n{'='*60}")
    print(f"  Stratified K-Fold Cross Validation  (K={n_splits}, {n_epochs} epochs/fold)")
    print(f"{'='*60}")

    for fold_idx, (train_idx, val_idx) in enumerate(
            skf.split(np.zeros(len(labels_all)), labels_all), start=1):

        print(f"\n[Fold {fold_idx}/{n_splits}]  "
              f"Train: {len(train_idx)} samples | Val: {len(val_idx)} samples")

        train_full = TrashDataset(data_dir, transform=train_transform, mode="full")
        val_full   = TrashDataset(data_dir, transform=val_transform,   mode="full")

        train_subset = Subset(train_full, train_idx)
        val_subset   = Subset(val_full,   val_idx)

        train_loader = DataLoader(train_subset, batch_size=batch_size,
                                  shuffle=True,  num_workers=0, pin_memory=True)
        val_loader   = DataLoader(val_subset,   batch_size=batch_size,
                                  shuffle=False, num_workers=0, pin_memory=True)

        val_acc, history, preds, labels = train_one_fold(
            train_loader, val_loader,
            device=device, n_classes=6,
            n_epochs=n_epochs, fold_idx=fold_idx
        )

        fold_accuracies.append(val_acc)
        last_preds, last_labels = preds, labels

      
        plot_history(history, fold_idx)

        print(f"  [OK] Fold {fold_idx} Final Val Accuracy: {val_acc:.2f}%")

 
    fold_accuracies = np.array(fold_accuracies)

    print(f"\n{'='*60}")
    print(f"  K-Fold Cross Validation Summary (K={n_splits})")
    print(f"{'='*60}")
    for i, acc in enumerate(fold_accuracies, 1):
        print(f"  Fold {i:2d}: {acc:.2f}%")
    print(f"{'-'*60}")
    print(f"  Mean Accuracy : {fold_accuracies.mean():.2f}%")
    print(f"  Std  Accuracy : {fold_accuracies.std():.2f}%")
    print(f"  Min  Accuracy : {fold_accuracies.min():.2f}%")
    print(f"  Max  Accuracy : {fold_accuracies.max():.2f}%")
    print(f"{'='*60}\n")

  
    classes = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
    plot_cm(last_labels, last_preds, classes, fold_idx=last_fold,
            save_path="confusion_matrix_final_fold.png")

    print(f"\nClassification Report (Fold {last_fold} — Final Fold):")
    print(classification_report(last_labels, last_preds, target_names=classes))


    summary_path = "kfold_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"K-Fold Cross Validation Summary (K={n_splits}, {n_epochs} epochs/fold)\n")
        f.write("="*60 + "\n")
        for i, acc in enumerate(fold_accuracies, 1):
            f.write(f"Fold {i:2d}: {acc:.2f}%\n")
        f.write("-"*60 + "\n")
        f.write(f"Mean : {fold_accuracies.mean():.2f}%\n")
        f.write(f"Std  : {fold_accuracies.std():.2f}%\n")
        f.write(f"Min  : {fold_accuracies.min():.2f}%\n")
        f.write(f"Max  : {fold_accuracies.max():.2f}%\n")
        f.write("\nClassification Report (Final Fold):\n")
        f.write(classification_report(last_labels, last_preds, target_names=classes))
    print(f"K-Fold summary saved to '{summary_path}'")

    return fold_accuracies


def main():
    DATA_DIR = r"C:\TNet\new1\zzzzz\dataset-resized"  # absolute path
    DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_kfold_cv(
        data_dir  = DATA_DIR,
        device    = DEVICE,
        n_splits  = 10,   # K = 10
        n_epochs  = 30,   # 30 epochs ต่อ Fold
        batch_size= 64
    )


if __name__ == "__main__":
    main()
