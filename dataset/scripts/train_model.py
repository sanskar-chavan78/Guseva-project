"""
Gauseva Cattle Disease PyTorch Training & Evaluation Pipeline (Transfer Learning - MobileNetV3)
Uses pretrained MobileNetV3-Large with RandomResizedCrop, class weighting,
label smoothing, truncated image handling, and CosineAnnealingLR.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFile
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# Ardhavat download zalelya kinva kharab images mule training thambnar nahi
ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT_DIR / "dataset"
METADATA_DIR = DATASET_DIR / "metadata"
MODEL_OUT = ROOT_DIR / "ai_service" / "models" / "cattle_disease_model.pth"

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
MODEL_VERSION = "gauseva-mobilenetv3-large-v4.0"


class CattleImageDataset(Dataset):
    def __init__(self, split_dir: Path, class_to_idx: dict, transform=None):
        self.samples = []
        self.transform = transform
        for cls_name, idx in class_to_idx.items():
            cls_dir = split_dir / cls_name
            if not cls_dir.exists():
                continue
            for p in cls_dir.iterdir():
                if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                    self.samples.append((p, idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
            if self.transform:
                img = self.transform(img)
        return img, label


def build_mobilenetv3(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_large(weights=weights)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


def train_and_evaluate(epochs: int = 20, batch_size: int = 16, lr: float = 3e-4):
    train_dir = DATASET_DIR / "train"
    val_dir = DATASET_DIR / "validation"
    test_dir = DATASET_DIR / "test"

    classes = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
    if len(classes) < 2:
        raise RuntimeError(f"Need at least 2 classes in {train_dir} to train.")

    class_to_idx = {c: i for i, c in enumerate(classes)}

    train_tfms = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    eval_tfms = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    train_ds = CattleImageDataset(train_dir, class_to_idx, transform=train_tfms)
    val_ds = CattleImageDataset(val_dir, class_to_idx, transform=eval_tfms)
    test_ds = CattleImageDataset(test_dir, class_to_idx, transform=eval_tfms)

    if len(train_ds) == 0 or len(test_ds) == 0:
        raise RuntimeError("Train or test dataset split is empty. Run prepare_dataset.py first.")

    counts = np.bincount([lbl for _, lbl in train_ds.samples], minlength=len(classes))
    weights = counts.sum() / (len(classes) * np.maximum(counts, 1))
    class_weights = torch.tensor(weights, dtype=torch.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_mobilenetv3(num_classes=len(classes), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    best_val_acc = 0.0
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.size(0)
        scheduler.step()

        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for x, y in val_loader:
                preds = model(x.to(device)).argmax(dim=1).cpu().tolist()
                val_preds.extend(preds)
                val_targets.extend(y.tolist())
        val_acc = accuracy_score(val_targets, val_preds) if val_targets else 0.0
        print(f"Epoch {epoch}/{epochs} | Train Loss: {running_loss / len(train_ds):.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "arch": "mobilenet_v3_large",
                    "classes": classes,
                    "image_size": IMAGE_SIZE,
                    "model_version": MODEL_VERSION,
                },
                MODEL_OUT,
            )

    checkpoint = torch.load(MODEL_OUT, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    test_preds, test_targets = [], []
    with torch.no_grad():
        for x, y in test_loader:
            preds = model(x.to(device)).argmax(dim=1).cpu().tolist()
            test_preds.extend(preds)
            test_targets.extend(y.tolist())

    report_dict = classification_report(
        test_targets,
        test_preds,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(test_targets, test_preds).tolist()
    test_acc = accuracy_score(test_targets, test_preds)

    eval_report = {
        "modelVersion": MODEL_VERSION,
        "evaluatedAt": datetime.now(timezone.utc).isoformat(),
        "testSampleCount": len(test_ds),
        "classes": classes,
        "accuracy": round(float(test_acc), 4),
        "macroPrecision": round(float(report_dict["macro avg"]["precision"]), 4),
        "macroRecall": round(float(report_dict["macro avg"]["recall"]), 4),
        "macroF1": round(float(report_dict["macro avg"]["f1-score"]), 4),
        "perClass": {c: report_dict[c] for c in classes},
        "confusionMatrix": cm,
    }

    (METADATA_DIR / "evaluation_report.json").write_text(
        json.dumps(eval_report, indent=2),
        encoding="utf-8",
    )
    print("Test Evaluation Complete:")
    print(json.dumps(eval_report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()
    train_and_evaluate(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)