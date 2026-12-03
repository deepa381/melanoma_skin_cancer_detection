"""
train_validator.py – Training pipeline for the Dermoscopic Image Validator
=========================================================================

Trains a lightweight MobileNetV2 binary classifier to distinguish:
  - Class 0: non_dermoscopic (animals, landscapes, food, documents, objects, etc.)
  - Class 1: dermoscopic (valid dermoscopic skin lesion images)

Expected directory structure:
  validator_data/
    train/
      non_dermoscopic/
      dermoscopic/
    val/
      non_dermoscopic/
      dermoscopic/

Saves the trained model to: models/dermoscopic_validator.pth
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


DATA_DIR = "validator_data"
OUTPUT_PATH = os.path.join("models", "dermoscopic_validator.pth")
BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-3


def build_validator_model(num_classes: int = 2) -> nn.Module:
    """Build MobileNetV2 with a 2-class classification head."""
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    for param in model.features.parameters():
        param.requires_grad = False
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


def main():
    train_dir = os.path.join(DATA_DIR, "train")
    val_dir = os.path.join(DATA_DIR, "val")

    for d in (
        os.path.join(train_dir, "non_dermoscopic"),
        os.path.join(train_dir, "dermoscopic"),
        os.path.join(val_dir, "non_dermoscopic"),
        os.path.join(val_dir, "dermoscopic"),
    ):
        if not os.path.isdir(d):
            raise FileNotFoundError(
                f"Required dataset folder not found: {d}\n"
                "Please organize your positive (dermoscopic) and negative (non_dermoscopic) "
                "images under validator_data/train/ and validator_data/val/."
            )

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(val_dir, transform=val_tf)

    # Enforce Class 0 = non_dermoscopic, Class 1 = dermoscopic
    expected = {"non_dermoscopic": 0, "dermoscopic": 1}
    if train_ds.class_to_idx != expected:
        raise ValueError(f"Unexpected class mapping: {train_ds.class_to_idx}. Expected {expected}.")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_validator_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=LR)

    best_acc = 0.0
    os.makedirs("models", exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                preds = model(images).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / max(total, 1)
        print(f"Epoch {epoch}/{EPOCHS} - Val Accuracy: {val_acc:.4f}")
        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), OUTPUT_PATH)

    print(f"Saved best validator model to {OUTPUT_PATH} (Val Accuracy: {best_acc:.4f})")


if __name__ == "__main__":
    main()
