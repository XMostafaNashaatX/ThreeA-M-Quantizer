"""
cifar10_utils.py -- Real CIFAR-10 data loaders and a simple pre-trained CNN.

Provides:
  - SimpleCIFAR10Net : A small, FX-traceable CNN that reaches ~78-82% accuracy
  - get_cifar10_loaders() : calibration / validation / train DataLoaders
  - pretrain_model()      : train the CNN from scratch if no checkpoint exists
  - load_pretrained()     : load the pre-trained checkpoint
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# ──────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
NUM_CLASSES = 10
CHECKPOINT_PATH = Path(__file__).parent / "cifar10_cnn.pt"


# ──────────────────────────────────────────────────────────────────────
# Simple CNN (FX-traceable, no dynamic control flow)
# ──────────────────────────────────────────────────────────────────────

class SimpleCIFAR10Net(nn.Module):
    """
    A compact CNN for CIFAR-10 (32x32 RGB).

    Architecture:
        Conv(3->32) -> BN -> ReLU ->
        Conv(32->64) -> BN -> ReLU -> MaxPool ->
        Conv(64->128) -> BN -> ReLU -> MaxPool ->
        AdaptiveAvgPool -> Flatten ->
        Linear(128->256) -> ReLU -> Dropout ->
        Linear(256->10)

    Reaches ~78-82% accuracy in 20 epochs.
    Fully FX-traceable (no if/for in forward).
    """

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        # Block 1
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()

        # Block 2
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)

        # Block 3
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2)

        # Classifier
        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.relu4 = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))
        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.dropout(self.relu4(self.fc1(x)))
        x = self.fc2(x)
        return x


# ──────────────────────────────────────────────────────────────────────
# Data Loaders
# ──────────────────────────────────────────────────────────────────────

def get_cifar10_loaders(
    data_dir: str = "./data",
    batch_size: int = 64,
    calib_size: int = 500,
    val_size: int = 2000,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader, DataLoader]:
    """
    Download CIFAR-10 and return four DataLoaders:

        1. full_train_loader  -- full training set  (for pre-training)
        2. calib_loader       -- small calibration subset (for PTQ)
        3. val_loader         -- validation subset  (for fitness evaluation)
        4. qat_train_loader   -- training data for QAT fine-tuning

    The test set is split into calibration + validation subsets.
    """
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    # Download datasets
    train_dataset = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform,
    )
    test_dataset = datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=eval_transform,
    )

    # For QAT fine-tuning, use training set WITH augmentation for robustness
    qat_train_dataset = datasets.CIFAR10(
        root=data_dir, train=True, download=False, transform=train_transform,
    )
    # Use 20,000 samples for QAT (enough data to learn without overfitting)
    qat_indices = list(range(20000))
    qat_subset = Subset(qat_train_dataset, qat_indices)

    # Split test set: first N for calibration, next M for validation
    calib_indices = list(range(calib_size))
    val_indices = list(range(calib_size, calib_size + val_size))
    calib_subset = Subset(test_dataset, calib_indices)
    val_subset = Subset(test_dataset, val_indices)

    full_train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers,
    )
    calib_loader = DataLoader(
        calib_subset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_subset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers,
    )
    qat_train_loader = DataLoader(
        qat_subset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers,
    )

    print(f"  CIFAR-10 loaded:")
    print(f"    Training:    {len(train_dataset):>6d} samples")
    print(f"    Calibration: {len(calib_subset):>6d} samples")
    print(f"    Validation:  {len(val_subset):>6d} samples")
    print(f"    QAT train:   {len(qat_subset):>6d} samples")

    return full_train_loader, calib_loader, val_loader, qat_train_loader


# ──────────────────────────────────────────────────────────────────────
# Pre-training
# ──────────────────────────────────────────────────────────────────────

@torch.no_grad()
def _eval_accuracy(model: nn.Module, loader: DataLoader, device: str) -> float:
    model.eval()
    correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        preds = model(imgs).argmax(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total if total > 0 else 0.0


def pretrain_model(
    epochs: int = 20,
    lr: float = 1e-3,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    data_dir: str = "./data",
) -> SimpleCIFAR10Net:
    """
    Train SimpleCIFAR10Net on CIFAR-10 from scratch.
    Saves best checkpoint to CHECKPOINT_PATH.
    """
    print(f"\n  Pre-training SimpleCIFAR10Net for {epochs} epochs on {device}...")

    model = SimpleCIFAR10Net().to(device)
    train_loader, _, val_loader, _ = get_cifar10_loaders(data_dir=data_dir)

    optimizer = Adam(model.parameters(), lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        val_acc = _eval_accuracy(model, val_loader, device)
        lr_now = scheduler.get_last_lr()[0]
        scheduler.step()

        print(
            f"    Epoch {epoch:>2d}/{epochs} | "
            f"Loss: {avg_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"LR: {lr_now:.2e}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), CHECKPOINT_PATH)

    print(f"  Best validation accuracy: {best_acc:.4f}")
    print(f"  Checkpoint saved to: {CHECKPOINT_PATH}")

    # Load best checkpoint
    model.load_state_dict(torch.load(CHECKPOINT_PATH, weights_only=True))
    model.eval()
    return model


def load_pretrained(
    device: str = "cpu",
) -> SimpleCIFAR10Net:
    """Load the pre-trained SimpleCIFAR10Net from checkpoint."""
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"No checkpoint found at {CHECKPOINT_PATH}. "
            f"Run pretrain_model() first."
        )
    model = SimpleCIFAR10Net()
    model.load_state_dict(
        torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    )
    model.eval()
    print(f"  Loaded pre-trained model from {CHECKPOINT_PATH}")
    return model
