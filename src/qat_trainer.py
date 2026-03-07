"""
qat_trainer.py -- Module 5: QAT Fine-Tuning Loop.

Implements Quantization-Aware Training with:
  - FakeQuantize-based forward pass (STE gradient flow is automatic)
  - Adam optimiser with a low learning rate (1e-4)
  - Cosine Annealing LR scheduler
  - GPU support (FakeQuantize works on CUDA)
  - Final ``convert_fx`` call to produce the integer-only model
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.ao.quantization.quantize_fx import convert_fx


# ──────────────────────────────────────────────────────────────────────
# QAT Trainer
# ──────────────────────────────────────────────────────────────────────

class QATTrainer:
    """
    Encapsulates the QAT fine-tuning loop with GPU support.

    The Straight-Through Estimator (STE) is handled transparently by
    PyTorch's ``FakeQuantize`` modules: during the forward pass they
    quantize -> dequantize the tensor (introducing rounding error),
    and during the backward pass they pass gradients through unchanged
    (as if the rounding never happened). No manual STE code is needed.

    Parameters
    ----------
    qat_model : nn.Module
        Output of ``prepare_qat_fx`` (should already be seeded with
        PTQ parameters via ``handoff.seed_fakequant_params``).
    train_loader : DataLoader
        Training data.
    val_loader : DataLoader
        Validation data for per-epoch accuracy reporting.
    epochs : int
        Number of fine-tuning epochs (default 5).
    lr : float
        Initial learning rate (default 1e-4).
    device : str
        Device for QAT training ('cuda' or 'cpu'). FakeQuantize
        supports CUDA, so GPU acceleration works during QAT.
        The final ``convert_fx`` moves the model back to CPU since
        quantized integer ops only run on CPU.
    """

    def __init__(
        self,
        qat_model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 5,
        lr: float = 1e-4,
        device: str = "cpu",
        epoch_callback=None,
    ):
        self.device = device
        self.model = qat_model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.epochs = epochs
        self.lr = lr

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = Adam(self.model.parameters(), lr=lr)
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=epochs,
            eta_min=1e-6,
        )
        self.epoch_callback = epoch_callback

    # ── Training ──────────────────────────────────────────────────

    def train_one_epoch(self, epoch: int) -> float:
        """Run one training epoch. Returns average loss."""
        self.model.train()
        running_loss = 0.0
        n_batches = 0

        for images, labels in self.train_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()

            # Forward pass -- FakeQuantize applies quant->dequant with STE.
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            # Backward pass -- gradients flow through FakeQuantize via STE.
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
            n_batches += 1

        return running_loss / max(n_batches, 1)

    # ── Validation ────────────────────────────────────────────────

    @torch.no_grad()
    def validate(self) -> float:
        """Return top-1 accuracy on the validation set."""
        self.model.eval()
        correct = 0
        total = 0
        for images, labels in self.val_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            outputs = self.model(images)
            _, preds = outputs.max(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        return correct / total if total > 0 else 0.0

    # ── Full Training Loop ────────────────────────────────────────

    def run(self) -> nn.Module:
        """
        Execute the full QAT fine-tuning loop and return the final
        integer-quantised model.

        Returns
        -------
        nn.Module
            The fully quantised model after ``convert_fx``.
        """
        print("\n" + "=" * 60)
        print("  MODULE 5: QAT FINE-TUNING (STE)")
        print("=" * 60)
        print(f"  Device: {self.device}")

        for epoch in range(1, self.epochs + 1):
            avg_loss = self.train_one_epoch(epoch)
            val_acc = self.validate()
            current_lr = self.scheduler.get_last_lr()[0]

            print(
                f"  Epoch {epoch}/{self.epochs} | "
                f"Loss: {avg_loss:.4f} | "
                f"Val Acc: {val_acc:.4f} | "
                f"LR: {current_lr:.2e}"
            )

            self.scheduler.step()

            if self.epoch_callback is not None:
                self.epoch_callback({
                    "epoch": epoch,
                    "loss": avg_loss,
                    "val_acc": val_acc,
                    "lr": current_lr,
                })

        # ── Convert to final integer model ──
        # Quantized integer ops only run on CPU, so move back.
        self.model.cpu()
        self.model.eval()
        final_model = convert_fx(self.model)
        print("[QAT] Final integer-quantised model produced via convert_fx.")

        # Report final accuracy (on CPU since it's a quantized model)
        final_acc = self._eval_final(final_model)
        print(f"[QAT] Final quantised model accuracy: {final_acc:.4f}")

        return final_model

    @torch.no_grad()
    def _eval_final(self, model: nn.Module) -> float:
        """Evaluate the fully-quantised (post-convert) model on CPU."""
        model.eval()
        correct = 0
        total = 0
        for images, labels in self.val_loader:
            # Quantized model runs on CPU only
            outputs = model(images.cpu())
            _, preds = outputs.max(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        return correct / total if total > 0 else 0.0
