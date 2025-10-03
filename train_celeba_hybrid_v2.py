import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import matplotlib.pyplot as plt

# Tăng tốc conv cho batch size cố định
torch.backends.cudnn.benchmark = True

# Import models và data
from data.celeba_generator import create_celeba_dataloaders
from models.hybrid_attention_model import HybridAttentionFaceRecognitionModel


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


class CelebAHybridTrainer:
    def __init__(self, batch_size=32, learning_rate=0.001, device=None):
        self.device = device if device else pick_device()
        self.batch_size = batch_size
        self.learning_rate = learning_rate

        print(" CelebA Hybrid Attention Trainer")
        print(f"    Batch Size: {batch_size}")
        print(f"    Learning Rate: {learning_rate}")
        print(f"    Device: {self.device}")
        if self.device.type == "cuda":
            print(f"    GPU: {torch.cuda.get_device_name(0)}")

        # ⚠️ Hãy chỉnh create_celeba_dataloaders để có pin_memory/persistent_workers (xem ghi chú bên dưới)
        self.train_loader, self.val_loader, self.num_classes = create_celeba_dataloaders(
            batch_size=batch_size,
            num_workers=8,
            # Nếu hàm hiện tại chưa có các tham số này, thêm chúng vào file data/celeba_generator.py
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=4,
        )

        # Model
        self.model = HybridAttentionFaceRecognitionModel(num_classes=self.num_classes).to(self.device)
        print("Using Full Hybrid Attention Model")

        # Loss + Optim
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=1e-4,
            betas=(0.9, 0.999),
        )

        # AMP scaler
        self.scaler = GradScaler(enabled=(self.device.type == "cuda"))

        # Scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=50, eta_min=1e-6
        )

        # Logging
        self.log_dir = f"logs/celeba_full_{int(time.time())}"
        self.writer = SummaryWriter(self.log_dir)

        # Checkpoints
        self.checkpoint_dir = Path("checkpoints")
        self.checkpoint_dir.mkdir(exist_ok=True)

        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
        self.logged_lrs = []
        self.best_val_acc = 0.0

        print(f"    Dataset: {len(self.train_loader):,} train | {len(self.val_loader):,} val batches")
        print(f"    Classes: {self.num_classes}")

    def load_checkpoint(self, checkpoint_path=None):
        if checkpoint_path is None:
            checkpoint_path = self.checkpoint_dir / "celeba_full_latest.pt"
        if not checkpoint_path.exists():
            print(f" No checkpoint found at {checkpoint_path}")
            return 0, 0.0

        print(f" Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        start_epoch = checkpoint["epoch"]
        self.best_val_acc = checkpoint["best_val_acc"]
        self.train_losses = checkpoint.get("train_losses", [])
        self.val_losses = checkpoint.get("val_losses", [])
        self.val_accuracies = checkpoint.get("val_accuracies", [])
        self.logged_lrs = checkpoint.get("logged_lrs", [])

        print(f" Loaded checkpoint - Epoch: {start_epoch}, Best Val Acc: {self.best_val_acc:.2f}%")
        return start_epoch, self.best_val_acc

    def save_checkpoint(self, epoch, val_acc, is_best=False):
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_acc": self.best_val_acc,
            "val_acc": val_acc,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "val_accuracies": self.val_accuracies,
            "logged_lrs": self.logged_lrs,
        }
        latest_path = self.checkpoint_dir / "celeba_full_latest.pt"
        torch.save(checkpoint, latest_path)

        if is_best:
            best_path = self.checkpoint_dir / "celeba_full_best.pt"
            torch.save(checkpoint, best_path)
            print(f" Saved best checkpoint: {val_acc:.2f}% accuracy")

    def train_epoch(self, epoch):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")

        for batch_idx, (rgb_batch, depth_batch, labels) in enumerate(pbar):
            # ⬇⬇⬇ CHUYỂN DỮ LIỆU SANG GPU (non_blocking để overlap copy + compute)
            rgb_batch = rgb_batch.to(self.device, non_blocking=True)
            depth_batch = depth_batch.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            if batch_idx == 0 and self.device.type == "cuda":
                print(f"    [GPU mem] allocated={torch.cuda.memory_allocated()/1e6:.1f} MB, reserved={torch.cuda.memory_reserved()/1e6:.1f} MB")

            self.optimizer.zero_grad(set_to_none=True)

            # AMP forward + backward
            with autocast(enabled=(self.device.type == "cuda")):
                outputs = self.model(rgb_batch, depth_batch)
                loss = self.criterion(outputs, labels)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # Stats
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            acc = 100.0 * correct / total
            pbar.set_postfix({"Loss": f"{running_loss/(batch_idx+1):.3f}", "Acc": f"{acc:.2f}%"})

            # Log TB thưa hơn để giảm overhead
            if batch_idx % 200 == 0:
                global_step = (epoch - 1) * len(self.train_loader) + batch_idx
                self.writer.add_scalar("train/loss", loss.item(), global_step)
                self.writer.add_scalar("train/accuracy", acc, global_step)

        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100.0 * correct / total
        self.train_losses.append(epoch_loss)
        return epoch_loss, epoch_acc

    def validate(self, epoch):
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for rgb_batch, depth_batch, labels in tqdm(self.val_loader, desc="Validation"):
                rgb_batch = rgb_batch.to(self.device, non_blocking=True)
                depth_batch = depth_batch.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                with autocast(enabled=(self.device.type == "cuda")):
                    outputs = self.model(rgb_batch, depth_batch)
                    loss = self.criterion(outputs, labels)

                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        val_loss = running_loss / len(self.val_loader)
        val_acc = 100.0 * correct / total

        self.val_losses.append(val_loss)
        self.val_accuracies.append(val_acc)

        self.writer.add_scalar("val/loss", val_loss, epoch)
        self.writer.add_scalar("val/accuracy", val_acc, epoch)

        return val_loss, val_acc

    def train(self, num_epochs=25, resume=True):
        print("\n Starting CelebA Full Hybrid Training")
        print(f"    Epochs: {num_epochs}")
        print(f"    Resume: {resume}")
        print("-" * 50)

        start_epoch = 0
        if resume:
            start_epoch, _ = self.load_checkpoint()

        for epoch in range(start_epoch + 1, num_epochs + 1):
            print(f"\n Epoch {epoch}/{num_epochs}")

            # Train
            train_loss, train_acc = self.train_epoch(epoch)

            # Validate
            val_loss, val_acc = self.validate(epoch)

            # Scheduler + log LR
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.logged_lrs.append(current_lr)
            self.writer.add_scalar("train/lr", current_lr, epoch)

            # Best
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc

            # Save
            self.save_checkpoint(epoch, val_acc, is_best)

            # Print
            print(" Results:")
            print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"   Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.2f}%")
            print(f"   Best Val Acc: {self.best_val_acc:.2f}%")
            print(f"   LR: {current_lr:.2e}")

        print("\n Training Complete!")
        print(f"    Best Validation Accuracy: {self.best_val_acc:.2f}%")

        self.plot_training_curves()
        return self.best_val_acc

    def plot_training_curves(self):
        plt.figure(figsize=(15, 5))

        # Loss
        plt.subplot(1, 3, 1)
        plt.plot(self.train_losses, label="Train Loss")
        plt.plot(self.val_losses, label="Val Loss")
        plt.title("Training and Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True)

        # Val Accuracy
        plt.subplot(1, 3, 2)
        plt.plot(self.val_accuracies, label="Val Accuracy")
        plt.title("Validation Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy (%)")
        plt.legend()
        plt.grid(True)

        # LR (dùng logged_lrs đã ghi lại sau mỗi epoch)
        plt.subplot(1, 3, 3)
        plt.plot(range(1, len(self.logged_lrs) + 1), self.logged_lrs, label="Learning Rate")
        plt.title("Learning Rate Schedule")
        plt.xlabel("Epoch")
        plt.ylabel("Learning Rate")
        plt.legend()
        plt.grid(True)
        plt.yscale("log")

        plt.tight_layout()
        out_path = self.checkpoint_dir / "celeba_full_training_curves.png"
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.show()
        print(f" Training curves saved to {out_path}")


def main():
    print(" CELEBA HYBRID ATTENTION TRAINING")
    print("=" * 50)

    config = {
        "batch_size": 64,
        "learning_rate": 5e-4,
        "num_epochs": 65,
    }

    print(" Configuration:")
    for key, value in config.items():
        print(f"   {key}: {value}")

    trainer = CelebAHybridTrainer(
        batch_size=config["batch_size"],
        learning_rate=config["learning_rate"],
    )

    best_accuracy = trainer.train(num_epochs=config["num_epochs"])

    print("\n FINAL RESULTS:")
    print(f"    Best Validation Accuracy: {best_accuracy:.2f}%")
    print("    CelebA Hybrid Attention Training Complete!")


if __name__ == "__main__":
    main()
