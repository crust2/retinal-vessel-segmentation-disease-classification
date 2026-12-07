"""Training loop for disease classification with checkpointing and history tracking."""

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import CATEGORIES
from .utils import compute_metrics


class DiseaseTrainer:
    """Training manager for paired-eye disease classification.

    Handles the training loop, validation, checkpointing, loss curves,
    and training history.

    Args:
        model: PairedEyeClassifier instance.
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data.
        criterion: Loss function (BCEWithLogitsLoss).
        optimizer: Optimizer instance.
        scheduler: Optional learning rate scheduler.
        device: torch device.
        checkpoint_dir: Directory for saving checkpoints.
        categories: Category names.
        early_stopping_patience: Optional epochs without improvement before stopping.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler=None,
        device: torch.device = torch.device("cpu"),
        checkpoint_dir: str = "checkpoints/disease",
        categories: list[str] = CATEGORIES,
        early_stopping_patience: int = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.categories = categories
        self.early_stopping_patience = early_stopping_patience
        self.epochs_without_improvement = 0
        self.log_file = self.checkpoint_dir / "train.log"

        self.history = {
            "train_loss": [],
            "val_loss": [],
            "val_macro_f1": [],
            "val_macro_auc": [],
            "lr": [],
        }
        self.best_val_loss = float("inf")
        self.best_epoch = -1

    def _log(self, message: str, to_console: bool = True):
        """Log message with timestamp to both console and train.log."""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        formatted = f"[{timestamp}] {message}"
        if to_console:
            print(formatted, flush=True)
        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(formatted + "\n")
        except Exception:
            pass

    def resume(self, checkpoint_path: str) -> int:
        """Resume training from checkpoint. Returns starting epoch."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if self.scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
            try:
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            except Exception:
                pass

        start_epoch = checkpoint.get("epoch", 0) + 1
        self.best_val_loss = checkpoint.get("best_val_loss", checkpoint.get("val_loss", float("inf")))
        self.best_epoch = checkpoint.get("best_epoch", checkpoint.get("epoch", -1))

        history_path = self.checkpoint_dir / "history.json"
        if history_path.exists():
            try:
                with open(history_path, "r", encoding="utf-8") as f:
                    self.history = json.load(f)
            except Exception:
                pass

        # Ensure history lists exist
        for key in ["train_loss", "val_loss", "val_macro_f1", "val_macro_auc", "lr"]:
            if key not in self.history or not isinstance(self.history[key], list):
                self.history[key] = []

        self._log(
            f"Resumed from checkpoint: {checkpoint_path} | "
            f"Completed Epoch: {checkpoint.get('epoch', '?')} | "
            f"Next Epoch: {start_epoch} | "
            f"Best Val Loss: {self.best_val_loss:.4f} (Epoch {self.best_epoch})"
        )
        return start_epoch

    def train_epoch(self, epoch: int = 1, num_epochs: int = 1) -> float:
        """Run one training epoch with live progress reporting.

        Returns:
            Average training loss for the epoch.
        """
        self.model.train()
        total_loss = 0.0
        n_batches = len(self.train_loader)
        start_t = time.time()

        pbar = tqdm(
            enumerate(self.train_loader, start=1),
            total=n_batches,
            desc=f"Epoch {epoch}/{num_epochs}",
            ascii=True,
            file=sys.stdout,
            leave=False,
            dynamic_ncols=True,
        )

        for batch_idx, batch in pbar:
            left = batch["left_image"].to(self.device)
            right = batch["right_image"].to(self.device)
            labels = batch["labels"].to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(left, right)
            loss = self.criterion(logits, labels)
            loss.backward()
            self.optimizer.step()

            batch_loss = loss.item()
            total_loss += batch_loss
            avg_loss = total_loss / batch_idx

            elapsed = time.time() - start_t
            rate = elapsed / batch_idx if batch_idx > 0 else 0.0
            eta = rate * (n_batches - batch_idx)

            elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))
            eta_str = time.strftime("%H:%M:%S", time.gmtime(eta))

            pbar.set_postfix({"loss": f"{batch_loss:.4f}", "avg": f"{avg_loss:.4f}"}, refresh=True)

            # Print explicit formatted progress line periodically (batch 1, every 10 batches, and completion)
            if batch_idx == 1 or batch_idx % 10 == 0 or batch_idx == n_batches:
                progress_line = (
                    f"Epoch {epoch}/{num_epochs} | Batch {batch_idx}/{n_batches} | "
                    f"Train Loss: {avg_loss:.4f} | Elapsed: {elapsed_str} | ETA: {eta_str}"
                )
                pbar.write(progress_line)
                self._log(progress_line, to_console=False)
                sys.stdout.flush()

        pbar.close()
        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def validate(self, epoch: int = 1, num_epochs: int = 1) -> tuple[float, dict]:
        """Run validation and compute metrics.

        Returns:
            Tuple of (val_loss, metrics_dict).
        """
        self.model.eval()
        total_loss = 0.0
        n_batches = len(self.val_loader)
        start_t = time.time()
        all_labels = []
        all_probs = []

        pbar = tqdm(
            enumerate(self.val_loader, start=1),
            total=n_batches,
            desc=f"Val {epoch}/{num_epochs}",
            ascii=True,
            file=sys.stdout,
            leave=False,
            dynamic_ncols=True,
        )

        for batch_idx, batch in pbar:
            left = batch["left_image"].to(self.device)
            right = batch["right_image"].to(self.device)
            labels = batch["labels"].to(self.device)

            logits = self.model(left, right)
            loss = self.criterion(logits, labels)

            probs = torch.sigmoid(logits)
            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

            batch_loss = loss.item()
            total_loss += batch_loss
            avg_loss = total_loss / batch_idx

            elapsed = time.time() - start_t
            rate = elapsed / batch_idx if batch_idx > 0 else 0.0
            eta = rate * (n_batches - batch_idx)

            elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))
            eta_str = time.strftime("%H:%M:%S", time.gmtime(eta))

            pbar.set_postfix({"val_loss": f"{batch_loss:.4f}", "avg": f"{avg_loss:.4f}"}, refresh=True)

            if batch_idx == 1 or batch_idx % 10 == 0 or batch_idx == n_batches:
                val_progress_line = (
                    f"Val {epoch}/{num_epochs} | Batch {batch_idx}/{n_batches} | "
                    f"Val Loss: {avg_loss:.4f} | Elapsed: {elapsed_str} | ETA: {eta_str}"
                )
                pbar.write(val_progress_line)
                self._log(val_progress_line, to_console=False)
                sys.stdout.flush()

        pbar.close()
        val_loss = total_loss / max(n_batches, 1)

        all_labels = np.concatenate(all_labels, axis=0)
        all_probs = np.concatenate(all_probs, axis=0)
        all_preds = (all_probs >= 0.5).astype(float)

        metrics = compute_metrics(
            all_labels, all_preds, all_probs, self.categories
        )

        return val_loss, metrics

    def train(self, num_epochs: int, start_epoch: int = 1) -> dict:
        """Run full training loop with detailed epoch summaries and checkpointing.

        Args:
            num_epochs: Total number of epochs to train up to.
            start_epoch: Epoch number to start/resume from (default: 1).

        Returns:
            Training history dictionary.
        """
        self._log(f"Starting training from epoch {start_epoch} up to {num_epochs}")
        self._log(f"Train samples: {len(self.train_loader.dataset)} ({len(self.train_loader)} batches)")
        self._log(f"Val samples:   {len(self.val_loader.dataset)} ({len(self.val_loader)} batches)")
        self._log(f"Device:        {self.device}")
        self._log(f"Checkpoint dir:{self.checkpoint_dir}\n")

        start_time = time.time()

        for epoch in range(start_epoch, num_epochs + 1):
            epoch_start = time.time()

            # Train
            train_loss = self.train_epoch(epoch=epoch, num_epochs=num_epochs)

            # Validate
            val_loss, val_metrics = self.validate(epoch=epoch, num_epochs=num_epochs)

            # LR scheduler step
            current_lr = self.optimizer.param_groups[0]["lr"]
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            # Record history
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_macro_f1"].append(val_metrics["macro"]["f1"])
            self.history["val_macro_auc"].append(
                val_metrics["macro"].get("roc_auc") or 0.0
            )
            self.history["lr"].append(current_lr)

            epoch_time = time.time() - epoch_start

            # Save checkpoint (last)
            self._save_checkpoint(epoch, val_loss, "last.pt")

            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                self._save_checkpoint(epoch, val_loss, "best.pt")
                self.epochs_without_improvement = 0
            else:
                self.epochs_without_improvement += 1

            # Save history & loss curves after EVERY epoch
            self.history["best_epoch"] = self.best_epoch
            self.history["best_val_loss"] = self.best_val_loss
            self._save_history()
            self._save_loss_curves()

            # Print detailed epoch summary immediately after each epoch
            auc_val = val_metrics['macro'].get('roc_auc')
            auc_str = f"{auc_val:.4f}" if auc_val is not None else "N/A"
            best_marker = " [NEW BEST CHECKPOINT]" if is_best else ""

            summary_box = (
                f"\n{'='*72}\n"
                f"EPOCH {epoch:2d}/{num_epochs:2d} SUMMARY{best_marker}\n"
                f"{'-'*72}\n"
                f"  Train Loss:       {train_loss:.4f}\n"
                f"  Val Loss:         {val_loss:.4f}\n"
                f"  Val F1 (macro):   {val_metrics['macro']['f1']:.4f}\n"
                f"  Val F1 (micro):   {val_metrics['micro']['f1']:.4f}\n"
                f"  Val AUC (macro):  {auc_str}\n"
                f"  Learning Rate:    {current_lr:.6f}\n"
                f"  Epoch Duration:   {epoch_time:.1f}s ({epoch_time/60:.2f} min)\n"
                f"  Best Val Loss:    {self.best_val_loss:.4f} (Epoch {self.best_epoch})\n"
                f"{'='*72}\n"
            )
            self._log(summary_box, to_console=True)
            sys.stdout.flush()

            # Early stopping check
            if (
                self.early_stopping_patience is not None
                and self.epochs_without_improvement >= self.early_stopping_patience
            ):
                self._log(
                    f"\nEarly stopping triggered: no improvement for "
                    f"{self.epochs_without_improvement} consecutive epochs."
                )
                break

        total_time = time.time() - start_time
        self.history["total_training_time_seconds"] = total_time
        self.history["best_epoch"] = self.best_epoch
        self.history["best_val_loss"] = self.best_val_loss

        # Final save of training artifacts
        self._save_history()
        self._save_loss_curves()

        self._log(f"\nTraining complete in {total_time:.1f}s ({total_time/60:.2f} min)")
        self._log(f"Best epoch: {self.best_epoch} (val_loss={self.best_val_loss:.4f})")

        return self.history

    def _save_checkpoint(self, epoch: int, val_loss: float, filename: str):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
            "val_loss": val_loss,
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
        }
        torch.save(checkpoint, self.checkpoint_dir / filename)

    def _save_history(self):
        """Save training history to JSON."""
        history_path = self.checkpoint_dir / "history.json"
        # Convert any non-serializable values
        serializable = {}
        for k, v in self.history.items():
            if isinstance(v, list):
                serializable[k] = [float(x) if isinstance(x, (float, int, np.floating)) else x for x in v]
            else:
                serializable[k] = v
        with open(history_path, "w") as f:
            json.dump(serializable, f, indent=2)

    def _save_loss_curves(self):
        """Save training/validation loss curves plot."""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Loss curves
        axes[0].plot(self.history["train_loss"], label="Train Loss")
        axes[0].plot(self.history["val_loss"], label="Val Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title("Training vs Validation Loss")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # F1 curve
        axes[1].plot(self.history["val_macro_f1"], label="Val Macro F1", color="green")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("F1 Score")
        axes[1].set_title("Validation Macro F1")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        # Learning rate
        axes[2].plot(self.history["lr"], label="Learning Rate", color="orange")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("LR")
        axes[2].set_title("Learning Rate Schedule")
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.checkpoint_dir / "loss_curves.png", dpi=150)
        plt.close(fig)
