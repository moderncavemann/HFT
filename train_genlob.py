#!/usr/bin/env python3
"""
Training Script for GenLOB-Diff World Model
============================================
Optimized for Apple Silicon M3 Ultra with MPS acceleration.

Features:
- Mixed precision training (where supported)
- Gradient accumulation for effective large batches
- Cosine annealing learning rate
- Exponential Moving Average (EMA) for stable generation
- Comprehensive logging and checkpointing

Author: HFT World Model Project (KDD 2026)
"""

import os
import sys
import json
import time
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim.lr_scheduler import CosineAnnealingLR

# Add models to path
sys.path.insert(0, str(Path(__file__).parent))
from models.genlob_diff import GenLOBDiffusion, GenLOBConfig, DiffusionScheduler

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class TrainingConfig:
    """Training configuration."""

    # Data
    data_path: str = "./data/processed/BTCUSDT_LOB_L10_seq100.npz"
    hist_len: int = 90       # History window
    pred_len: int = 10       # Prediction window

    # Model
    hidden_dim: int = 128
    time_dim: int = 64
    action_dim: int = 5
    n_res_blocks: int = 4
    dropout: float = 0.1

    # Diffusion
    timesteps: int = 1000
    beta_schedule: str = "cosine"  # "linear" or "cosine"

    # Training
    batch_size: int = 256       # Effective batch size
    grad_accum_steps: int = 2   # Gradient accumulation
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    epochs: int = 100
    warmup_epochs: int = 5

    # Physics Constraints
    use_physics_loss: bool = True       # Enable no-crossed-book constraint
    physics_loss_weight: float = 0.1    # Weight for physics constraint loss
    num_levels: int = 10                # Number of price levels in LOB

    # EMA
    use_ema: bool = True
    ema_decay: float = 0.9999

    # Validation
    val_split: float = 0.05
    val_every: int = 5          # Validate every N epochs

    # Checkpointing
    save_dir: str = "./checkpoints"
    save_every: int = 10
    resume_checkpoint: Optional[str] = None  # Path to checkpoint to resume from

    # Device
    device: str = "auto"        # "auto", "mps", "cuda", "cpu"

    # Reproducibility
    seed: int = 42


# =============================================================================
# Dataset
# =============================================================================

class LOBSequenceDataset(Dataset):
    """
    Dataset for LOB sequences.

    Splits each sequence into:
    - history: first hist_len timesteps
    - target: last pred_len timesteps
    """

    def __init__(
        self,
        data_path: str,
        hist_len: int = 90,
        pred_len: int = 10,
        transform: Optional[callable] = None
    ):
        logger.info(f"Loading data from {data_path}...")

        # Load data
        raw_data = np.load(data_path)['data']  # (N, 100, 40)

        # Transpose to (N, 40, 100) for Conv1d
        raw_data = np.transpose(raw_data, (0, 2, 1)).astype(np.float32)

        self.hist_len = hist_len
        self.pred_len = pred_len

        # Split into history and target
        self.history = raw_data[:, :, :hist_len]   # (N, 40, 90)
        self.target = raw_data[:, :, hist_len:]    # (N, 40, 10)

        # Verify shapes
        assert self.history.shape[2] == hist_len
        assert self.target.shape[2] == pred_len

        self.transform = transform

        logger.info(f"Dataset loaded: {len(self)} samples")
        logger.info(f"  History shape: {self.history.shape}")
        logger.info(f"  Target shape:  {self.target.shape}")

    def __len__(self) -> int:
        return len(self.history)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        history = torch.from_numpy(self.history[idx])
        target = torch.from_numpy(self.target[idx])

        # Generate dummy action (will be replaced with real actions later)
        # Action: [direction, size, aggressiveness, duration, urgency]
        action = torch.zeros(5)

        return {
            'history': history,
            'target': target,
            'action': action
        }


# =============================================================================
# EMA
# =============================================================================

class EMA:
    """Exponential Moving Average for model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}

        # Initialize shadow weights
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    @torch.no_grad()
    def update(self):
        """Update shadow weights."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = (
                    self.decay * self.shadow[name] +
                    (1 - self.decay) * param.data
                )

    def apply_shadow(self):
        """Apply shadow weights to model."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self):
        """Restore original weights."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]


# =============================================================================
# Trainer
# =============================================================================

class GenLOBTrainer:
    """Trainer for GenLOB-Diff model."""

    def __init__(self, config: TrainingConfig):
        self.config = config

        # Setup device
        if config.device == "auto":
            if torch.backends.mps.is_available():
                self.device = torch.device("mps")
            elif torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(config.device)

        logger.info(f"Using device: {self.device}")

        # Set seed
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)

        # Create directories
        self.save_dir = Path(config.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Initialize components
        self._setup_data()
        self._setup_model()
        self._setup_training()

        # Resume from checkpoint if specified
        self.start_epoch = 1
        if config.resume_checkpoint:
            self._load_checkpoint(config.resume_checkpoint)

    def compute_physics_loss(self, x_0_pred: torch.Tensor) -> torch.Tensor:
        """
        Compute physics constraint loss to prevent crossed book.

        In a valid LOB:
        - Ask prices must be >= Bid prices at each level
        - Higher levels should have worse prices (ask increases, bid decreases)

        Args:
            x_0_pred: Predicted clean sample (B, 40, T)
                      Feature order: [ask_price_1..N, ask_vol_1..N, bid_price_1..N, bid_vol_1..N]

        Returns:
            Physics constraint loss
        """
        num_levels = self.config.num_levels

        # Extract price channels
        # Feature order: [ask_price (0:10), ask_vol (10:20), bid_price (20:30), bid_vol (30:40)]
        ask_prices = x_0_pred[:, 0:num_levels, :]      # (B, 10, T)
        bid_prices = x_0_pred[:, 2*num_levels:3*num_levels, :]  # (B, 10, T)

        # Constraint 1: Ask must be >= Bid at each level
        # Loss when bid > ask (crossed book)
        crossed_book_loss = torch.mean(torch.relu(bid_prices - ask_prices))

        # Constraint 2: Ask prices should be monotonically increasing (level 1 < level 2 < ...)
        # Loss when ask[i] > ask[i+1] (inverted ask ladder)
        ask_ladder_violations = torch.relu(ask_prices[:, :-1, :] - ask_prices[:, 1:, :])
        ask_ladder_loss = torch.mean(ask_ladder_violations)

        # Constraint 3: Bid prices should be monotonically decreasing (level 1 > level 2 > ...)
        # Loss when bid[i] < bid[i+1] (inverted bid ladder)
        bid_ladder_violations = torch.relu(bid_prices[:, 1:, :] - bid_prices[:, :-1, :])
        bid_ladder_loss = torch.mean(bid_ladder_violations)

        # Combined physics loss
        physics_loss = crossed_book_loss + 0.5 * (ask_ladder_loss + bid_ladder_loss)

        return physics_loss

    def _setup_data(self):
        """Setup data loaders."""
        # Create dataset
        full_dataset = LOBSequenceDataset(
            self.config.data_path,
            self.config.hist_len,
            self.config.pred_len
        )

        # Split into train/val
        val_size = int(len(full_dataset) * self.config.val_split)
        train_size = len(full_dataset) - val_size

        self.train_dataset, self.val_dataset = random_split(
            full_dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(self.config.seed)
        )

        # Create data loaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size // self.config.grad_accum_steps,
            shuffle=True,
            num_workers=0,  # MPS works best with num_workers=0
            pin_memory=True,
            drop_last=True
        )

        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True
        )

        logger.info(f"Train samples: {len(self.train_dataset):,}")
        logger.info(f"Val samples:   {len(self.val_dataset):,}")

    def _setup_model(self):
        """Setup model and diffusion scheduler."""
        # Model config
        model_config = GenLOBConfig(
            input_dim=40,
            seq_len=self.config.pred_len,
            hist_len=self.config.hist_len,
            hidden_dim=self.config.hidden_dim,
            time_dim=self.config.time_dim,
            action_dim=self.config.action_dim,
            n_res_blocks=self.config.n_res_blocks,
            dropout=self.config.dropout,
            timesteps=self.config.timesteps
        )

        self.model = GenLOBDiffusion(model_config).to(self.device)
        logger.info(f"Model parameters: {self.model.get_num_params():,}")

        # Diffusion scheduler
        self.scheduler = DiffusionScheduler(
            timesteps=self.config.timesteps,
            schedule=self.config.beta_schedule
        ).to(self.device)

        # EMA
        if self.config.use_ema:
            self.ema = EMA(self.model, self.config.ema_decay)

    def _setup_training(self):
        """Setup optimizer and scheduler."""
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )

        # Cosine annealing with warmup
        total_steps = len(self.train_loader) * self.config.epochs
        warmup_steps = len(self.train_loader) * self.config.warmup_epochs

        self.lr_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps - warmup_steps,
            eta_min=self.config.learning_rate * 0.01
        )

        self.warmup_steps = warmup_steps
        self.global_step = 0

    def _load_checkpoint(self, checkpoint_path: str):
        """Load checkpoint to resume training."""
        logger.info(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # Load model state
        self.model.load_state_dict(checkpoint['model_state_dict'])

        # Load optimizer state
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        # Load EMA if exists
        if self.config.use_ema and 'ema_shadow' in checkpoint:
            self.ema.shadow = checkpoint['ema_shadow']
            logger.info("Loaded EMA shadow weights")

        # Restore epoch and global step
        self.start_epoch = checkpoint['epoch'] + 1
        self.global_step = checkpoint.get('global_step', 0)

        logger.info(f"Resuming from epoch {self.start_epoch}, global step {self.global_step}")

    def _warmup_lr(self):
        """Linear warmup for learning rate."""
        if self.global_step < self.warmup_steps:
            lr_scale = self.global_step / self.warmup_steps
            for pg in self.optimizer.param_groups:
                pg['lr'] = self.config.learning_rate * lr_scale

    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch."""
        self.model.train()

        total_loss = 0
        total_physics_loss = 0
        num_batches = 0

        for batch_idx, batch in enumerate(self.train_loader):
            # Move to device
            history = batch['history'].to(self.device)
            target = batch['target'].to(self.device)
            action = batch['action'].to(self.device)

            # Sample random timesteps
            t = torch.randint(
                0, self.config.timesteps,
                (history.shape[0],),
                device=self.device
            )

            # Add noise to target
            x_t, noise = self.scheduler.add_noise(target, t)

            # Predict noise
            predicted_noise = self.model(x_t, t, history, action)

            # Compute diffusion loss (noise prediction)
            diffusion_loss = F.mse_loss(predicted_noise, noise)

            # Compute physics loss using x_0 prediction
            physics_loss = torch.tensor(0.0, device=self.device)
            if self.config.use_physics_loss:
                # Estimate x_0 from noise prediction: x_0 = (x_t - sqrt(1-alpha_bar) * eps) / sqrt(alpha_bar)
                # Apply to all samples but weight by confidence (lower t = more confident estimate)
                alpha_bar = self.scheduler.alphas_cumprod[t]
                sqrt_alpha_bar = torch.sqrt(alpha_bar)[:, None, None]
                sqrt_one_minus_alpha_bar = torch.sqrt(1 - alpha_bar)[:, None, None]

                # Estimate x_0
                x_0_pred = (x_t - sqrt_one_minus_alpha_bar * predicted_noise) / sqrt_alpha_bar
                x_0_pred = torch.clamp(x_0_pred, -10, 10)  # Clip for stability

                # Compute physics constraint loss
                physics_loss = self.compute_physics_loss(x_0_pred)

                # Weight by confidence: higher weight for lower t (more accurate x_0 estimate)
                confidence_weight = (1.0 - t.float() / self.config.timesteps).mean()
                physics_loss = physics_loss * confidence_weight

            # Combined loss
            loss = diffusion_loss + self.config.physics_loss_weight * physics_loss
            loss = loss / self.config.grad_accum_steps

            # Backward
            loss.backward()

            # Gradient accumulation
            if (batch_idx + 1) % self.config.grad_accum_steps == 0:
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

                # Optimizer step
                self.optimizer.step()
                self.optimizer.zero_grad()

                # Learning rate
                self._warmup_lr()
                if self.global_step >= self.warmup_steps:
                    self.lr_scheduler.step()

                # EMA update
                if self.config.use_ema:
                    self.ema.update()

                self.global_step += 1

            total_loss += diffusion_loss.item()
            total_physics_loss += physics_loss.item()
            num_batches += 1

        avg_physics_loss = total_physics_loss / num_batches
        if self.config.use_physics_loss and num_batches > 0:
            logger.debug(f"Physics loss: {avg_physics_loss:.6f}")

        return total_loss / num_batches

    @torch.no_grad()
    def validate(self) -> float:
        """Validate the model."""
        self.model.eval()

        # Use EMA weights for validation
        if self.config.use_ema:
            self.ema.apply_shadow()

        total_loss = 0
        num_batches = 0

        for batch in self.val_loader:
            history = batch['history'].to(self.device)
            target = batch['target'].to(self.device)
            action = batch['action'].to(self.device)

            # Sample random timesteps
            t = torch.randint(
                0, self.config.timesteps,
                (history.shape[0],),
                device=self.device
            )

            # Add noise
            x_t, noise = self.scheduler.add_noise(target, t)

            # Predict
            predicted_noise = self.model(x_t, t, history, action)

            # Loss
            loss = F.mse_loss(predicted_noise, noise)
            total_loss += loss.item()
            num_batches += 1

        # Restore original weights
        if self.config.use_ema:
            self.ema.restore()

        return total_loss / num_batches

    def save_checkpoint(self, epoch: int, val_loss: float):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'config': asdict(self.config)
        }

        if self.config.use_ema:
            checkpoint['ema_shadow'] = self.ema.shadow

        path = self.save_dir / f"checkpoint_epoch{epoch:03d}.pt"
        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint: {path}")

        # Also save as latest
        latest_path = self.save_dir / "checkpoint_latest.pt"
        torch.save(checkpoint, latest_path)

    def train(self):
        """Full training loop."""
        logger.info("=" * 60)
        logger.info("Starting Training")
        logger.info("=" * 60)
        logger.info(f"Config: {self.config}")

        if self.start_epoch > 1:
            logger.info(f"Resuming training from epoch {self.start_epoch}")

        best_val_loss = float('inf')
        train_losses = []
        val_losses = []

        start_time = time.time()

        for epoch in range(self.start_epoch, self.config.epochs + 1):
            epoch_start = time.time()

            # Train
            train_loss = self.train_epoch(epoch)
            train_losses.append(train_loss)

            # Validate
            if epoch % self.config.val_every == 0 or epoch == 1:
                val_loss = self.validate()
                val_losses.append(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self.save_checkpoint(epoch, val_loss)
                    logger.info(f"  New best val loss: {val_loss:.6f}")
            else:
                val_loss = val_losses[-1] if val_losses else 0

            # Log
            epoch_time = time.time() - epoch_start
            current_lr = self.optimizer.param_groups[0]['lr']

            logger.info(
                f"Epoch {epoch:3d}/{self.config.epochs} | "
                f"Train Loss: {train_loss:.6f} | "
                f"Val Loss: {val_loss:.6f} | "
                f"LR: {current_lr:.2e} | "
                f"Time: {epoch_time:.1f}s"
            )

            # Save periodic checkpoint
            if epoch % self.config.save_every == 0:
                self.save_checkpoint(epoch, val_loss)

        # Training complete
        total_time = time.time() - start_time
        logger.info("=" * 60)
        logger.info(f"Training Complete!")
        logger.info(f"Total time: {total_time/3600:.2f} hours")
        logger.info(f"Best val loss: {best_val_loss:.6f}")
        logger.info("=" * 60)

        # Save final model
        self.save_checkpoint(self.config.epochs, val_losses[-1] if val_losses else 0)

        # Save training history
        history = {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'best_val_loss': best_val_loss,
            'total_time': total_time
        }
        with open(self.save_dir / "training_history.json", 'w') as f:
            json.dump(history, f, indent=2)


# =============================================================================
# Main
# =============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Train GenLOB-Diff World Model")

    # Data
    parser.add_argument('--data', type=str, default='./data/processed/BTCUSDT_LOB_L10_seq100.npz')

    # Model
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--timesteps', type=int, default=1000)
    parser.add_argument('--beta-schedule', type=str, default='cosine')

    # Training
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)

    # Physics constraints
    parser.add_argument('--use-physics-loss', action='store_true', default=True,
                        help='Enable physics constraint loss (no crossed book)')
    parser.add_argument('--physics-loss-weight', type=float, default=0.1,
                        help='Weight for physics constraint loss')

    # Output
    parser.add_argument('--save-dir', type=str, default='./checkpoints')

    # Resume training
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')

    args = parser.parse_args()

    # Create config
    config = TrainingConfig(
        data_path=args.data,
        hidden_dim=args.hidden_dim,
        timesteps=args.timesteps,
        beta_schedule=args.beta_schedule,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        save_dir=args.save_dir,
        use_physics_loss=args.use_physics_loss,
        physics_loss_weight=args.physics_loss_weight,
        resume_checkpoint=args.resume,
    )

    # Train
    trainer = GenLOBTrainer(config)
    trainer.train()


if __name__ == '__main__':
    main()
