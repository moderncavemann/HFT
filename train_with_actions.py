#!/usr/bin/env python3
"""
Training with Real Trading Actions
===================================
Fine-tune GenLOB-Diff model with real trading actions extracted from data.

This improves action-conditioned generation by learning from actual
trading behavior patterns rather than dummy zero actions.

Author: HFT World Model Project (KDD 2026)
"""

import os
import sys
import json
import logging
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

sys.path.insert(0, str(Path(__file__).parent))
from models.genlob_diff import GenLOBDiffusion, GenLOBConfig, DiffusionScheduler
from train_genlob import TrainingConfig, GenLOBTrainer, EMA
from action_dataset import LOBActionDataset

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s'
)
logger = logging.getLogger(__name__)


class ActionConditionedTrainer(GenLOBTrainer):
    """
    Extended trainer for action-conditioned training.

    Uses real trading actions extracted from LOB data.
    """

    def _setup_data(self):
        """Setup data loaders with real actions."""
        # Create dataset with action extraction
        full_dataset = LOBActionDataset(
            self.config.data_path,
            hist_len=self.config.hist_len,
            pred_len=self.config.pred_len,
            extract_actions=True  # Enable real action extraction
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
            num_workers=0,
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


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Train GenLOB-Diff with Real Actions")

    # Data
    parser.add_argument('--data', type=str, default='./data/processed/BTCUSDT_LOB_L10_seq100.npz')

    # Model
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--timesteps', type=int, default=1000)
    parser.add_argument('--beta-schedule', type=str, default='cosine')

    # Training
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=50,
                        help='Fine-tuning epochs (default: 50)')
    parser.add_argument('--lr', type=float, default=5e-5,
                        help='Learning rate for fine-tuning (lower than initial)')

    # Physics constraints
    parser.add_argument('--use-physics-loss', action='store_true', default=True)
    parser.add_argument('--physics-loss-weight', type=float, default=0.1)

    # Output
    parser.add_argument('--save-dir', type=str, default='./checkpoints_action_tuned')

    # Resume from pre-trained
    parser.add_argument('--pretrained', type=str, required=True,
                        help='Path to pre-trained checkpoint (REQUIRED)')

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
        resume_checkpoint=args.pretrained,
        warmup_epochs=2  # Shorter warmup for fine-tuning
    )

    logger.info("=" * 60)
    logger.info("Action-Conditioned Fine-Tuning")
    logger.info("=" * 60)
    logger.info(f"Pre-trained checkpoint: {args.pretrained}")
    logger.info(f"Using REAL trading actions extracted from data")
    logger.info(f"Fine-tuning epochs: {args.epochs}")
    logger.info(f"Learning rate: {args.lr}")
    logger.info("=" * 60)

    # Train with actions
    trainer = ActionConditionedTrainer(config)
    trainer.train()

    logger.info("Action-conditioned fine-tuning complete!")


if __name__ == '__main__':
    main()
