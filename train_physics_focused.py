#!/usr/bin/env python3
"""
Physics-Focused Training
========================
Re-train or fine-tune model with stronger emphasis on physics constraints.

Increases physics loss weight to enforce valid LOB microstructure:
- No crossed book (bid < ask)
- Monotonic price ladders
- Positive spreads

Author: HFT World Model Project (KDD 2026)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from train_genlob import main, TrainingConfig
import argparse
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s'
)
logger = logging.getLogger(__name__)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Physics-Focused Training")

    # Data
    parser.add_argument('--data', type=str, default='./data/processed/BTCUSDT_LOB_L10_seq100.npz')

    # Model
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--timesteps', type=int, default=1000)
    parser.add_argument('--beta-schedule', type=str, default='cosine')

    # Training
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=30,
                        help='Fine-tuning epochs')
    parser.add_argument('--lr', type=float, default=3e-5,
                        help='Lower learning rate for fine-tuning')

    # Physics constraints - MUCH HIGHER WEIGHT
    parser.add_argument('--use-physics-loss', action='store_true', default=True)
    parser.add_argument('--physics-loss-weight', type=float, default=1.0,
                        help='INCREASED from 0.1 to 1.0 for stronger enforcement')

    # Output
    parser.add_argument('--save-dir', type=str, default='./checkpoints_physics_tuned')

    # Resume from pre-trained
    parser.add_argument('--pretrained', type=str, required=True,
                        help='Path to pre-trained checkpoint')

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("PHYSICS-FOCUSED FINE-TUNING")
    logger.info("=" * 60)
    logger.info(f"Physics loss weight: {args.physics_loss_weight} (10x increase!)")
    logger.info(f"This will strongly enforce:")
    logger.info(f"  1. No crossed book (bid < ask)")
    logger.info(f"  2. Monotonic ask ladder (increasing)")
    logger.info(f"  3. Monotonic bid ladder (decreasing)")
    logger.info("=" * 60)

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
        warmup_epochs=1
    )

    # Train
    from train_genlob import GenLOBTrainer
    trainer = GenLOBTrainer(config)
    trainer.train()

    logger.info("Physics-focused fine-tuning complete!")
    logger.info("Re-evaluate model to check improvement in physics constraint adherence.")
