#!/usr/bin/env python3
"""
Comprehensive Model Evaluation Script
======================================
Evaluates GenLOB-Diff model on test set with comprehensive metrics.

Metrics:
- Reconstruction quality (MSE, MAE, RMSE)
- Temporal correlation
- Physics constraints violations
- Spread accuracy
- Price level accuracy
- Volume prediction accuracy

Author: HFT World Model Project (KDD 2026)
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent))
from models.genlob_diff import GenLOBDiffusion, GenLOBConfig, DiffusionScheduler
from train_genlob import LOBSequenceDataset

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# Evaluation Metrics
# =============================================================================

class MetricsCalculator:
    """Calculate comprehensive evaluation metrics."""

    def __init__(self, num_levels: int = 10):
        self.num_levels = num_levels

    def compute_physics_violations(self, generated: torch.Tensor) -> Dict[str, float]:
        """
        Compute physics constraint violations.

        Returns:
            Dictionary of violation rates
        """
        # Feature order: [ask_price (0:10), ask_vol (10:20), bid_price (20:30), bid_vol (30:40)]
        ask_prices = generated[:, 0:self.num_levels, :]
        bid_prices = generated[:, 2*self.num_levels:3*self.num_levels, :]

        # 1. Crossed book: bid > ask at level 1
        crossed_book = (bid_prices[:, 0, :] > ask_prices[:, 0, :]).float().mean().item()

        # 2. Ask ladder violations
        ask_violations = (ask_prices[:, :-1, :] > ask_prices[:, 1:, :]).float().mean().item()

        # 3. Bid ladder violations
        bid_violations = (bid_prices[:, :-1, :] < bid_prices[:, 1:, :]).float().mean().item()

        # Average spread
        spread = (ask_prices[:, 0, :] - bid_prices[:, 0, :]).mean().item()

        return {
            'crossed_book_rate': crossed_book * 100,  # Convert to percentage
            'ask_ladder_violation_rate': ask_violations * 100,
            'bid_ladder_violation_rate': bid_violations * 100,
            'avg_spread': spread,
            'total_physics_violation_rate': ((crossed_book + ask_violations + bid_violations) / 3) * 100
        }

    def compute_reconstruction_metrics(
        self,
        generated: torch.Tensor,
        ground_truth: torch.Tensor
    ) -> Dict[str, float]:
        """
        Compute reconstruction quality metrics.

        Args:
            generated: (B, 40, T)
            ground_truth: (B, 40, T)

        Returns:
            Dictionary of metrics
        """
        # Basic reconstruction metrics
        mse = F.mse_loss(generated, ground_truth).item()
        mae = F.l1_loss(generated, ground_truth).item()
        rmse = np.sqrt(mse)

        # Per-timestep metrics
        mse_per_timestep = F.mse_loss(generated, ground_truth, reduction='none').mean(dim=(0, 1)).cpu().numpy()

        # Price vs volume accuracy
        price_channels = torch.cat([
            generated[:, :self.num_levels, :],
            generated[:, 2*self.num_levels:3*self.num_levels, :]
        ], dim=1)
        price_gt = torch.cat([
            ground_truth[:, :self.num_levels, :],
            ground_truth[:, 2*self.num_levels:3*self.num_levels, :]
        ], dim=1)
        price_mae = F.l1_loss(price_channels, price_gt).item()

        vol_channels = torch.cat([
            generated[:, self.num_levels:2*self.num_levels, :],
            generated[:, 3*self.num_levels:, :]
        ], dim=1)
        vol_gt = torch.cat([
            ground_truth[:, self.num_levels:2*self.num_levels, :],
            ground_truth[:, 3*self.num_levels:, :]
        ], dim=1)
        vol_mae = F.l1_loss(vol_channels, vol_gt).item()

        # Spread accuracy
        gen_spread = (generated[:, 0, :] - generated[:, 20, :]).mean().item()
        gt_spread = (ground_truth[:, 0, :] - ground_truth[:, 20, :]).mean().item()
        spread_error = abs(gen_spread - gt_spread)
        spread_relative_error = spread_error / (abs(gt_spread) + 1e-8) * 100

        return {
            'mse': mse,
            'mae': mae,
            'rmse': rmse,
            'price_mae': price_mae,
            'volume_mae': vol_mae,
            'spread_error': spread_error,
            'spread_relative_error': spread_relative_error,
            'mse_per_timestep': mse_per_timestep.tolist()
        }

    def compute_temporal_correlation(
        self,
        generated: torch.Tensor,
        ground_truth: torch.Tensor
    ) -> Dict[str, float]:
        """
        Compute temporal correlation metrics.

        Returns:
            Dictionary of correlation metrics
        """
        gen_flat = generated.reshape(-1, generated.shape[-1])
        gt_flat = ground_truth.reshape(-1, ground_truth.shape[-1])

        correlations = []
        for i in range(gen_flat.shape[0]):
            if gen_flat[i].std() > 1e-6 and gt_flat[i].std() > 1e-6:
                corr = torch.corrcoef(torch.stack([gen_flat[i], gt_flat[i]]))[0, 1]
                if not torch.isnan(corr):
                    correlations.append(corr.item())

        return {
            'avg_temporal_correlation': np.mean(correlations) if correlations else 0,
            'median_temporal_correlation': np.median(correlations) if correlations else 0,
            'min_temporal_correlation': np.min(correlations) if correlations else 0,
            'max_temporal_correlation': np.max(correlations) if correlations else 0
        }


# =============================================================================
# Evaluator
# =============================================================================

class ModelEvaluator:
    """Evaluate GenLOB-Diff model on test set."""

    def __init__(
        self,
        checkpoint_path: str,
        data_path: str,
        device: str = "auto",
        test_size: int = 1000,
        batch_size: int = 128
    ):
        self.checkpoint_path = checkpoint_path
        self.data_path = data_path
        self.test_size = test_size
        self.batch_size = batch_size

        # Setup device
        if device == "auto":
            if torch.backends.mps.is_available():
                self.device = torch.device("mps")
            elif torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        logger.info(f"Using device: {self.device}")

        # Load model
        self._load_model()

        # Load test data
        self._load_data()

        # Metrics calculator
        self.metrics_calc = MetricsCalculator()

    def _load_model(self):
        """Load model from checkpoint."""
        logger.info(f"Loading checkpoint from {self.checkpoint_path}")
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)

        config_dict = checkpoint.get('config', {})

        # Create model config
        self.model_config = GenLOBConfig(
            input_dim=40,
            seq_len=config_dict.get('pred_len', 10),
            hist_len=config_dict.get('hist_len', 90),
            hidden_dim=config_dict.get('hidden_dim', 128),
            time_dim=config_dict.get('time_dim', 64),
            action_dim=config_dict.get('action_dim', 5),
            timesteps=config_dict.get('timesteps', 1000)
        )

        # Create model
        self.model = GenLOBDiffusion(self.model_config).to(self.device)

        # Load EMA weights if available
        if 'ema_shadow' in checkpoint:
            logger.info("Loading EMA weights")
            for name, param in self.model.named_parameters():
                if name in checkpoint['ema_shadow']:
                    param.data = checkpoint['ema_shadow'][name].to(self.device)
        else:
            self.model.load_state_dict(checkpoint['model_state_dict'])

        self.model.eval()

        # Create scheduler
        self.scheduler = DiffusionScheduler(
            timesteps=self.model_config.timesteps,
            schedule=config_dict.get('beta_schedule', 'cosine')
        ).to(self.device)

        logger.info(f"Model loaded: {self.model.get_num_params():,} parameters")

    def _load_data(self):
        """Load test dataset."""
        logger.info(f"Loading test data from {self.data_path}")

        full_dataset = LOBSequenceDataset(
            self.data_path,
            hist_len=self.model_config.hist_len,
            pred_len=self.model_config.seq_len
        )

        # Use last test_size samples as test set
        test_indices = list(range(len(full_dataset) - self.test_size, len(full_dataset)))
        self.test_dataset = Subset(full_dataset, test_indices)

        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=False
        )

        logger.info(f"Test samples: {len(self.test_dataset):,}")

    @torch.no_grad()
    def evaluate_ddim(self, n_steps: int = 50) -> Dict[str, any]:
        """
        Evaluate model using DDIM sampling.

        Args:
            n_steps: Number of DDIM steps

        Returns:
            Dictionary of evaluation results
        """
        logger.info(f"Evaluating with DDIM ({n_steps} steps)...")

        all_generated = []
        all_targets = []

        for batch in tqdm(self.test_loader, desc="Generating samples"):
            history = batch['history'].to(self.device)
            target = batch['target'].to(self.device)
            action = batch['action'].to(self.device)

            # Generate with DDIM
            generated = self._sample_ddim(history, action, n_steps)

            all_generated.append(generated.cpu())
            all_targets.append(target.cpu())

        # Concatenate all batches
        all_generated = torch.cat(all_generated, dim=0)
        all_targets = torch.cat(all_targets, dim=0)

        logger.info(f"Generated shape: {all_generated.shape}")

        # Compute all metrics
        results = {}

        # Physics violations
        physics_metrics = self.metrics_calc.compute_physics_violations(all_generated)
        results.update(physics_metrics)

        # Reconstruction quality
        recon_metrics = self.metrics_calc.compute_reconstruction_metrics(all_generated, all_targets)
        results.update(recon_metrics)

        # Temporal correlation
        corr_metrics = self.metrics_calc.compute_temporal_correlation(all_generated, all_targets)
        results.update(corr_metrics)

        return results, all_generated, all_targets

    def _sample_ddim(
        self,
        history: torch.Tensor,
        action: torch.Tensor,
        n_steps: int,
        eta: float = 0.0
    ) -> torch.Tensor:
        """DDIM sampling."""
        batch_size = history.shape[0]

        # Start from noise
        x_t = torch.randn(
            batch_size,
            self.model_config.input_dim,
            self.model_config.seq_len,
            device=self.device
        )

        # DDIM steps
        step_size = self.model_config.timesteps // n_steps
        timesteps = list(range(self.model_config.timesteps - 1, -1, -step_size))

        for t in timesteps:
            x_t = self.scheduler.sample_step(
                self.model, x_t, t, history, action, eta=eta
            )

        return x_t

    def save_results(self, results: Dict, output_dir: str):
        """Save evaluation results."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save metrics as JSON
        metrics_file = output_dir / "evaluation_metrics.json"

        # Separate metrics for JSON (exclude non-serializable items)
        json_results = {k: v for k, v in results.items() if not isinstance(v, (torch.Tensor, np.ndarray))}

        with open(metrics_file, 'w') as f:
            json.dump(json_results, f, indent=2)

        logger.info(f"Saved metrics to {metrics_file}")

    def plot_results(self, results: Dict, generated: torch.Tensor, targets: torch.Tensor, output_dir: str):
        """Create visualization plots."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Plot 1: MSE per timestep
        fig, ax = plt.subplots(figsize=(10, 6))
        mse_per_timestep = results['mse_per_timestep']
        ax.plot(range(len(mse_per_timestep)), mse_per_timestep, marker='o')
        ax.set_xlabel('Timestep')
        ax.set_ylabel('MSE')
        ax.set_title('Prediction Error vs Prediction Horizon')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / 'mse_per_timestep.png', dpi=150)
        plt.close()

        # Plot 2: Sample comparison
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Random sample index
        idx = np.random.randint(0, len(generated))
        time_axis = np.arange(generated.shape[2])

        # Ask/Bid prices
        ax = axes[0, 0]
        ax.plot(time_axis, targets[idx, 0, :].numpy(), 'r-', label='GT Ask', linewidth=2)
        ax.plot(time_axis, targets[idx, 20, :].numpy(), 'g-', label='GT Bid', linewidth=2)
        ax.plot(time_axis, generated[idx, 0, :].numpy(), 'r--', label='Gen Ask', alpha=0.7)
        ax.plot(time_axis, generated[idx, 20, :].numpy(), 'g--', label='Gen Bid', alpha=0.7)
        ax.set_title('L1 Prices')
        ax.set_xlabel('Timestep')
        ax.set_ylabel('Price')
        ax.legend()

        # Ask/Bid volumes
        ax = axes[0, 1]
        ax.plot(time_axis, targets[idx, 10, :].numpy(), 'r-', label='GT Ask Vol', linewidth=2)
        ax.plot(time_axis, targets[idx, 30, :].numpy(), 'g-', label='GT Bid Vol', linewidth=2)
        ax.plot(time_axis, generated[idx, 10, :].numpy(), 'r--', label='Gen Ask Vol', alpha=0.7)
        ax.plot(time_axis, generated[idx, 30, :].numpy(), 'g--', label='Gen Bid Vol', alpha=0.7)
        ax.set_title('L1 Volumes')
        ax.set_xlabel('Timestep')
        ax.set_ylabel('Volume')
        ax.legend()

        # Spread comparison
        ax = axes[1, 0]
        gt_spread = targets[idx, 0, :] - targets[idx, 20, :]
        gen_spread = generated[idx, 0, :] - generated[idx, 20, :]
        ax.plot(time_axis, gt_spread.numpy(), 'b-', label='GT Spread', linewidth=2)
        ax.plot(time_axis, gen_spread.numpy(), 'b--', label='Gen Spread', alpha=0.7)
        ax.set_title('Bid-Ask Spread')
        ax.set_xlabel('Timestep')
        ax.set_ylabel('Spread')
        ax.legend()

        # Error heatmap
        ax = axes[1, 1]
        error = torch.abs(generated[idx] - targets[idx]).numpy()
        im = ax.imshow(error, aspect='auto', cmap='hot', interpolation='nearest')
        ax.set_title('Absolute Error Heatmap')
        ax.set_xlabel('Timestep')
        ax.set_ylabel('Feature')
        plt.colorbar(im, ax=ax)

        plt.tight_layout()
        plt.savefig(output_dir / 'sample_comparison.png', dpi=150)
        plt.close()

        logger.info(f"Saved plots to {output_dir}")


# =============================================================================
# Main
# =============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate GenLOB-Diff Model")

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--data', type=str, default='./data/processed/BTCUSDT_LOB_L10_seq100.npz',
                        help='Path to data file')
    parser.add_argument('--test-size', type=int, default=1000,
                        help='Number of test samples')
    parser.add_argument('--batch-size', type=int, default=128,
                        help='Batch size for evaluation')
    parser.add_argument('--n-steps', type=int, default=50,
                        help='Number of DDIM steps')
    parser.add_argument('--output-dir', type=str, default='./evaluation_results',
                        help='Output directory for results')

    args = parser.parse_args()

    # Create evaluator
    evaluator = ModelEvaluator(
        checkpoint_path=args.checkpoint,
        data_path=args.data,
        test_size=args.test_size,
        batch_size=args.batch_size
    )

    # Run evaluation
    results, generated, targets = evaluator.evaluate_ddim(n_steps=args.n_steps)

    # Print results
    logger.info("=" * 60)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 60)
    for key, value in results.items():
        if isinstance(value, (float, int)):
            logger.info(f"  {key}: {value:.6f}")
    logger.info("=" * 60)

    # Save results
    evaluator.save_results(results, args.output_dir)

    # Plot results
    evaluator.plot_results(results, generated, targets, args.output_dir)

    logger.info("Evaluation complete!")


if __name__ == '__main__':
    main()
