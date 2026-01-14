#!/usr/bin/env python3
"""
Sampling / Inference Script for GenLOB-Diff
============================================
Generate future LOB states given historical context and actions.

Supports:
- DDPM sampling (stochastic)
- DDIM sampling (deterministic, faster)
- Action-conditioned generation
- Batch generation for evaluation

Author: HFT World Model Project (KDD 2026)
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from models.genlob_diff import GenLOBDiffusion, GenLOBConfig, DiffusionScheduler

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# Sampler
# =============================================================================

class GenLOBSampler:
    """
    Sampler for GenLOB-Diff World Model.

    Generates future LOB states conditioned on:
    - Historical market states
    - Agent actions
    """

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "auto"
    ):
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

        # Load checkpoint
        self._load_checkpoint(checkpoint_path)

    def _load_checkpoint(self, checkpoint_path: str):
        """Load model from checkpoint."""
        logger.info(f"Loading checkpoint: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # Extract config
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

        # Load weights (try EMA first, fallback to regular)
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

    @torch.no_grad()
    def sample_ddpm(
        self,
        history: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        n_samples: int = 1,
        show_progress: bool = True
    ) -> torch.Tensor:
        """
        DDPM sampling (stochastic).

        Args:
            history: (1, 40, hist_len) or (B, 40, hist_len)
            action: (1, action_dim) or (B, action_dim), optional
            n_samples: Number of samples to generate per history
            show_progress: Show progress bar

        Returns:
            samples: (B * n_samples, 40, pred_len)
        """
        batch_size = history.shape[0]

        # Expand for multiple samples
        if n_samples > 1:
            history = history.repeat(n_samples, 1, 1)
            if action is not None:
                action = action.repeat(n_samples, 1)

        history = history.to(self.device)
        if action is not None:
            action = action.to(self.device)

        total_batch = history.shape[0]

        # Start from pure noise
        x_t = torch.randn(
            total_batch,
            self.model_config.input_dim,
            self.model_config.seq_len,
            device=self.device
        )

        # Iteratively denoise
        timesteps = range(self.model_config.timesteps - 1, -1, -1)
        if show_progress:
            timesteps = tqdm(timesteps, desc="DDPM Sampling")

        for t in timesteps:
            x_t = self.scheduler.sample_step(
                self.model, x_t, t, history, action, eta=1.0
            )

        return x_t

    @torch.no_grad()
    def sample_ddim(
        self,
        history: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        n_samples: int = 1,
        n_steps: int = 50,
        eta: float = 0.0,
        show_progress: bool = True
    ) -> torch.Tensor:
        """
        DDIM sampling (deterministic when eta=0, faster).

        Args:
            history: (1, 40, hist_len) or (B, 40, hist_len)
            action: (1, action_dim) or (B, action_dim), optional
            n_samples: Number of samples per history
            n_steps: Number of sampling steps (< timesteps for speedup)
            eta: Stochasticity parameter (0 = deterministic)
            show_progress: Show progress bar

        Returns:
            samples: (B * n_samples, 40, pred_len)
        """
        batch_size = history.shape[0]

        # Expand for multiple samples
        if n_samples > 1:
            history = history.repeat(n_samples, 1, 1)
            if action is not None:
                action = action.repeat(n_samples, 1)

        history = history.to(self.device)
        if action is not None:
            action = action.to(self.device)

        total_batch = history.shape[0]

        # Start from noise
        x_t = torch.randn(
            total_batch,
            self.model_config.input_dim,
            self.model_config.seq_len,
            device=self.device
        )

        # DDIM uses subset of timesteps
        step_size = self.model_config.timesteps // n_steps
        timesteps = list(range(self.model_config.timesteps - 1, -1, -step_size))

        if show_progress:
            timesteps = tqdm(timesteps, desc=f"DDIM Sampling ({n_steps} steps)")

        for t in timesteps:
            x_t = self.scheduler.sample_step(
                self.model, x_t, t, history, action, eta=eta
            )

        return x_t

    def generate_trajectories(
        self,
        initial_history: torch.Tensor,
        actions: List[torch.Tensor],
        method: str = "ddim",
        n_steps: int = 50
    ) -> List[torch.Tensor]:
        """
        Generate multi-step trajectories by autoregressively predicting.

        Args:
            initial_history: (1, 40, hist_len) initial context
            actions: List of (1, action_dim) actions for each step
            method: "ddpm" or "ddim"
            n_steps: DDIM steps (if using ddim)

        Returns:
            trajectory: List of (1, 40, pred_len) predictions
        """
        trajectory = []
        current_history = initial_history.to(self.device)

        for i, action in enumerate(actions):
            logger.info(f"Generating step {i+1}/{len(actions)}")

            # Generate next window
            if method == "ddpm":
                next_state = self.sample_ddpm(
                    current_history, action, n_samples=1, show_progress=False
                )
            else:
                next_state = self.sample_ddim(
                    current_history, action, n_samples=1, n_steps=n_steps, show_progress=False
                )

            trajectory.append(next_state.cpu())

            # Update history: drop oldest, append new
            # history: (1, 40, 90), next: (1, 40, 10)
            # new_history = concat(history[:, :, 10:], next)
            current_history = torch.cat([
                current_history[:, :, self.model_config.seq_len:],
                next_state
            ], dim=2)

        return trajectory


# =============================================================================
# Evaluation Utilities
# =============================================================================

def enforce_lob_constraints(
    generated: torch.Tensor,
    num_levels: int = 10
) -> torch.Tensor:
    """
    Post-processing hard constraint to enforce valid LOB structure.

    Uses reparameterization: project generated prices onto valid manifold
    where ask > bid by re-centering around mid-price.

    This is a mathematically guaranteed fix - crossed book rate becomes 0%.

    Args:
        generated: (B, 40, pred_len) raw generated LOB data
        num_levels: Number of price levels

    Returns:
        Corrected LOB data with valid microstructure
    """
    # Feature order: [ask_price (0:10), ask_vol (10:20), bid_price (20:30), bid_vol (30:40)]
    corrected = generated.clone()

    # Extract prices
    ask_prices = corrected[:, 0:num_levels, :]           # (B, 10, T)
    bid_prices = corrected[:, 2*num_levels:3*num_levels, :]  # (B, 10, T)

    # Reparameterization: compute mid and spread
    mid_price = (ask_prices + bid_prices) / 2
    half_spread = torch.abs(ask_prices - bid_prices) / 2 + 1e-6  # Force positive

    # Reconstruct with guaranteed ask > bid
    corrected[:, 0:num_levels, :] = mid_price + half_spread  # Ask
    corrected[:, 2*num_levels:3*num_levels, :] = mid_price - half_spread  # Bid

    # Optional: enforce price ladder monotonicity (ask increasing, bid decreasing)
    # For ask: level[i+1] >= level[i]
    for i in range(1, num_levels):
        corrected[:, i, :] = torch.maximum(corrected[:, i, :], corrected[:, i-1, :])
    # For bid: level[i+1] <= level[i]
    for i in range(1, num_levels):
        bid_idx = 2*num_levels + i
        corrected[:, bid_idx, :] = torch.minimum(corrected[:, bid_idx, :], corrected[:, bid_idx-1, :])

    return corrected


def compute_physics_violations(
    generated: torch.Tensor,
    num_levels: int = 10
) -> Dict[str, float]:
    """
    Compute physics constraint violations in generated LOB data.

    Checks:
    1. Crossed book: bid > ask at any level
    2. Ask ladder: ask prices should increase with level
    3. Bid ladder: bid prices should decrease with level

    Args:
        generated: (B, 40, pred_len)
        num_levels: Number of price levels

    Returns:
        Dictionary of violation metrics
    """
    # Feature order: [ask_price (0:10), ask_vol (10:20), bid_price (20:30), bid_vol (30:40)]
    ask_prices = generated[:, 0:num_levels, :]      # (B, 10, T)
    bid_prices = generated[:, 2*num_levels:3*num_levels, :]  # (B, 10, T)

    # 1. Crossed book violations: bid > ask at level 1
    crossed_book = (bid_prices[:, 0, :] > ask_prices[:, 0, :]).float().mean().item()

    # 2. Ask ladder violations: ask[i] > ask[i+1] for any i
    ask_violations = (ask_prices[:, :-1, :] > ask_prices[:, 1:, :]).float().mean().item()

    # 3. Bid ladder violations: bid[i] < bid[i+1] for any i
    bid_violations = (bid_prices[:, :-1, :] < bid_prices[:, 1:, :]).float().mean().item()

    # Average spread (should be positive)
    spread = (ask_prices[:, 0, :] - bid_prices[:, 0, :]).mean().item()

    return {
        'crossed_book_rate': crossed_book,
        'ask_ladder_violation_rate': ask_violations,
        'bid_ladder_violation_rate': bid_violations,
        'avg_spread': spread,
        'total_physics_violation_rate': (crossed_book + ask_violations + bid_violations) / 3
    }


def compute_metrics(
    generated: torch.Tensor,
    ground_truth: torch.Tensor
) -> Dict[str, float]:
    """
    Compute evaluation metrics for generated vs ground truth.

    Args:
        generated: (B, 40, pred_len)
        ground_truth: (B, 40, pred_len)

    Returns:
        Dictionary of metrics
    """
    # MSE
    mse = F.mse_loss(generated, ground_truth).item()

    # MAE
    mae = F.l1_loss(generated, ground_truth).item()

    # Per-feature correlation
    gen_flat = generated.reshape(-1, generated.shape[-1])  # (B*40, pred_len)
    gt_flat = ground_truth.reshape(-1, ground_truth.shape[-1])

    # Temporal correlation (average across features)
    correlations = []
    for i in range(gen_flat.shape[0]):
        if gen_flat[i].std() > 1e-6 and gt_flat[i].std() > 1e-6:
            corr = torch.corrcoef(torch.stack([gen_flat[i], gt_flat[i]]))[0, 1]
            if not torch.isnan(corr):
                correlations.append(corr.item())

    avg_corr = np.mean(correlations) if correlations else 0

    # Spread accuracy (bid-ask spread)
    # Ask price 1 is at index 0, Bid price 1 is at index 20
    gen_spread = (generated[:, 0, :] - generated[:, 20, :]).mean().item()
    gt_spread = (ground_truth[:, 0, :] - ground_truth[:, 20, :]).mean().item()
    spread_error = abs(gen_spread - gt_spread)

    # Add physics violation metrics
    physics_metrics = compute_physics_violations(generated)

    metrics = {
        'mse': mse,
        'mae': mae,
        'rmse': np.sqrt(mse),
        'temporal_correlation': avg_corr,
        'spread_error': spread_error
    }
    metrics.update(physics_metrics)

    return metrics


# =============================================================================
# Demo / CLI
# =============================================================================

def demo_generation(checkpoint_path: str, data_path: str):
    """Demo: Generate samples and visualize with hard constraint comparison."""
    import matplotlib.pyplot as plt

    # Load sampler
    sampler = GenLOBSampler(checkpoint_path)

    # Load some test data
    logger.info(f"Loading test data from {data_path}")
    raw_data = np.load(data_path)['data']
    raw_data = np.transpose(raw_data, (0, 2, 1))  # (N, 40, 100)

    # Take a random sample
    idx = np.random.randint(0, len(raw_data))
    sample = torch.FloatTensor(raw_data[idx:idx+1])

    history = sample[:, :, :90]   # (1, 40, 90)
    target = sample[:, :, 90:]    # (1, 40, 10)

    logger.info(f"History shape: {history.shape}")
    logger.info(f"Target shape: {target.shape}")

    # Generate with DDIM
    logger.info("Generating with DDIM (50 steps)...")
    generated_raw = sampler.sample_ddim(history, n_steps=50, n_samples=5)

    logger.info(f"Generated shape: {generated_raw.shape}")

    # Compute metrics BEFORE constraint enforcement
    metrics_raw = compute_metrics(generated_raw[:1], target.to(sampler.device))
    logger.info(f"Metrics (RAW): {metrics_raw}")

    # Apply hard constraint (post-processing projection)
    logger.info("Applying hard constraint (reparameterization projection)...")
    generated = enforce_lob_constraints(generated_raw)

    # Compute metrics AFTER constraint enforcement
    metrics_fixed = compute_metrics(generated[:1], target.to(sampler.device))
    logger.info(f"Metrics (FIXED): {metrics_fixed}")

    # Report improvement
    logger.info("=" * 50)
    logger.info("CONSTRAINT ENFORCEMENT RESULTS:")
    logger.info(f"  Crossed Book Rate: {metrics_raw['crossed_book_rate']:.2%} -> {metrics_fixed['crossed_book_rate']:.2%}")
    logger.info(f"  Ask Ladder Violations: {metrics_raw['ask_ladder_violation_rate']:.2%} -> {metrics_fixed['ask_ladder_violation_rate']:.2%}")
    logger.info(f"  Bid Ladder Violations: {metrics_raw['bid_ladder_violation_rate']:.2%} -> {metrics_fixed['bid_ladder_violation_rate']:.2%}")
    logger.info(f"  Total Physics Violations: {metrics_raw['total_physics_violation_rate']:.2%} -> {metrics_fixed['total_physics_violation_rate']:.2%}")
    logger.info("=" * 50)

    # Visualize
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Best bid/ask prices over time
    ax1 = axes[0, 0]
    time_axis = np.arange(10)

    # Ground truth
    ax1.plot(time_axis, target[0, 0, :].numpy(), 'r-', label='GT Ask', linewidth=2)
    ax1.plot(time_axis, target[0, 20, :].numpy(), 'g-', label='GT Bid', linewidth=2)

    # Generated (first sample)
    gen_cpu = generated[0].cpu()
    ax1.plot(time_axis, gen_cpu[0, :].numpy(), 'r--', label='Gen Ask', alpha=0.7)
    ax1.plot(time_axis, gen_cpu[20, :].numpy(), 'g--', label='Gen Bid', alpha=0.7)

    ax1.set_xlabel('Timestep')
    ax1.set_ylabel('Normalized Price')
    ax1.set_title('L1 Bid/Ask Prices: Ground Truth vs Generated')
    ax1.legend()

    # Plot 2: Volume comparison
    ax2 = axes[0, 1]
    ax2.plot(time_axis, target[0, 10, :].numpy(), 'r-', label='GT Ask Vol', linewidth=2)
    ax2.plot(time_axis, target[0, 30, :].numpy(), 'g-', label='GT Bid Vol', linewidth=2)
    ax2.plot(time_axis, gen_cpu[10, :].numpy(), 'r--', label='Gen Ask Vol', alpha=0.7)
    ax2.plot(time_axis, gen_cpu[30, :].numpy(), 'g--', label='Gen Bid Vol', alpha=0.7)
    ax2.set_xlabel('Timestep')
    ax2.set_ylabel('Normalized Volume')
    ax2.set_title('L1 Bid/Ask Volumes: Ground Truth vs Generated')
    ax2.legend()

    # Plot 3: Multiple samples variance
    ax3 = axes[1, 0]
    all_gen = generated.cpu().numpy()  # (5, 40, 10)
    mean_gen = all_gen.mean(axis=0)
    std_gen = all_gen.std(axis=0)

    ax3.fill_between(
        time_axis,
        mean_gen[0] - std_gen[0],
        mean_gen[0] + std_gen[0],
        alpha=0.3, color='red', label='Ask ±1σ'
    )
    ax3.plot(time_axis, mean_gen[0], 'r-', label='Ask Mean')
    ax3.plot(time_axis, target[0, 0, :].numpy(), 'r--', label='Ask GT', linewidth=2)

    ax3.set_xlabel('Timestep')
    ax3.set_ylabel('Normalized Price')
    ax3.set_title('Generation Uncertainty (5 samples)')
    ax3.legend()

    # Plot 4: Full LOB snapshot at t=5
    ax4 = axes[1, 1]
    t_idx = 5

    gt_ask_prices = target[0, :10, t_idx].numpy()
    gt_ask_vols = target[0, 10:20, t_idx].numpy()
    gt_bid_prices = target[0, 20:30, t_idx].numpy()
    gt_bid_vols = target[0, 30:40, t_idx].numpy()

    gen_ask_prices = gen_cpu[:10, t_idx].numpy()
    gen_ask_vols = gen_cpu[10:20, t_idx].numpy()
    gen_bid_prices = gen_cpu[20:30, t_idx].numpy()
    gen_bid_vols = gen_cpu[30:40, t_idx].numpy()

    levels = np.arange(1, 11)
    width = 0.35

    ax4.barh(-levels - width/2, gt_bid_vols, width, color='green', alpha=0.7, label='GT Bid')
    ax4.barh(-levels + width/2, gen_bid_vols, width, color='lightgreen', alpha=0.7, label='Gen Bid')
    ax4.barh(levels - width/2, gt_ask_vols, width, color='red', alpha=0.7, label='GT Ask')
    ax4.barh(levels + width/2, gen_ask_vols, width, color='lightcoral', alpha=0.7, label='Gen Ask')

    ax4.axhline(y=0, color='black', linewidth=2)
    ax4.set_ylabel('Price Level')
    ax4.set_xlabel('Volume')
    ax4.set_title(f'LOB Snapshot at t={t_idx}')
    ax4.legend()

    plt.tight_layout()
    plt.savefig('./generation_demo.png', dpi=150, bbox_inches='tight')
    logger.info("Saved: ./generation_demo.png")
    plt.show()


def main():
    import argparse

    parser = argparse.ArgumentParser(description="GenLOB-Diff Sampling")

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--data', type=str, default='./data/processed/BTCUSDT_LOB_L10_seq100.npz',
                        help='Path to test data')
    parser.add_argument('--demo', action='store_true',
                        help='Run demo generation and visualization')

    args = parser.parse_args()

    if args.demo:
        demo_generation(args.checkpoint, args.data)
    else:
        # Interactive sampling
        sampler = GenLOBSampler(args.checkpoint)
        logger.info("Sampler ready. Use sampler.sample_ddim() or sampler.sample_ddpm()")


if __name__ == '__main__':
    main()
