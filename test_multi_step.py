#!/usr/bin/env python3
"""
Multi-Step Trajectory Generation Test
======================================
Tests the model's ability to generate long-term trajectories
by autoregressively predicting future LOB states.

Evaluates:
- Long-horizon prediction quality
- Error accumulation over time
- Physics constraint maintenance
- Market dynamics preservation

Author: HFT World Model Project (KDD 2026)
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from models.genlob_diff import GenLOBDiffusion, GenLOBConfig, DiffusionScheduler
from sample_genlob import GenLOBSampler, compute_physics_violations, enforce_lob_constraints

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# Multi-Step Trajectory Generator
# =============================================================================

class TrajectoryGenerator:
    """Generate and evaluate multi-step trajectories."""

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "auto",
        enforce_constraints: bool = True
    ):
        self.sampler = GenLOBSampler(checkpoint_path, device)
        self.enforce_constraints = enforce_constraints

    def generate_trajectory(
        self,
        initial_history: torch.Tensor,
        n_steps: int,
        actions: List[torch.Tensor] = None,
        method: str = "ddim",
        ddim_steps: int = 50
    ) -> Tuple[List[torch.Tensor], List[Dict]]:
        """
        Generate multi-step trajectory autoregressively.

        Args:
            initial_history: (1, 40, hist_len) initial context
            n_steps: Number of prediction steps
            actions: List of (1, action_dim) actions (None for zero actions)
            method: "ddpm" or "ddim"
            ddim_steps: Number of DDIM steps

        Returns:
            trajectory: List of (1, 40, pred_len) predictions
            metrics: List of physics violation metrics per step
        """
        trajectory = []
        physics_metrics = []
        current_history = initial_history.to(self.sampler.device)

        logger.info(f"Generating {n_steps}-step trajectory using {method.upper()}...")

        for step in tqdm(range(n_steps), desc="Generating trajectory"):
            # Get action for this step
            if actions is not None and step < len(actions):
                action = actions[step]
            else:
                action = torch.zeros(1, self.sampler.model_config.action_dim)

            # Generate next prediction window
            if method == "ddpm":
                next_state = self.sampler.sample_ddpm(
                    current_history,
                    action,
                    n_samples=1,
                    show_progress=False
                )
            else:  # ddim
                next_state = self.sampler.sample_ddim(
                    current_history,
                    action,
                    n_samples=1,
                    n_steps=ddim_steps,
                    show_progress=False
                )

            # Enforce physics constraints if enabled
            if self.enforce_constraints:
                next_state = enforce_lob_constraints(next_state)

            # Compute physics violations
            violations = compute_physics_violations(next_state)
            physics_metrics.append(violations)

            trajectory.append(next_state.cpu())

            # Update history: slide window and append new prediction
            # history: (1, 40, 90), next: (1, 40, 10)
            # new_history = concat(history[:, :, 10:], next)
            pred_len = next_state.shape[2]
            current_history = torch.cat([
                current_history[:, :, pred_len:],
                next_state
            ], dim=2)

        return trajectory, physics_metrics

    def evaluate_trajectory(
        self,
        trajectory: List[torch.Tensor],
        ground_truth: List[torch.Tensor]
    ) -> Dict[str, List[float]]:
        """
        Evaluate trajectory against ground truth.

        Args:
            trajectory: Generated trajectory
            ground_truth: Ground truth trajectory

        Returns:
            Dictionary of metrics per step
        """
        metrics = {
            'mse': [],
            'mae': [],
            'price_mae': [],
            'volume_mae': [],
            'spread_error': []
        }

        for gen, gt in zip(trajectory, ground_truth):
            gen = gen.to(gt.device)

            # MSE and MAE
            mse = F.mse_loss(gen, gt).item()
            mae = F.l1_loss(gen, gt).item()
            metrics['mse'].append(mse)
            metrics['mae'].append(mae)

            # Price MAE
            price_gen = torch.cat([gen[:, :10, :], gen[:, 20:30, :]], dim=1)
            price_gt = torch.cat([gt[:, :10, :], gt[:, 20:30, :]], dim=1)
            price_mae = F.l1_loss(price_gen, price_gt).item()
            metrics['price_mae'].append(price_mae)

            # Volume MAE
            vol_gen = torch.cat([gen[:, 10:20, :], gen[:, 30:, :]], dim=1)
            vol_gt = torch.cat([gt[:, 10:20, :], gt[:, 30:, :]], dim=1)
            vol_mae = F.l1_loss(vol_gen, vol_gt).item()
            metrics['volume_mae'].append(vol_mae)

            # Spread error
            gen_spread = (gen[:, 0, :] - gen[:, 20, :]).mean().item()
            gt_spread = (gt[:, 0, :] - gt[:, 20, :]).mean().item()
            spread_error = abs(gen_spread - gt_spread)
            metrics['spread_error'].append(spread_error)

        return metrics

    def plot_trajectory_analysis(
        self,
        trajectory: List[torch.Tensor],
        ground_truth: List[torch.Tensor],
        physics_metrics: List[Dict],
        eval_metrics: Dict,
        output_path: str
    ):
        """Create comprehensive trajectory analysis plots."""
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)

        n_steps = len(trajectory)

        # Plot 1: Price trajectory (full sequence)
        ax1 = fig.add_subplot(gs[0, :])
        full_gen = torch.cat(trajectory, dim=2)[0]  # (40, n_steps * pred_len)
        full_gt = torch.cat(ground_truth, dim=2)[0] if ground_truth else None

        time_axis = np.arange(full_gen.shape[1])
        ax1.plot(time_axis, full_gen[0, :].numpy(), 'r-', label='Gen Ask L1', linewidth=1.5)
        ax1.plot(time_axis, full_gen[20, :].numpy(), 'g-', label='Gen Bid L1', linewidth=1.5)

        if full_gt is not None:
            ax1.plot(time_axis, full_gt[0, :].numpy(), 'r--', label='GT Ask L1', alpha=0.7)
            ax1.plot(time_axis, full_gt[20, :].numpy(), 'g--', label='GT Bid L1', alpha=0.7)

        # Mark prediction boundaries
        for i in range(1, n_steps):
            ax1.axvline(x=i * 10, color='gray', linestyle=':', alpha=0.5)

        ax1.set_xlabel('Time')
        ax1.set_ylabel('Price')
        ax1.set_title(f'{n_steps}-Step Trajectory: Price Evolution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot 2: Error accumulation
        ax2 = fig.add_subplot(gs[1, 0])
        steps = np.arange(1, n_steps + 1)
        ax2.plot(steps, eval_metrics['mse'], 'o-', label='MSE')
        ax2.plot(steps, eval_metrics['mae'], 's-', label='MAE')
        ax2.set_xlabel('Prediction Step')
        ax2.set_ylabel('Error')
        ax2.set_title('Error Accumulation')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # Plot 3: Price vs Volume error
        ax3 = fig.add_subplot(gs[1, 1])
        ax3.plot(steps, eval_metrics['price_mae'], 'o-', label='Price MAE', color='blue')
        ax3.plot(steps, eval_metrics['volume_mae'], 's-', label='Volume MAE', color='orange')
        ax3.set_xlabel('Prediction Step')
        ax3.set_ylabel('MAE')
        ax3.set_title('Price vs Volume Prediction Error')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # Plot 4: Spread error
        ax4 = fig.add_subplot(gs[1, 2])
        ax4.plot(steps, eval_metrics['spread_error'], 'o-', color='purple')
        ax4.set_xlabel('Prediction Step')
        ax4.set_ylabel('Spread Error')
        ax4.set_title('Bid-Ask Spread Error')
        ax4.grid(True, alpha=0.3)

        # Plot 5: Physics violations - Crossed book rate
        ax5 = fig.add_subplot(gs[2, 0])
        crossed_rates = [m['crossed_book_rate'] for m in physics_metrics]
        ax5.plot(steps, crossed_rates, 'o-', color='red')
        ax5.set_xlabel('Prediction Step')
        ax5.set_ylabel('Crossed Book Rate (%)')
        ax5.set_title('Crossed Book Violations Over Time')
        ax5.grid(True, alpha=0.3)
        ax5.set_ylim([-1, max(crossed_rates) + 5 if crossed_rates else 5])

        # Plot 6: Ask ladder violations
        ax6 = fig.add_subplot(gs[2, 1])
        ask_violations = [m['ask_ladder_violation_rate'] for m in physics_metrics]
        ax6.plot(steps, ask_violations, 'o-', color='orange')
        ax6.set_xlabel('Prediction Step')
        ax6.set_ylabel('Ask Ladder Violation Rate (%)')
        ax6.set_title('Ask Price Ladder Violations')
        ax6.grid(True, alpha=0.3)

        # Plot 7: Bid ladder violations
        ax7 = fig.add_subplot(gs[2, 2])
        bid_violations = [m['bid_ladder_violation_rate'] for m in physics_metrics]
        ax7.plot(steps, bid_violations, 'o-', color='green')
        ax7.set_xlabel('Prediction Step')
        ax7.set_ylabel('Bid Ladder Violation Rate (%)')
        ax7.set_title('Bid Price Ladder Violations')
        ax7.grid(True, alpha=0.3)

        # Plot 8: Spread evolution
        ax8 = fig.add_subplot(gs[3, 0])
        gen_spreads = [(full_gen[0, i*10:(i+1)*10] - full_gen[20, i*10:(i+1)*10]).mean() for i in range(n_steps)]
        if full_gt is not None:
            gt_spreads = [(full_gt[0, i*10:(i+1)*10] - full_gt[20, i*10:(i+1)*10]).mean() for i in range(n_steps)]
            ax8.plot(steps, gt_spreads, 'o-', label='Ground Truth', color='blue')
        ax8.plot(steps, gen_spreads, 's-', label='Generated', color='red', alpha=0.7)
        ax8.set_xlabel('Prediction Step')
        ax8.set_ylabel('Average Spread')
        ax8.set_title('Spread Evolution')
        ax8.legend()
        ax8.grid(True, alpha=0.3)

        # Plot 9: LOB snapshot at different steps
        ax9 = fig.add_subplot(gs[3, 1:])
        steps_to_show = [0, n_steps // 2, n_steps - 1]
        colors = ['blue', 'green', 'red']
        labels = ['Start', 'Middle', 'End']

        for step_idx, color, label in zip(steps_to_show, colors, labels):
            if step_idx < len(trajectory):
                snapshot = trajectory[step_idx][0, :, 5]  # Middle of prediction window
                ask_prices = snapshot[:10].numpy()
                bid_prices = snapshot[20:30].numpy()

                levels = np.arange(1, 11)
                ax9.plot(ask_prices, levels, 'o-', color=color, label=f'{label} Ask', alpha=0.7)
                ax9.plot(bid_prices, -levels, 's-', color=color, label=f'{label} Bid', alpha=0.7)

        ax9.axhline(y=0, color='black', linewidth=1)
        ax9.set_xlabel('Price')
        ax9.set_ylabel('Level (Ask: +, Bid: -)')
        ax9.set_title('LOB Shape Evolution')
        ax9.legend()
        ax9.grid(True, alpha=0.3)

        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved trajectory analysis to {output_path}")
        plt.close()


# =============================================================================
# Main
# =============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Multi-Step Trajectory Generation Test")

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--data', type=str, default='./data/processed/BTCUSDT_LOB_L10_seq100.npz',
                        help='Path to test data')
    parser.add_argument('--n-steps', type=int, default=10,
                        help='Number of prediction steps')
    parser.add_argument('--method', type=str, default='ddim', choices=['ddpm', 'ddim'],
                        help='Sampling method')
    parser.add_argument('--ddim-steps', type=int, default=50,
                        help='Number of DDIM steps')
    parser.add_argument('--enforce-constraints', action='store_true', default=True,
                        help='Enforce physics constraints during generation')
    parser.add_argument('--output-dir', type=str, default='./trajectory_results',
                        help='Output directory')

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create generator
    generator = TrajectoryGenerator(
        args.checkpoint,
        enforce_constraints=args.enforce_constraints
    )

    # Load test data
    logger.info(f"Loading test data from {args.data}")
    raw_data = np.load(args.data)['data']
    raw_data = np.transpose(raw_data, (0, 2, 1))  # (N, 40, 100)

    # Take a random sample that has enough future steps
    total_timesteps = raw_data.shape[2]
    hist_len = generator.sampler.model_config.hist_len
    pred_len = generator.sampler.model_config.seq_len

    required_len = hist_len + args.n_steps * pred_len

    if total_timesteps < required_len:
        logger.warning(f"Sample length {total_timesteps} < required {required_len}. Using available steps.")
        args.n_steps = (total_timesteps - hist_len) // pred_len

    idx = np.random.randint(0, len(raw_data))
    sample = torch.FloatTensor(raw_data[idx:idx+1])

    # Extract history and ground truth trajectory
    initial_history = sample[:, :, :hist_len]

    ground_truth_trajectory = []
    for step in range(args.n_steps):
        start_idx = hist_len + step * pred_len
        end_idx = start_idx + pred_len
        if end_idx <= total_timesteps:
            ground_truth_trajectory.append(sample[:, :, start_idx:end_idx])

    logger.info(f"Initial history shape: {initial_history.shape}")
    logger.info(f"Ground truth trajectory length: {len(ground_truth_trajectory)}")

    # Generate trajectory
    trajectory, physics_metrics = generator.generate_trajectory(
        initial_history,
        n_steps=args.n_steps,
        actions=None,  # Use zero actions
        method=args.method,
        ddim_steps=args.ddim_steps
    )

    # Evaluate trajectory
    eval_metrics = generator.evaluate_trajectory(trajectory, ground_truth_trajectory)

    # Print summary
    logger.info("=" * 60)
    logger.info("TRAJECTORY GENERATION RESULTS")
    logger.info("=" * 60)
    logger.info(f"Trajectory length: {len(trajectory)} steps")
    logger.info(f"Method: {args.method.upper()}")
    logger.info(f"Constraints enforced: {args.enforce_constraints}")
    logger.info("")

    logger.info("Error Accumulation:")
    logger.info(f"  Initial MSE: {eval_metrics['mse'][0]:.6f}")
    logger.info(f"  Final MSE: {eval_metrics['mse'][-1]:.6f}")
    logger.info(f"  Average MSE: {np.mean(eval_metrics['mse']):.6f}")
    logger.info(f"  MSE growth: {eval_metrics['mse'][-1] / eval_metrics['mse'][0]:.2f}x")
    logger.info("")

    logger.info("Physics Violations (Average):")
    avg_crossed = np.mean([m['crossed_book_rate'] for m in physics_metrics])
    avg_ask_viol = np.mean([m['ask_ladder_violation_rate'] for m in physics_metrics])
    avg_bid_viol = np.mean([m['bid_ladder_violation_rate'] for m in physics_metrics])
    logger.info(f"  Crossed book rate: {avg_crossed:.2f}%")
    logger.info(f"  Ask ladder violations: {avg_ask_viol:.2f}%")
    logger.info(f"  Bid ladder violations: {avg_bid_viol:.2f}%")
    logger.info("=" * 60)

    # Save metrics
    results = {
        'n_steps': args.n_steps,
        'method': args.method,
        'constraints_enforced': args.enforce_constraints,
        'eval_metrics': {k: [float(v) for v in vals] for k, vals in eval_metrics.items()},
        'physics_metrics': physics_metrics,
        'summary': {
            'initial_mse': eval_metrics['mse'][0],
            'final_mse': eval_metrics['mse'][-1],
            'avg_mse': np.mean(eval_metrics['mse']),
            'avg_crossed_book_rate': avg_crossed,
            'avg_ask_violations': avg_ask_viol,
            'avg_bid_violations': avg_bid_viol
        }
    }

    with open(output_dir / 'trajectory_metrics.json', 'w') as f:
        json.dump(results, f, indent=2)

    # Plot analysis
    generator.plot_trajectory_analysis(
        trajectory,
        ground_truth_trajectory,
        physics_metrics,
        eval_metrics,
        str(output_dir / 'trajectory_analysis.png')
    )

    logger.info("Multi-step trajectory test complete!")


if __name__ == '__main__':
    main()
