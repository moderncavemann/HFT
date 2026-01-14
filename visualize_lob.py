#!/usr/bin/env python3
"""
LOB Visualization & Verification Tools
=======================================
Visualize and verify processed LOB data for Diffusion Model training.

Key Visualizations:
1. Average LOB Shape (Price vs Volume) - Should show classic "smile" or "V" shape
2. Feature Distributions - Verify normalization worked
3. Temporal Dynamics - Check for stationarity
4. Correlation Heatmap - Understand feature relationships

Author: HFT World Model Project (KDD 2026)
"""

import os
import sys
import json
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def load_data(npy_path: str) -> Tuple[np.ndarray, dict]:
    """Load processed data and stats."""
    npy_path = Path(npy_path)
    data = np.load(npy_path)

    # Try to load stats
    stats_path = npy_path.with_name(npy_path.stem.replace('_processed', '') + '_stats.json')
    if not stats_path.exists():
        stats_path = npy_path.with_suffix('.json')
    if not stats_path.exists():
        stats_path = npy_path.parent / (npy_path.stem + '_stats.json')

    stats = {}
    if stats_path.exists():
        with open(stats_path) as f:
            stats = json.load(f)

    return data, stats


def plot_lob_shape(data: np.ndarray, num_levels: int = 20, save_path: Optional[str] = None):
    """
    Plot the Average Limit Order Book Shape.

    This is the classic visualization showing cumulative volume at each price level.
    A healthy LOB should show:
    - Symmetric or near-symmetric shape around mid-price
    - Volume increasing away from mid (liquidity depth)
    - "Smile" or "V" shape characteristic

    Args:
        data: Shape (N, T, F) where F = 4 * num_levels
        num_levels: Number of price levels
        save_path: Optional path to save figure
    """
    print("\n" + "=" * 60)
    print("Plotting Average LOB Shape")
    print("=" * 60)

    # Take mean across all sequences and timesteps
    # Shape: (F,)
    mean_features = data.mean(axis=(0, 1))

    # Feature layout: [Ask_Price_1..N, Ask_Vol_1..N, Bid_Price_1..N, Bid_Vol_1..N]
    ask_prices = mean_features[0:num_levels]
    ask_vols = mean_features[num_levels:2*num_levels]
    bid_prices = mean_features[2*num_levels:3*num_levels]
    bid_vols = mean_features[3*num_levels:4*num_levels]

    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --- Plot 1: Price Level vs Volume (Classic LOB Shape) ---
    ax1 = axes[0]

    # X-axis: price levels (negative for bids, positive for asks)
    bid_levels = -np.arange(1, num_levels + 1)  # -1, -2, ..., -20
    ask_levels = np.arange(1, num_levels + 1)   # 1, 2, ..., 20

    # Reverse bids so level 1 is closest to mid
    ax1.barh(bid_levels, bid_vols[::-1], color='green', alpha=0.7, label='Bids (Buy)')
    ax1.barh(ask_levels, ask_vols, color='red', alpha=0.7, label='Asks (Sell)')

    ax1.axhline(y=0, color='black', linestyle='-', linewidth=2)
    ax1.set_xlabel('Mean Normalized Volume', fontsize=12)
    ax1.set_ylabel('Price Level (from Mid)', fontsize=12)
    ax1.set_title('Average LOB Shape\n(Horizontal Bar Chart)', fontsize=14)
    ax1.legend(loc='upper right')

    # --- Plot 2: Cumulative Volume (Depth) ---
    ax2 = axes[1]

    # Cumulative sum from best price outward
    cum_bid_vol = np.cumsum(bid_vols)
    cum_ask_vol = np.cumsum(ask_vols)

    ax2.fill_between(range(1, num_levels + 1), cum_bid_vol, alpha=0.3, color='green')
    ax2.fill_between(range(1, num_levels + 1), cum_ask_vol, alpha=0.3, color='red')
    ax2.plot(range(1, num_levels + 1), cum_bid_vol, 'g-o', linewidth=2, markersize=4, label='Bid Depth')
    ax2.plot(range(1, num_levels + 1), cum_ask_vol, 'r-o', linewidth=2, markersize=4, label='Ask Depth')

    ax2.set_xlabel('Price Level (from Best)', fontsize=12)
    ax2.set_ylabel('Cumulative Normalized Volume', fontsize=12)
    ax2.set_title('Cumulative Order Book Depth', fontsize=14)
    ax2.legend(loc='upper left')
    ax2.set_xlim(1, num_levels)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")

    plt.show()

    # Print summary statistics
    print("\nLOB Shape Summary:")
    print(f"  Bid volume (L1-L5):  {bid_vols[:5].mean():.4f} (normalized)")
    print(f"  Ask volume (L1-L5):  {ask_vols[:5].mean():.4f} (normalized)")
    print(f"  Bid/Ask imbalance:   {(bid_vols.sum() - ask_vols.sum()):.4f}")


def plot_feature_distributions(data: np.ndarray, num_levels: int = 20, save_path: Optional[str] = None):
    """
    Plot distributions of normalized features.

    After proper normalization:
    - Prices should be centered near 0 (relative to mid)
    - Volumes (after log1p + zscore) should be roughly standard normal
    """
    print("\n" + "=" * 60)
    print("Plotting Feature Distributions")
    print("=" * 60)

    # Flatten to (N*T, F)
    flat_data = data.reshape(-1, data.shape[-1])

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Sample for efficiency
    sample_size = min(100000, len(flat_data))
    indices = np.random.choice(len(flat_data), sample_size, replace=False)
    sample = flat_data[indices]

    # --- Ask Prices Distribution ---
    ax1 = axes[0, 0]
    ask_prices = sample[:, 0:num_levels].flatten()
    ax1.hist(ask_prices, bins=100, density=True, alpha=0.7, color='red')
    ax1.axvline(x=0, color='black', linestyle='--', linewidth=1.5)
    ax1.set_xlabel('Normalized Price (relative to mid)', fontsize=11)
    ax1.set_ylabel('Density', fontsize=11)
    ax1.set_title(f'Ask Prices Distribution\n(mean={ask_prices.mean():.4f}, std={ask_prices.std():.4f})', fontsize=12)

    # --- Bid Prices Distribution ---
    ax2 = axes[0, 1]
    bid_prices = sample[:, 2*num_levels:3*num_levels].flatten()
    ax2.hist(bid_prices, bins=100, density=True, alpha=0.7, color='green')
    ax2.axvline(x=0, color='black', linestyle='--', linewidth=1.5)
    ax2.set_xlabel('Normalized Price (relative to mid)', fontsize=11)
    ax2.set_ylabel('Density', fontsize=11)
    ax2.set_title(f'Bid Prices Distribution\n(mean={bid_prices.mean():.4f}, std={bid_prices.std():.4f})', fontsize=12)

    # --- Ask Volumes Distribution ---
    ax3 = axes[1, 0]
    ask_vols = sample[:, num_levels:2*num_levels].flatten()
    ax3.hist(ask_vols, bins=100, density=True, alpha=0.7, color='red')
    ax3.axvline(x=0, color='black', linestyle='--', linewidth=1.5)
    ax3.set_xlabel('Normalized Volume (log1p)', fontsize=11)
    ax3.set_ylabel('Density', fontsize=11)
    ax3.set_title(f'Ask Volumes Distribution\n(mean={ask_vols.mean():.4f}, std={ask_vols.std():.4f})', fontsize=12)

    # --- Bid Volumes Distribution ---
    ax4 = axes[1, 1]
    bid_vols = sample[:, 3*num_levels:4*num_levels].flatten()
    ax4.hist(bid_vols, bins=100, density=True, alpha=0.7, color='green')
    ax4.axvline(x=0, color='black', linestyle='--', linewidth=1.5)
    ax4.set_xlabel('Normalized Volume (log1p)', fontsize=11)
    ax4.set_ylabel('Density', fontsize=11)
    ax4.set_title(f'Bid Volumes Distribution\n(mean={bid_vols.mean():.4f}, std={bid_vols.std():.4f})', fontsize=12)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")

    plt.show()


def plot_temporal_dynamics(data: np.ndarray, num_levels: int = 20, save_path: Optional[str] = None):
    """
    Plot temporal dynamics within sequences.

    Shows how features evolve over time within sequences.
    Good for verifying data is not constant/corrupted.
    """
    print("\n" + "=" * 60)
    print("Plotting Temporal Dynamics")
    print("=" * 60)

    # Take a few sample sequences
    n_samples = min(5, data.shape[0])
    sample_seqs = data[:n_samples]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    seq_len = data.shape[1]
    time_axis = np.arange(seq_len)

    # --- Best Bid/Ask Price Over Time ---
    ax1 = axes[0, 0]
    for i in range(n_samples):
        ax1.plot(time_axis, sample_seqs[i, :, 0], 'r-', alpha=0.5, linewidth=0.8)  # Ask 1
        ax1.plot(time_axis, sample_seqs[i, :, 2*num_levels], 'g-', alpha=0.5, linewidth=0.8)  # Bid 1

    ax1.axhline(y=0, color='black', linestyle='--', linewidth=1)
    ax1.set_xlabel('Timestep', fontsize=11)
    ax1.set_ylabel('Normalized Price', fontsize=11)
    ax1.set_title('Best Bid/Ask Price Over Time\n(Sample Sequences)', fontsize=12)

    # --- Best Volume Over Time ---
    ax2 = axes[0, 1]
    for i in range(n_samples):
        ax2.plot(time_axis, sample_seqs[i, :, num_levels], 'r-', alpha=0.5, linewidth=0.8)  # Ask Vol 1
        ax2.plot(time_axis, sample_seqs[i, :, 3*num_levels], 'g-', alpha=0.5, linewidth=0.8)  # Bid Vol 1

    ax2.set_xlabel('Timestep', fontsize=11)
    ax2.set_ylabel('Normalized Volume', fontsize=11)
    ax2.set_title('Best Bid/Ask Volume Over Time\n(Sample Sequences)', fontsize=12)

    # --- Mean Feature Over Time (across all sequences) ---
    ax3 = axes[1, 0]
    mean_over_time = data.mean(axis=0)  # (T, F)

    ax3.plot(time_axis, mean_over_time[:, 0], 'r-', label='Ask Price 1', linewidth=1.5)
    ax3.plot(time_axis, mean_over_time[:, 2*num_levels], 'g-', label='Bid Price 1', linewidth=1.5)
    ax3.fill_between(time_axis,
                     mean_over_time[:, 0] - data.std(axis=0)[:, 0],
                     mean_over_time[:, 0] + data.std(axis=0)[:, 0],
                     alpha=0.2, color='red')

    ax3.axhline(y=0, color='black', linestyle='--', linewidth=1)
    ax3.set_xlabel('Timestep', fontsize=11)
    ax3.set_ylabel('Mean Normalized Price', fontsize=11)
    ax3.set_title('Mean Price Trajectory (±1 std)', fontsize=12)
    ax3.legend()

    # --- Autocorrelation of L1 prices ---
    ax4 = axes[1, 1]
    # Compute autocorrelation for first sequence
    from numpy.fft import fft, ifft
    x = data[0, :, 0]  # Ask price 1, first sequence
    x = x - x.mean()
    autocorr = np.real(ifft(fft(x) * np.conj(fft(x))))
    autocorr = autocorr[:len(autocorr)//2] / autocorr[0]

    ax4.plot(autocorr, 'b-', linewidth=1.5)
    ax4.axhline(y=0, color='black', linestyle='--', linewidth=1)
    ax4.axhline(y=0.05, color='gray', linestyle=':', linewidth=1)
    ax4.axhline(y=-0.05, color='gray', linestyle=':', linewidth=1)
    ax4.set_xlabel('Lag', fontsize=11)
    ax4.set_ylabel('Autocorrelation', fontsize=11)
    ax4.set_title('Autocorrelation of L1 Ask Price\n(Sample Sequence)', fontsize=12)
    ax4.set_xlim(0, min(100, len(autocorr)))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")

    plt.show()


def plot_correlation_heatmap(data: np.ndarray, num_levels: int = 20, save_path: Optional[str] = None):
    """
    Plot correlation heatmap between features.

    Helps understand:
    - Price level correlations (should be high for adjacent levels)
    - Bid/Ask correlations
    - Volume-Price relationships
    """
    print("\n" + "=" * 60)
    print("Plotting Correlation Heatmap")
    print("=" * 60)

    # Flatten to (N*T, F) and sample
    flat_data = data.reshape(-1, data.shape[-1])

    sample_size = min(50000, len(flat_data))
    indices = np.random.choice(len(flat_data), sample_size, replace=False)
    sample = flat_data[indices]

    # Compute correlation matrix
    corr = np.corrcoef(sample.T)

    # Create feature labels
    labels = []
    labels.extend([f'AP{i}' for i in range(1, num_levels + 1)])  # Ask prices
    labels.extend([f'AV{i}' for i in range(1, num_levels + 1)])  # Ask volumes
    labels.extend([f'BP{i}' for i in range(1, num_levels + 1)])  # Bid prices
    labels.extend([f'BV{i}' for i in range(1, num_levels + 1)])  # Bid volumes

    fig, ax = plt.subplots(figsize=(16, 14))

    # Plot heatmap
    im = ax.imshow(corr, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Correlation', fontsize=12)

    # Add gridlines to separate feature groups
    for i in [num_levels, 2*num_levels, 3*num_levels]:
        ax.axhline(y=i-0.5, color='black', linewidth=2)
        ax.axvline(x=i-0.5, color='black', linewidth=2)

    # Labels
    ax.set_xticks(range(0, len(labels), 4))
    ax.set_xticklabels([labels[i] for i in range(0, len(labels), 4)], rotation=45, ha='right')
    ax.set_yticks(range(0, len(labels), 4))
    ax.set_yticklabels([labels[i] for i in range(0, len(labels), 4)])

    ax.set_title('Feature Correlation Heatmap\n(AP=Ask Price, AV=Ask Vol, BP=Bid Price, BV=Bid Vol)', fontsize=14)

    # Add region labels
    text_positions = [num_levels//2, num_levels + num_levels//2, 2*num_levels + num_levels//2, 3*num_levels + num_levels//2]
    text_labels = ['Ask\nPrices', 'Ask\nVols', 'Bid\nPrices', 'Bid\nVols']

    for pos, label in zip(text_positions, text_labels):
        ax.annotate(label, xy=(pos, -2), fontsize=10, ha='center', va='bottom', color='darkblue')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")

    plt.show()

    # Print key correlations
    print("\nKey Correlations:")
    print(f"  L1 Ask Price ↔ L1 Bid Price: {corr[0, 2*num_levels]:.4f}")
    print(f"  L1 Ask Vol ↔ L1 Bid Vol:     {corr[num_levels, 3*num_levels]:.4f}")
    print(f"  L1 Ask Price ↔ L1 Ask Vol:   {corr[0, num_levels]:.4f}")


def verify_data_quality(data: np.ndarray, stats: dict):
    """Print comprehensive data quality report."""
    print("\n" + "=" * 60)
    print("Data Quality Report")
    print("=" * 60)

    print(f"\nShape: {data.shape}")
    print(f"  - Sequences: {data.shape[0]:,}")
    print(f"  - Timesteps: {data.shape[1]}")
    print(f"  - Features: {data.shape[2]}")

    print(f"\nDtype: {data.dtype}")
    print(f"Memory: {data.nbytes / 1e9:.2f} GB")

    print("\n--- Feature Statistics ---")
    print(f"Mean:   {data.mean():>10.6f}")
    print(f"Std:    {data.std():>10.6f}")
    print(f"Min:    {data.min():>10.6f}")
    print(f"Max:    {data.max():>10.6f}")

    print("\n--- Data Quality ---")
    nan_count = np.isnan(data).sum()
    inf_count = np.isinf(data).sum()
    print(f"NaN count: {nan_count}")
    print(f"Inf count: {inf_count}")

    # Outlier check
    outliers_3 = (np.abs(data) > 3).sum()
    outliers_5 = (np.abs(data) > 5).sum()
    print(f"|x| > 3:  {outliers_3:,} ({outliers_3/data.size:.2%})")
    print(f"|x| > 5:  {outliers_5:,} ({outliers_5/data.size:.2%})")

    # Normalization assessment
    print("\n--- Normalization Assessment ---")
    if abs(data.mean()) < 0.1 and 0.5 < data.std() < 2.0:
        print("✓ Data appears well-normalized")
    else:
        print("⚠ Data may need additional normalization")
        print(f"  Expected: mean ≈ 0, std ≈ 1")
        print(f"  Actual:   mean = {data.mean():.4f}, std = {data.std():.4f}")

    # Config from stats
    if 'config' in stats:
        print("\n--- Processing Config ---")
        for k, v in stats['config'].items():
            print(f"  {k}: {v}")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="LOB Data Visualization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full visualization suite
  python visualize_lob.py ./data/processed/BTCUSDT_processed.npy

  # Only LOB shape
  python visualize_lob.py data.npy --plot lob

  # Save figures
  python visualize_lob.py data.npy --save-dir ./figures
        """
    )

    parser.add_argument('input', type=str, help='Path to processed .npy file')
    parser.add_argument('--levels', type=int, default=20, help='Number of price levels')
    parser.add_argument('--plot', type=str, default='all',
                        choices=['all', 'lob', 'dist', 'temporal', 'corr'],
                        help='Which plots to generate')
    parser.add_argument('--save-dir', type=str, help='Directory to save figures')

    args = parser.parse_args()

    # Load data
    data, stats = load_data(args.input)

    # Get levels from stats if available
    num_levels = stats.get('num_levels', args.levels)
    if stats.get('config'):
        num_levels = stats['config'].get('num_levels', num_levels)

    print(f"Loaded: {args.input}")
    print(f"Shape: {data.shape}")
    print(f"Price levels: {num_levels}")

    # Verify data
    verify_data_quality(data, stats)

    # Create save dir if needed
    save_dir = None
    if args.save_dir:
        save_dir = Path(args.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    # Generate plots
    if args.plot in ['all', 'lob']:
        save_path = save_dir / 'lob_shape.png' if save_dir else None
        plot_lob_shape(data, num_levels, save_path)

    if args.plot in ['all', 'dist']:
        save_path = save_dir / 'feature_distributions.png' if save_dir else None
        plot_feature_distributions(data, num_levels, save_path)

    if args.plot in ['all', 'temporal']:
        save_path = save_dir / 'temporal_dynamics.png' if save_dir else None
        plot_temporal_dynamics(data, num_levels, save_path)

    if args.plot in ['all', 'corr']:
        save_path = save_dir / 'correlation_heatmap.png' if save_dir else None
        plot_correlation_heatmap(data, num_levels, save_path)

    print("\n" + "=" * 60)
    print("Visualization Complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()
