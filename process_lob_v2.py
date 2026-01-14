#!/usr/bin/env python3
"""
LOB Data Processing V2 - Fixed Normalization
=============================================
Key fixes:
1. Window-relative price normalization (not instantaneous mid-relative)
2. Larger stride to capture meaningful price dynamics
3. Separate normalization for prices and volumes
4. Preserve temporal dynamics within each sequence

Author: HFT World Model Project (KDD 2026)
"""

import numpy as np
import polars as pl
import json
import logging
from pathlib import Path
from typing import Tuple, Dict

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s'
)
logger = logging.getLogger(__name__)


def process_lob_v2(
    input_path: str,
    output_dir: str = "./data/processed",
    num_levels: int = 10,
    seq_len: int = 100,
    stride: int = 50,  # Larger stride to capture more price movement
    subsample: int = 4,  # Take every Nth row (reduce 250ms -> 1s resolution)
) -> Path:
    """
    Process LOB data with improved normalization.

    Key differences from V1:
    - Prices normalized relative to WINDOW START (not instantaneous mid)
    - Larger stride between windows
    - Subsampling to get more meaningful dynamics
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading: {input_path}")

    # Load data
    df = pl.read_csv(input_path)
    logger.info(f"Loaded {len(df):,} rows")

    # Rename columns
    new_names = ['idx', 'timestamp', 'datetime']
    for i in range(1, num_levels + 1):
        new_names.extend([f'bid_price_{i}', f'bid_vol_{i}'])
    for i in range(1, num_levels + 1):
        new_names.extend([f'ask_price_{i}', f'ask_vol_{i}'])

    if len(df.columns) != len(new_names):
        actual_levels = (len(df.columns) - 3) // 4
        logger.info(f"Adjusting to {actual_levels} levels")
        num_levels = actual_levels
        new_names = ['idx', 'timestamp', 'datetime']
        for i in range(1, num_levels + 1):
            new_names.extend([f'bid_price_{i}', f'bid_vol_{i}'])
        for i in range(1, num_levels + 1):
            new_names.extend([f'ask_price_{i}', f'ask_vol_{i}'])

    df.columns = new_names

    # Subsample (reduce frequency)
    if subsample > 1:
        df = df.gather_every(subsample)
        logger.info(f"After subsampling ({subsample}x): {len(df):,} rows")

    # Sort by timestamp
    df = df.sort('timestamp')

    # Extract raw prices and volumes as numpy
    price_cols = [f'bid_price_{i}' for i in range(1, num_levels + 1)] + \
                 [f'ask_price_{i}' for i in range(1, num_levels + 1)]
    vol_cols = [f'bid_vol_{i}' for i in range(1, num_levels + 1)] + \
               [f'ask_vol_{i}' for i in range(1, num_levels + 1)]

    prices = df.select(price_cols).to_numpy().astype(np.float64)
    volumes = df.select(vol_cols).to_numpy().astype(np.float64)

    # Compute mid price for reference
    mid_price = (prices[:, 0] + prices[:, num_levels]) / 2  # (bid_1 + ask_1) / 2

    logger.info(f"Raw mid price: mean={mid_price.mean():.2f}, std={mid_price.std():.2f}")

    # === BUILD SEQUENCES WITH WINDOW-RELATIVE NORMALIZATION ===
    n_samples = len(prices)
    n_sequences = (n_samples - seq_len) // stride + 1

    logger.info(f"Building {n_sequences:,} sequences (len={seq_len}, stride={stride})...")

    # Feature dimension: prices (2*levels) + volumes (2*levels) = 4*levels
    feat_dim = 4 * num_levels
    sequences = np.zeros((n_sequences, seq_len, feat_dim), dtype=np.float32)

    # Statistics for logging
    price_stds = []
    vol_stds = []

    for i in range(n_sequences):
        start = i * stride
        end = start + seq_len

        # Get window data
        window_prices = prices[start:end]  # (seq_len, 2*levels)
        window_vols = volumes[start:end]   # (seq_len, 2*levels)
        window_mid = mid_price[start:end]

        # === PRICE NORMALIZATION ===
        # Method: Relative to window's FIRST mid price, scaled to basis points
        # This preserves the temporal dynamics within the window
        ref_mid = window_mid[0]  # Reference price = first mid in window

        # For each price level, compute: (price - ref_mid) / ref_mid * scale
        # Scale factor to get reasonable values (10000 = basis points, then /100 for ~unit scale)
        scale = 100.0  # 1 unit ≈ 1 basis point * 100 = 1%

        norm_prices = (window_prices - ref_mid) / ref_mid * scale

        # === VOLUME NORMALIZATION ===
        # Log1p + window z-score
        log_vols = np.log1p(window_vols)
        vol_mean = log_vols.mean(axis=0, keepdims=True)
        vol_std = log_vols.std(axis=0, keepdims=True) + 1e-8
        norm_vols = (log_vols - vol_mean) / vol_std

        # === CONSTRUCT FEATURE VECTOR ===
        # Order: [Ask_Price_1..N, Ask_Vol_1..N, Bid_Price_1..N, Bid_Vol_1..N]
        # Prices: first num_levels are bid, next num_levels are ask
        bid_prices_norm = norm_prices[:, :num_levels]
        ask_prices_norm = norm_prices[:, num_levels:]
        bid_vols_norm = norm_vols[:, :num_levels]
        ask_vols_norm = norm_vols[:, num_levels:]

        features = np.concatenate([
            ask_prices_norm,  # (seq_len, levels)
            ask_vols_norm,
            bid_prices_norm,
            bid_vols_norm
        ], axis=1)  # (seq_len, 4*levels)

        sequences[i] = features

        # Track statistics
        price_stds.append(norm_prices.std())
        vol_stds.append(norm_vols.std())

    logger.info(f"Price std across windows: mean={np.mean(price_stds):.4f}")
    logger.info(f"Volume std across windows: mean={np.mean(vol_stds):.4f}")

    # Handle NaN/Inf
    nan_count = np.isnan(sequences).sum()
    inf_count = np.isinf(sequences).sum()
    logger.info(f"NaN: {nan_count}, Inf: {inf_count}")
    sequences = np.nan_to_num(sequences, nan=0.0, posinf=0.0, neginf=0.0)

    # Clip outliers
    clip_count = (np.abs(sequences) > 10).sum()
    if clip_count > 0:
        logger.info(f"Clipping {clip_count} values beyond ±10")
        sequences = np.clip(sequences, -10, 10)

    logger.info(f"Final shape: {sequences.shape}")

    # === VERIFY TEMPORAL DYNAMICS ===
    # Check that prices actually vary within windows
    sample_window = sequences[100]
    ask_p1 = sample_window[:, 0]  # Ask price level 1
    logger.info(f"\nSample window Ask_P1:")
    logger.info(f"  Values: {ask_p1[:10]}")
    logger.info(f"  Std: {ask_p1.std():.4f}")
    logger.info(f"  Range: [{ask_p1.min():.4f}, {ask_p1.max():.4f}]")

    # === SAVE ===
    output_path = output_dir / f"BTCUSDT_LOB_v2_L{num_levels}_seq{seq_len}_stride{stride}.npz"
    np.savez_compressed(output_path, data=sequences)
    logger.info(f"Saved: {output_path}")
    logger.info(f"Size: {output_path.stat().st_size / 1e6:.1f} MB")

    # Save stats
    stats = {
        'input_file': str(input_path),
        'output_shape': list(sequences.shape),
        'num_levels': num_levels,
        'sequence_length': seq_len,
        'stride': stride,
        'subsample': subsample,
        'feature_order': ['ask_price_1..N', 'ask_vol_1..N', 'bid_price_1..N', 'bid_vol_1..N'],
        'price_normalization': 'window_relative_percentage',
        'volume_normalization': 'log1p_window_zscore',
        'global_stats': {
            'mean': float(sequences.mean()),
            'std': float(sequences.std()),
            'min': float(sequences.min()),
            'max': float(sequences.max()),
        }
    }

    stats_path = output_path.with_suffix('.json')
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)

    # Print verification
    print("\n" + "=" * 60)
    print("Processing Complete (V2)")
    print("=" * 60)
    print(f"Output: {output_path}")
    print(f"Shape: {sequences.shape}")
    print(f"\nGlobal stats:")
    print(f"  Mean: {sequences.mean():.4f}")
    print(f"  Std:  {sequences.std():.4f}")
    print(f"\nVerification - Sample window dynamics:")
    print(f"  Ask_P1 std within window: {ask_p1.std():.4f}")
    print(f"  (Should be > 0.01 for meaningful dynamics)")
    print("=" * 60)

    return output_path


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="Process LOB Data V2")
    parser.add_argument('input', type=str, help='Input CSV file')
    parser.add_argument('--output-dir', type=str, default='./data/processed')
    parser.add_argument('--seq-len', type=int, default=100)
    parser.add_argument('--stride', type=int, default=50)
    parser.add_argument('--subsample', type=int, default=4)

    args = parser.parse_args()

    process_lob_v2(
        args.input,
        args.output_dir,
        seq_len=args.seq_len,
        stride=args.stride,
        subsample=args.subsample
    )
