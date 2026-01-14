#!/usr/bin/env python3
"""
Process Siavashraz BTC LOB Dataset
==================================
Specialized processor for the siavashraz/bitcoin-perpetualbtcusdtp-limit-order-book-data
dataset format.

Format: timestamp, datetime, bid_price_1, bid_vol_1, ..., ask_price_1, ask_vol_1, ...
"""

import os
import sys
import json
import logging
from pathlib import Path
import numpy as np
import polars as pl

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s'
)
logger = logging.getLogger(__name__)


def process_siavashraz_lob(
    input_path: str,
    output_dir: str = "./data/processed",
    num_levels: int = 10,  # This dataset has 10 levels each side
    seq_len: int = 100,
    stride: int = 1
) -> Path:
    """Process the Siavashraz LOB dataset."""

    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading: {input_path}")
    logger.info(f"File size: {input_path.stat().st_size / 1e9:.2f} GB")

    # Read with Polars for speed
    df = pl.read_csv(input_path)
    logger.info(f"Loaded {len(df):,} rows, {len(df.columns)} columns")

    # The format is:
    # Col 0: index
    # Col 1: timestamp (ms)
    # Col 2: datetime string
    # Cols 3-22: bid_price_1, bid_vol_1, bid_price_2, bid_vol_2, ... (10 levels)
    # Cols 23-42: ask_price_1, ask_vol_1, ask_price_2, ask_vol_2, ... (10 levels)

    # Rename columns for clarity
    new_names = ['idx', 'timestamp', 'datetime']
    for i in range(1, num_levels + 1):
        new_names.extend([f'bid_price_{i}', f'bid_vol_{i}'])
    for i in range(1, num_levels + 1):
        new_names.extend([f'ask_price_{i}', f'ask_vol_{i}'])

    # Check column count matches
    if len(df.columns) != len(new_names):
        logger.warning(f"Column mismatch: expected {len(new_names)}, got {len(df.columns)}")
        logger.info(f"Columns: {df.columns[:10]}...")
        # Adjust based on actual structure
        actual_levels = (len(df.columns) - 3) // 4
        logger.info(f"Detected {actual_levels} price levels")
        num_levels = actual_levels
        new_names = ['idx', 'timestamp', 'datetime']
        for i in range(1, num_levels + 1):
            new_names.extend([f'bid_price_{i}', f'bid_vol_{i}'])
        for i in range(1, num_levels + 1):
            new_names.extend([f'ask_price_{i}', f'ask_vol_{i}'])

    df.columns = new_names

    # Sort by timestamp
    df = df.sort('timestamp')

    # Compute mid-price
    logger.info("Computing mid-price...")
    df = df.with_columns(
        ((pl.col('bid_price_1') + pl.col('ask_price_1')) / 2).alias('mid_price')
    )

    # === NORMALIZATION ===
    logger.info("Normalizing prices (relative to mid-price)...")

    # Price normalization: (price - mid) / mid
    price_exprs = []
    for i in range(1, num_levels + 1):
        price_exprs.append(
            ((pl.col(f'bid_price_{i}') - pl.col('mid_price')) / pl.col('mid_price')).alias(f'bid_price_{i}_norm')
        )
        price_exprs.append(
            ((pl.col(f'ask_price_{i}') - pl.col('mid_price')) / pl.col('mid_price')).alias(f'ask_price_{i}_norm')
        )

    df = df.with_columns(price_exprs)

    logger.info("Normalizing volumes (log1p + z-score)...")

    # Volume normalization: log1p first
    vol_log_exprs = []
    for i in range(1, num_levels + 1):
        vol_log_exprs.append(pl.col(f'bid_vol_{i}').log1p().alias(f'bid_vol_{i}_log'))
        vol_log_exprs.append(pl.col(f'ask_vol_{i}').log1p().alias(f'ask_vol_{i}_log'))

    df = df.with_columns(vol_log_exprs)

    # Then z-score
    vol_cols_log = [f'bid_vol_{i}_log' for i in range(1, num_levels + 1)] + \
                   [f'ask_vol_{i}_log' for i in range(1, num_levels + 1)]

    means = {col: df[col].mean() for col in vol_cols_log}
    stds = {col: df[col].std() for col in vol_cols_log}

    vol_norm_exprs = []
    for col in vol_cols_log:
        norm_col = col.replace('_log', '_norm')
        vol_norm_exprs.append(
            ((pl.col(col) - means[col]) / stds[col]).alias(norm_col)
        )

    df = df.with_columns(vol_norm_exprs)

    # === CONSTRUCT FEATURE VECTOR ===
    logger.info("Constructing feature vector...")

    # Feature order: [Ask_Price_1..N, Ask_Vol_1..N, Bid_Price_1..N, Bid_Vol_1..N]
    feature_cols = []
    feature_cols.extend([f'ask_price_{i}_norm' for i in range(1, num_levels + 1)])
    feature_cols.extend([f'ask_vol_{i}_norm' for i in range(1, num_levels + 1)])
    feature_cols.extend([f'bid_price_{i}_norm' for i in range(1, num_levels + 1)])
    feature_cols.extend([f'bid_vol_{i}_norm' for i in range(1, num_levels + 1)])

    features = df.select(feature_cols).to_numpy().astype(np.float32)

    # Handle NaN/Inf
    nan_count = np.isnan(features).sum()
    inf_count = np.isinf(features).sum()
    logger.info(f"NaN count: {nan_count}, Inf count: {inf_count}")

    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    # Clip outliers
    clip_count = (np.abs(features) > 10).sum()
    if clip_count > 0:
        logger.info(f"Clipping {clip_count} outliers beyond ±10 std")
        features = np.clip(features, -10, 10)

    logger.info(f"Feature matrix shape: {features.shape}")

    # === BUILD SEQUENCES ===
    logger.info(f"Building sequences (len={seq_len}, stride={stride})...")

    n_samples, feat_dim = features.shape
    n_sequences = (n_samples - seq_len) // stride + 1

    logger.info(f"Creating {n_sequences:,} sequences...")

    # Use stride tricks for memory efficiency
    from numpy.lib.stride_tricks import sliding_window_view
    sequences = sliding_window_view(features, (seq_len, feat_dim))
    sequences = sequences[::stride, 0, :, :]
    sequences = np.ascontiguousarray(sequences).astype(np.float32)

    logger.info(f"Sequences shape: {sequences.shape}")

    # === SAVE OUTPUT (compressed to save space) ===
    output_path = output_dir / f"BTCUSDT_LOB_L{num_levels}_seq{seq_len}.npz"
    logger.info(f"Saving compressed array (~{sequences.nbytes / 1e9:.2f} GB uncompressed)...")
    np.savez_compressed(output_path, data=sequences)
    logger.info(f"Saved: {output_path}")
    logger.info(f"Compressed size: {output_path.stat().st_size / 1e6:.1f} MB")

    # Save stats
    stats = {
        'input_file': str(input_path),
        'output_shape': list(sequences.shape),
        'num_levels': num_levels,
        'sequence_length': seq_len,
        'stride': stride,
        'feature_order': ['ask_price_1..N', 'ask_vol_1..N', 'bid_price_1..N', 'bid_vol_1..N'],
        'price_normalization': 'relative_to_mid',
        'volume_normalization': 'log1p_zscore',
        'volume_stats': {
            'means': {k: float(v) for k, v in means.items()},
            'stds': {k: float(v) for k, v in stds.items()},
        },
        'data_quality': {
            'nan_count': int(nan_count),
            'inf_count': int(inf_count),
            'clipped_count': int(clip_count),
        },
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
    logger.info(f"Saved stats: {stats_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("Processing Complete!")
    print("=" * 60)
    print(f"Output: {output_path}")
    print(f"Shape: {sequences.shape}")
    print(f"  - Sequences: {sequences.shape[0]:,}")
    print(f"  - Timesteps: {sequences.shape[1]}")
    print(f"  - Features: {sequences.shape[2]}")
    print(f"\nGlobal Stats:")
    print(f"  Mean: {sequences.mean():.6f}")
    print(f"  Std:  {sequences.std():.6f}")
    print(f"  Min:  {sequences.min():.6f}")
    print(f"  Max:  {sequences.max():.6f}")
    print("=" * 60)

    return output_path


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="Process Siavashraz LOB Dataset")
    parser.add_argument('input', type=str, help='Input CSV file')
    parser.add_argument('--output-dir', type=str, default='./data/processed')
    parser.add_argument('--seq-len', type=int, default=100)
    parser.add_argument('--stride', type=int, default=1)

    args = parser.parse_args()

    process_siavashraz_lob(
        args.input,
        args.output_dir,
        seq_len=args.seq_len,
        stride=args.stride
    )
