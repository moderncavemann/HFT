#!/usr/bin/env python3
"""
Process CryptoRL dataset (jsadighian/cryptorl) for GenLOB-Diff training.

This dataset contains ~2 months of XBTUSD LOB data (Jan-Feb 2020) with:
- 20 levels of depth
- 1 second sampling
- Features: midpoint, spread, bids_distance_0..19, bids_notional_0..19, asks_distance_0..19, asks_notional_0..19

We convert this to our standard format:
- 10 levels
- Features: [ask_price (0:10), ask_vol (10:20), bid_price (20:30), bid_vol (30:40)]
- Window-relative normalization
"""

import os
import sys
import lzma
import glob
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import polars as pl
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s'
)
logger = logging.getLogger(__name__)


def process_single_file(file_path: str, num_levels: int = 10) -> np.ndarray:
    """
    Process a single compressed CSV file.

    Returns:
        Array of shape (N, 40) where 40 = 4 * num_levels
    """
    # Read compressed file - decompress first, then read
    with lzma.open(file_path, 'rb') as f:
        data_bytes = f.read()

    # Try different encodings
    try:
        df = pl.read_csv(data_bytes)
    except Exception:
        # Fallback: read with pandas then convert
        import pandas as pd
        import io
        pdf = pd.read_csv(io.BytesIO(data_bytes), encoding='latin-1')
        df = pl.from_pandas(pdf)

    # Extract relevant columns
    # midpoint, spread -> compute actual prices
    # bids_distance_0..N -> relative distance from mid (negative)
    # asks_distance_0..N -> relative distance from mid (positive)
    # bids_notional_0..N -> volume at bid level
    # asks_notional_0..N -> volume at ask level

    midpoint = df['midpoint'].to_numpy()
    spread = df['spread'].to_numpy()

    # Compute actual prices from distance
    # distance is relative to midpoint: actual_price = midpoint * (1 + distance)
    ask_prices = []
    ask_vols = []
    bid_prices = []
    bid_vols = []

    for i in range(num_levels):
        # Ask prices: mid + distance * mid
        ask_dist = df[f'asks_distance_{i}'].to_numpy()
        ask_price = midpoint * (1 + ask_dist)
        ask_prices.append(ask_price)

        # Ask volumes
        ask_vol = df[f'asks_notional_{i}'].to_numpy()
        ask_vols.append(ask_vol)

        # Bid prices: mid + distance * mid (distance is negative for bids)
        bid_dist = df[f'bids_distance_{i}'].to_numpy()
        bid_price = midpoint * (1 + bid_dist)
        bid_prices.append(bid_price)

        # Bid volumes
        bid_vol = df[f'bids_notional_{i}'].to_numpy()
        bid_vols.append(bid_vol)

    # Stack into shape (N, 40)
    # Order: [ask_price_1..10, ask_vol_1..10, bid_price_1..10, bid_vol_1..10]
    ask_prices = np.stack(ask_prices, axis=1)  # (N, 10)
    ask_vols = np.stack(ask_vols, axis=1)      # (N, 10)
    bid_prices = np.stack(bid_prices, axis=1)  # (N, 10)
    bid_vols = np.stack(bid_vols, axis=1)      # (N, 10)

    data = np.concatenate([ask_prices, ask_vols, bid_prices, bid_vols], axis=1)

    return data.astype(np.float32)


def create_windows(
    data: np.ndarray,
    seq_len: int = 100,
    stride: int = 50,
    subsample: int = 1
) -> np.ndarray:
    """
    Create overlapping windows with normalization.

    Args:
        data: (N, 40) raw LOB data
        seq_len: Window length
        stride: Step between windows
        subsample: Subsampling factor (1 = no subsampling)

    Returns:
        Array of shape (num_windows, seq_len, 40)
    """
    num_levels = 10

    # Subsample if needed
    if subsample > 1:
        data = data[::subsample]

    n_samples = len(data)
    windows = []

    for start in range(0, n_samples - seq_len + 1, stride):
        window = data[start:start + seq_len].copy()  # (seq_len, 40)

        # Window-relative normalization for prices
        # Reference: first timestep's mid price
        ref_mid = (window[0, 0] + window[0, 2 * num_levels]) / 2  # (ask_1 + bid_1) / 2

        if ref_mid > 0:
            # Normalize prices relative to reference mid
            # Scale by 100 to make price changes more visible
            scale = 100.0

            # Ask prices (0:10)
            window[:, 0:num_levels] = (window[:, 0:num_levels] - ref_mid) / ref_mid * scale

            # Bid prices (20:30)
            window[:, 2*num_levels:3*num_levels] = (window[:, 2*num_levels:3*num_levels] - ref_mid) / ref_mid * scale

            # Volumes: log1p normalization
            # Ask volumes (10:20)
            window[:, num_levels:2*num_levels] = np.log1p(window[:, num_levels:2*num_levels]) / 15.0

            # Bid volumes (30:40)
            window[:, 3*num_levels:4*num_levels] = np.log1p(window[:, 3*num_levels:4*num_levels]) / 15.0

            windows.append(window)

    if not windows:
        return np.array([])

    return np.stack(windows, axis=0)


def process_cryptorl(
    input_dir: str,
    output_path: str,
    num_levels: int = 10,
    seq_len: int = 100,
    stride: int = 50,
    subsample: int = 4,  # 1s -> 4s effective sampling
    max_files: int = None
):
    """
    Process all CryptoRL files into training data.

    Args:
        input_dir: Directory containing .csv.xz files
        output_path: Output .npz file path
        num_levels: Number of LOB levels to use
        seq_len: Sequence length
        stride: Stride between windows
        subsample: Subsampling factor
        max_files: Maximum number of files to process (None = all)
    """
    # Find all compressed files
    files = sorted(glob.glob(os.path.join(input_dir, "*.csv.xz")))

    if max_files:
        files = files[:max_files]

    logger.info(f"Found {len(files)} files to process")

    all_windows = []

    for file_path in tqdm(files, desc="Processing files"):
        try:
            # Process single file
            data = process_single_file(file_path, num_levels)
            logger.info(f"  {Path(file_path).name}: {len(data):,} rows")

            # Create windows
            windows = create_windows(data, seq_len, stride, subsample)

            if len(windows) > 0:
                all_windows.append(windows)
                logger.info(f"    -> {len(windows):,} windows")

        except Exception as e:
            logger.error(f"Failed to process {file_path}: {e}")
            continue

    if not all_windows:
        logger.error("No data processed!")
        return

    # Concatenate all windows
    all_data = np.concatenate(all_windows, axis=0)

    logger.info(f"\nTotal sequences: {len(all_data):,}")
    logger.info(f"Shape: {all_data.shape}")

    # Check statistics
    logger.info("\nData statistics:")
    logger.info(f"  Ask_P1 mean: {all_data[:, :, 0].mean():.4f}")
    logger.info(f"  Ask_P1 std:  {all_data[:, :, 0].std():.4f}")
    logger.info(f"  Bid_P1 mean: {all_data[:, :, 20].mean():.4f}")
    logger.info(f"  Bid_P1 std:  {all_data[:, :, 20].std():.4f}")

    # Check for NaN/Inf
    nan_count = np.isnan(all_data).sum()
    inf_count = np.isinf(all_data).sum()
    logger.info(f"  NaN count: {nan_count}")
    logger.info(f"  Inf count: {inf_count}")

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.savez_compressed(output_path, data=all_data)

    file_size = os.path.getsize(output_path + '.npz' if not output_path.endswith('.npz') else output_path)
    logger.info(f"\nSaved to: {output_path}")
    logger.info(f"File size: {file_size / 1024 / 1024:.1f} MB")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Process CryptoRL dataset")
    parser.add_argument('--input', type=str,
                        default='./data/kaggle/jsadighian_cryptorl',
                        help='Input directory with .csv.xz files')
    parser.add_argument('--output', type=str,
                        default='./data/processed/cryptorl_L10_seq100.npz',
                        help='Output file path')
    parser.add_argument('--num-levels', type=int, default=10)
    parser.add_argument('--seq-len', type=int, default=100)
    parser.add_argument('--stride', type=int, default=50)
    parser.add_argument('--subsample', type=int, default=4,
                        help='Subsampling factor (1s data -> 4s effective)')
    parser.add_argument('--max-files', type=int, default=None,
                        help='Max files to process (for testing)')

    args = parser.parse_args()

    process_cryptorl(
        input_dir=args.input,
        output_path=args.output,
        num_levels=args.num_levels,
        seq_len=args.seq_len,
        stride=args.stride,
        subsample=args.subsample,
        max_files=args.max_files
    )


if __name__ == '__main__':
    main()
