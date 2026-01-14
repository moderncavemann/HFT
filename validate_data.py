#!/usr/bin/env python3
"""
Data Validation Script
======================
Quick validation of processed LOB data for the World Model.
"""

import sys
import json
from pathlib import Path
import numpy as np

def validate(npy_path: str):
    """Validate processed data file."""
    npy_path = Path(npy_path)

    if not npy_path.exists():
        print(f"Error: File not found: {npy_path}")
        sys.exit(1)

    print("=" * 60)
    print("LOB Data Validation Report")
    print("=" * 60)

    # Load data
    print(f"\nLoading: {npy_path}")
    data = np.load(npy_path)

    # Basic info
    print(f"\n{'='*20} Shape Info {'='*20}")
    print(f"Shape: {data.shape}")
    print(f"  - Num sequences:    {data.shape[0]:,}")
    print(f"  - Sequence length:  {data.shape[1]}")
    print(f"  - Feature dimension: {data.shape[2]}")
    print(f"Dtype: {data.dtype}")
    print(f"Memory: {data.nbytes / 1e9:.3f} GB")

    # Feature breakdown (assuming depth20)
    n_levels = data.shape[2] // 4  # 4 features per level: ask_p, ask_v, bid_p, bid_v
    print(f"\nInferred levels: {n_levels}")
    print("Feature layout: [Ask_Price_1..N, Ask_Vol_1..N, Bid_Price_1..N, Bid_Vol_1..N]")

    # Statistics
    print(f"\n{'='*20} Global Statistics {'='*20}")
    print(f"Mean:   {data.mean():>10.6f}")
    print(f"Std:    {data.std():>10.6f}")
    print(f"Min:    {data.min():>10.6f}")
    print(f"Max:    {data.max():>10.6f}")
    print(f"Median: {np.median(data):>10.6f}")

    # Per-feature statistics
    print(f"\n{'='*20} Per-Feature Statistics (averaged across all sequences) {'='*20}")

    # Reshape to (all_timesteps, features)
    flat_data = data.reshape(-1, data.shape[2])
    feature_means = flat_data.mean(axis=0)
    feature_stds = flat_data.std(axis=0)

    # Group by feature type
    if n_levels == 20:
        groups = {
            'Ask Prices (1-20)': (0, 20),
            'Ask Volumes (1-20)': (20, 40),
            'Bid Prices (1-20)': (40, 60),
            'Bid Volumes (1-20)': (60, 80),
        }
    else:
        groups = {'All Features': (0, data.shape[2])}

    for name, (start, end) in groups.items():
        means = feature_means[start:end]
        stds = feature_stds[start:end]
        print(f"\n{name}:")
        print(f"  Mean range: [{means.min():.4f}, {means.max():.4f}]")
        print(f"  Std range:  [{stds.min():.4f}, {stds.max():.4f}]")

    # Data quality checks
    print(f"\n{'='*20} Data Quality Checks {'='*20}")

    nan_count = np.isnan(data).sum()
    inf_count = np.isinf(data).sum()
    zero_count = (data == 0).sum()

    print(f"NaN values:     {nan_count:>10} ({nan_count/data.size:.4%})")
    print(f"Inf values:     {inf_count:>10} ({inf_count/data.size:.4%})")
    print(f"Zero values:    {zero_count:>10} ({zero_count/data.size:.4%})")

    # Outlier detection
    outliers_3std = (np.abs(data) > 3).sum()
    outliers_5std = (np.abs(data) > 5).sum()
    print(f"|x| > 3:        {outliers_3std:>10} ({outliers_3std/data.size:.4%})")
    print(f"|x| > 5:        {outliers_5std:>10} ({outliers_5std/data.size:.4%})")

    # Temporal consistency check (adjacent timestep differences)
    print(f"\n{'='*20} Temporal Consistency {'='*20}")

    # Compute difference between adjacent timesteps
    diff = np.diff(data, axis=1)  # (N, T-1, F)

    print(f"Mean absolute change between timesteps: {np.abs(diff).mean():.6f}")
    print(f"Max absolute change between timesteps:  {np.abs(diff).max():.6f}")

    # Check for constant sequences (potential data issues)
    const_seqs = (diff == 0).all(axis=(1, 2)).sum()
    print(f"Constant sequences (potential issue):   {const_seqs}")

    # Ready for training assessment
    print(f"\n{'='*20} Training Readiness Assessment {'='*20}")

    issues = []

    if nan_count > 0:
        issues.append(f"Contains {nan_count} NaN values")
    if inf_count > 0:
        issues.append(f"Contains {inf_count} Inf values")
    if outliers_5std / data.size > 0.01:
        issues.append(f"High outlier ratio: {outliers_5std/data.size:.2%}")
    if const_seqs > data.shape[0] * 0.01:
        issues.append(f"Many constant sequences: {const_seqs}")
    if data.std() < 0.1:
        issues.append(f"Low variance: std={data.std():.4f}")
    if data.std() > 10:
        issues.append(f"High variance: std={data.std():.4f}")

    if not issues:
        print("✓ Data appears ready for training!")
        print("  - Normalization looks appropriate")
        print("  - No NaN/Inf values")
        print("  - Reasonable variance")
    else:
        print("⚠ Potential issues detected:")
        for issue in issues:
            print(f"  - {issue}")

    # Load stats file if available
    stats_path = npy_path.with_name(npy_path.stem + '_stats.json')
    if stats_path.exists():
        print(f"\n{'='*20} Normalization Info (from stats file) {'='*20}")
        with open(stats_path) as f:
            stats = json.load(f)

        if 'price_normalization' in stats:
            print(f"Price normalization: {stats['price_normalization'].get('method', 'N/A')}")
        if 'volume_normalization' in stats:
            print(f"Volume normalization: {stats['volume_normalization'].get('method', 'N/A')}")
        if 'config' in stats:
            cfg = stats['config']
            print(f"Symbol: {cfg.get('symbol', 'N/A')}")
            print(f"Date range: {cfg.get('start_date', 'N/A')} to {cfg.get('end_date', 'N/A')}")

    print("\n" + "=" * 60)
    print("Validation Complete!")
    print("=" * 60)

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python validate_data.py <path_to_npy_file>")
        print("Example: python validate_data.py ./data/processed/BTCUSDT_depth20_20241101_20241130.npy")
        sys.exit(1)

    validate(sys.argv[1])
