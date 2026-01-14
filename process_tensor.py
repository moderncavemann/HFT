#!/usr/bin/env python3
"""
LOB Data Processing Pipeline
============================
High-performance data processing using Polars (optimized for M3 Ultra).
Converts raw LOB data into normalized tensors for Diffusion Model training.

Key Features:
- Polars for 10-100x faster processing than Pandas on M3
- Log-return price normalization (stationary)
- Log1p volume normalization (heavy-tail handling)
- NaN/Inf detection and handling
- Memory-efficient streaming for large files

Author: HFT World Model Project (KDD 2026)
"""

import os
import sys
import json
import gzip
import logging
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any, Union
from dataclasses import dataclass, field
from concurrent.futures import ProcessPoolExecutor
import warnings

import numpy as np
import polars as pl

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class ProcessingConfig:
    """Configuration for data processing pipeline."""

    # Input/Output
    input_path: Optional[Path] = None
    output_dir: Path = field(default_factory=lambda: Path("./data/processed"))

    # LOB structure
    num_levels: int = 20  # Number of price levels

    # Normalization settings
    price_norm: str = "log_return"  # "log_return", "mid_relative", "zscore"
    volume_norm: str = "log1p"  # "log1p", "log1p_zscore", "zscore"

    # Sequence settings (for model input)
    sequence_length: int = 100
    stride: int = 1

    # Data quality
    max_nan_ratio: float = 0.01  # Max allowed NaN ratio
    clip_outliers: bool = True
    outlier_std: float = 10.0  # Clip values beyond this many stds

    # Performance
    n_threads: int = 8  # Polars thread pool size

    def __post_init__(self):
        if self.input_path:
            self.input_path = Path(self.input_path)
        self.output_dir = Path(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Configure Polars for M3 Ultra
        os.environ["POLARS_MAX_THREADS"] = str(self.n_threads)


# =============================================================================
# Data Loading (Multiple Formats)
# =============================================================================

class LOBDataLoader:
    """Load LOB data from various formats using Polars."""

    def __init__(self, config: ProcessingConfig):
        self.config = config

    def load(self, path: Path) -> pl.DataFrame:
        """Auto-detect format and load data."""
        path = Path(path)
        suffix = path.suffix.lower()

        logger.info(f"Loading: {path}")
        logger.info(f"Format: {suffix}")

        if suffix == '.parquet':
            return self._load_parquet(path)
        elif suffix == '.csv':
            return self._load_csv(path)
        elif suffix == '.gz':
            # Check inner format
            if str(path).endswith('.jsonl.gz'):
                return self._load_jsonl_gz(path)
            elif str(path).endswith('.csv.gz'):
                return self._load_csv_gz(path)
            else:
                return self._load_jsonl_gz(path)  # Default assumption
        elif suffix == '.jsonl':
            return self._load_jsonl(path)
        else:
            raise ValueError(f"Unsupported format: {suffix}")

    def _load_parquet(self, path: Path) -> pl.DataFrame:
        """Load Parquet file."""
        return pl.read_parquet(path)

    def _load_csv(self, path: Path) -> pl.DataFrame:
        """Load CSV file with automatic type inference."""
        return pl.read_csv(path, infer_schema_length=10000)

    def _load_csv_gz(self, path: Path) -> pl.DataFrame:
        """Load gzipped CSV."""
        return pl.read_csv(path, infer_schema_length=10000)

    def _load_jsonl(self, path: Path) -> pl.DataFrame:
        """Load JSON Lines file."""
        return pl.read_ndjson(path)

    def _load_jsonl_gz(self, path: Path) -> pl.DataFrame:
        """Load gzipped JSON Lines (common for WebSocket data)."""
        logger.info("Loading gzipped JSONL (streaming)...")

        records = []
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    flat = self._flatten_orderbook(record)
                    records.append(flat)

                    if i % 100000 == 0 and i > 0:
                        logger.info(f"  Loaded {i:,} records...")
                except json.JSONDecodeError:
                    continue

        logger.info(f"Total records: {len(records):,}")
        return pl.DataFrame(records)

    def _flatten_orderbook(self, record: Dict) -> Dict:
        """Flatten nested orderbook JSON to flat structure."""
        flat = {
            'timestamp': record.get('T', record.get('E', record.get('local_ts', 0))),
        }

        # Handle bids
        bids = record.get('bids', record.get('b', []))
        for i in range(self.config.num_levels):
            if i < len(bids):
                flat[f'bid_price_{i+1}'] = float(bids[i][0])
                flat[f'bid_vol_{i+1}'] = float(bids[i][1])
            else:
                flat[f'bid_price_{i+1}'] = 0.0
                flat[f'bid_vol_{i+1}'] = 0.0

        # Handle asks
        asks = record.get('asks', record.get('a', []))
        for i in range(self.config.num_levels):
            if i < len(asks):
                flat[f'ask_price_{i+1}'] = float(asks[i][0])
                flat[f'ask_vol_{i+1}'] = float(asks[i][1])
            else:
                flat[f'ask_price_{i+1}'] = 0.0
                flat[f'ask_vol_{i+1}'] = 0.0

        return flat


# =============================================================================
# Feature Engineering & Normalization
# =============================================================================

class LOBFeatureProcessor:
    """Process and normalize LOB features using Polars."""

    def __init__(self, config: ProcessingConfig):
        self.config = config
        self.stats: Dict[str, Any] = {}

    def process(self, df: pl.DataFrame) -> Tuple[np.ndarray, Dict]:
        """
        Full processing pipeline.

        Returns:
            - Normalized feature matrix (N, Feature_Dim)
            - Statistics dictionary for inverse transform
        """
        logger.info(f"Processing {len(df):,} rows...")

        # Ensure sorted by timestamp
        if 'timestamp' in df.columns:
            df = df.sort('timestamp')

        # Step 1: Validate structure
        df = self._validate_columns(df)

        # Step 2: Compute mid-price
        df = self._add_mid_price(df)

        # Step 3: Normalize prices
        df, price_stats = self._normalize_prices(df)

        # Step 4: Normalize volumes
        df, vol_stats = self._normalize_volumes(df)

        # Step 5: Construct feature vector
        features = self._construct_features(df)

        # Step 6: Handle NaN/Inf
        features, quality_stats = self._handle_invalid_values(features)

        # Step 7: Clip outliers (optional)
        if self.config.clip_outliers:
            features = self._clip_outliers(features)

        # Compile stats
        self.stats = {
            'price_normalization': price_stats,
            'volume_normalization': vol_stats,
            'data_quality': quality_stats,
            'feature_dim': features.shape[1],
            'num_samples': features.shape[0],
            'num_levels': self.config.num_levels,
        }

        return features, self.stats

    def _validate_columns(self, df: pl.DataFrame) -> pl.DataFrame:
        """Validate required columns exist."""
        required = []
        for i in range(1, self.config.num_levels + 1):
            required.extend([
                f'bid_price_{i}', f'bid_vol_{i}',
                f'ask_price_{i}', f'ask_vol_{i}'
            ])

        missing = [c for c in required if c not in df.columns]
        if missing:
            # Try alternative column names
            logger.warning(f"Missing columns: {missing[:5]}...")
            logger.info("Attempting column name mapping...")

            # Common alternative patterns
            df = self._map_column_names(df)

            missing = [c for c in required if c not in df.columns]
            if missing:
                raise ValueError(f"Cannot find required columns: {missing[:5]}")

        return df

    def _map_column_names(self, df: pl.DataFrame) -> pl.DataFrame:
        """Map alternative column naming conventions."""
        rename_map = {}

        for col in df.columns:
            col_lower = col.lower()

            # Pattern: bid_1_price -> bid_price_1
            if 'bid' in col_lower and 'price' in col_lower:
                # Extract level number
                import re
                match = re.search(r'\d+', col)
                if match:
                    level = match.group()
                    rename_map[col] = f'bid_price_{level}'

            elif 'bid' in col_lower and ('vol' in col_lower or 'qty' in col_lower or 'size' in col_lower):
                import re
                match = re.search(r'\d+', col)
                if match:
                    level = match.group()
                    rename_map[col] = f'bid_vol_{level}'

            elif 'ask' in col_lower and 'price' in col_lower:
                import re
                match = re.search(r'\d+', col)
                if match:
                    level = match.group()
                    rename_map[col] = f'ask_price_{level}'

            elif 'ask' in col_lower and ('vol' in col_lower or 'qty' in col_lower or 'size' in col_lower):
                import re
                match = re.search(r'\d+', col)
                if match:
                    level = match.group()
                    rename_map[col] = f'ask_vol_{level}'

        if rename_map:
            logger.info(f"Renaming {len(rename_map)} columns")
            df = df.rename(rename_map)

        return df

    def _add_mid_price(self, df: pl.DataFrame) -> pl.DataFrame:
        """Add mid-price column."""
        return df.with_columns(
            ((pl.col('bid_price_1') + pl.col('ask_price_1')) / 2).alias('mid_price')
        )

    def _normalize_prices(self, df: pl.DataFrame) -> Tuple[pl.DataFrame, Dict]:
        """Normalize price columns."""
        logger.info(f"Price normalization: {self.config.price_norm}")

        price_cols = [c for c in df.columns if 'price' in c and c != 'mid_price']
        mid_price = df['mid_price']

        if self.config.price_norm == "log_return":
            # Relative to mid-price: (price - mid) / mid
            # This creates bounded, stationary features
            exprs = []
            for col in price_cols:
                expr = ((pl.col(col) - pl.col('mid_price')) / pl.col('mid_price')).alias(f'{col}_norm')
                exprs.append(expr)

            df = df.with_columns(exprs)

            stats = {
                'method': 'log_return',
                'mid_price_mean': float(mid_price.mean()),
                'mid_price_std': float(mid_price.std()),
            }

        elif self.config.price_norm == "mid_relative":
            # Log of ratio to mid: log(price / mid)
            exprs = []
            for col in price_cols:
                expr = (pl.col(col) / pl.col('mid_price')).log().alias(f'{col}_norm')
                exprs.append(expr)

            df = df.with_columns(exprs)

            stats = {'method': 'mid_relative'}

        elif self.config.price_norm == "zscore":
            # Global z-score (less preferred for non-stationary data)
            for col in price_cols:
                mean_val = df[col].mean()
                std_val = df[col].std()
                df = df.with_columns(
                    ((pl.col(col) - mean_val) / std_val).alias(f'{col}_norm')
                )

            stats = {'method': 'zscore'}

        else:
            raise ValueError(f"Unknown price normalization: {self.config.price_norm}")

        return df, stats

    def _normalize_volumes(self, df: pl.DataFrame) -> Tuple[pl.DataFrame, Dict]:
        """Normalize volume columns."""
        logger.info(f"Volume normalization: {self.config.volume_norm}")

        vol_cols = [c for c in df.columns if 'vol' in c and not c.endswith('_norm')]

        if self.config.volume_norm == "log1p":
            # log(1 + x) - handles zeros and heavy tails
            exprs = [
                pl.col(col).log1p().alias(f'{col}_norm')
                for col in vol_cols
            ]
            df = df.with_columns(exprs)

            stats = {'method': 'log1p'}

        elif self.config.volume_norm == "log1p_zscore":
            # log1p then z-score
            # First pass: apply log1p
            log1p_exprs = [
                pl.col(col).log1p().alias(f'{col}_log1p')
                for col in vol_cols
            ]
            df = df.with_columns(log1p_exprs)

            # Second pass: z-score
            log1p_cols = [f'{col}_log1p' for col in vol_cols]
            means = {col: df[col].mean() for col in log1p_cols}
            stds = {col: df[col].std() for col in log1p_cols}

            zscore_exprs = [
                ((pl.col(col) - means[col]) / stds[col]).alias(col.replace('_log1p', '_norm'))
                for col in log1p_cols
            ]
            df = df.with_columns(zscore_exprs)

            stats = {
                'method': 'log1p_zscore',
                'log1p_means': {k: float(v) for k, v in means.items()},
                'log1p_stds': {k: float(v) for k, v in stds.items()},
            }

        elif self.config.volume_norm == "zscore":
            for col in vol_cols:
                mean_val = df[col].mean()
                std_val = df[col].std()
                df = df.with_columns(
                    ((pl.col(col) - mean_val) / std_val).alias(f'{col}_norm')
                )

            stats = {'method': 'zscore'}

        else:
            raise ValueError(f"Unknown volume normalization: {self.config.volume_norm}")

        return df, stats

    def _construct_features(self, df: pl.DataFrame) -> np.ndarray:
        """
        Construct feature vector from normalized columns.

        Feature order: [Ask_Price_1..N, Ask_Vol_1..N, Bid_Price_1..N, Bid_Vol_1..N]
        """
        logger.info("Constructing feature vector...")

        n = self.config.num_levels
        feature_cols = []

        # Ask prices (1 to N)
        feature_cols.extend([f'ask_price_{i}_norm' for i in range(1, n + 1)])
        # Ask volumes
        feature_cols.extend([f'ask_vol_{i}_norm' for i in range(1, n + 1)])
        # Bid prices
        feature_cols.extend([f'bid_price_{i}_norm' for i in range(1, n + 1)])
        # Bid volumes
        feature_cols.extend([f'bid_vol_{i}_norm' for i in range(1, n + 1)])

        # Verify columns exist
        missing = [c for c in feature_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing normalized columns: {missing[:5]}")

        # Extract as numpy array (Polars → numpy is very fast)
        features = df.select(feature_cols).to_numpy().astype(np.float32)

        logger.info(f"Feature shape: {features.shape}")
        return features

    def _handle_invalid_values(self, features: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Handle NaN and Inf values."""
        nan_count = np.isnan(features).sum()
        inf_count = np.isinf(features).sum()
        total = features.size

        nan_ratio = nan_count / total
        inf_ratio = inf_count / total

        logger.info(f"NaN ratio: {nan_ratio:.4%}")
        logger.info(f"Inf ratio: {inf_ratio:.4%}")

        if nan_ratio > self.config.max_nan_ratio:
            logger.warning(f"High NaN ratio! Consider checking data quality.")

        # Replace NaN with 0 (neutral value after normalization)
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

        stats = {
            'nan_count': int(nan_count),
            'inf_count': int(inf_count),
            'nan_ratio': float(nan_ratio),
            'inf_ratio': float(inf_ratio),
        }

        return features, stats

    def _clip_outliers(self, features: np.ndarray) -> np.ndarray:
        """Clip extreme outliers."""
        std = self.config.outlier_std
        clip_count = (np.abs(features) > std).sum()

        if clip_count > 0:
            logger.info(f"Clipping {clip_count} values beyond {std} std")
            features = np.clip(features, -std, std)

        return features


# =============================================================================
# Sequence Builder
# =============================================================================

class SequenceBuilder:
    """Build sequences for sequence models."""

    def __init__(self, config: ProcessingConfig):
        self.config = config

    def build(self, features: np.ndarray) -> np.ndarray:
        """
        Build sequences using sliding window.

        Input: (N, Feature_Dim)
        Output: (Num_Sequences, Sequence_Length, Feature_Dim)
        """
        seq_len = self.config.sequence_length
        stride = self.config.stride

        n_samples, feat_dim = features.shape
        n_sequences = (n_samples - seq_len) // stride + 1

        if n_sequences <= 0:
            raise ValueError(f"Not enough samples ({n_samples}) for sequence length ({seq_len})")

        logger.info(f"Building {n_sequences:,} sequences...")

        # Use stride tricks for memory-efficient view (when stride=1)
        if stride == 1:
            # Create view without copying
            from numpy.lib.stride_tricks import sliding_window_view
            sequences = sliding_window_view(features, (seq_len, feat_dim))
            sequences = sequences[:, 0, :, :]  # Remove extra dimension
            sequences = np.ascontiguousarray(sequences)
        else:
            # Manual construction for stride > 1
            sequences = np.zeros((n_sequences, seq_len, feat_dim), dtype=np.float32)
            for i in range(n_sequences):
                start = i * stride
                sequences[i] = features[start:start + seq_len]

        logger.info(f"Sequences shape: {sequences.shape}")
        return sequences


# =============================================================================
# Main Pipeline
# =============================================================================

class LOBProcessingPipeline:
    """Main processing pipeline orchestrator."""

    def __init__(self, config: ProcessingConfig):
        self.config = config
        self.loader = LOBDataLoader(config)
        self.processor = LOBFeatureProcessor(config)
        self.sequence_builder = SequenceBuilder(config)

    def run(self, input_path: Union[str, Path]) -> Path:
        """Execute full processing pipeline."""
        input_path = Path(input_path)

        logger.info("=" * 60)
        logger.info("LOB Processing Pipeline")
        logger.info(f"Input: {input_path}")
        logger.info("=" * 60)

        # Step 1: Load data
        logger.info("\n[1/4] Loading data...")
        df = self.loader.load(input_path)
        logger.info(f"Loaded {len(df):,} rows, {len(df.columns)} columns")

        # Step 2: Process features
        logger.info("\n[2/4] Processing features...")
        features, stats = self.processor.process(df)

        # Step 3: Build sequences
        logger.info("\n[3/4] Building sequences...")
        sequences = self.sequence_builder.build(features)

        # Step 4: Save output
        logger.info("\n[4/4] Saving output...")

        # Generate output filename
        stem = input_path.stem.replace('.jsonl', '').replace('.csv', '')
        output_path = self.config.output_dir / f"{stem}_processed.npy"
        stats_path = self.config.output_dir / f"{stem}_stats.json"

        # Save numpy array
        np.save(output_path, sequences)
        logger.info(f"Saved: {output_path}")
        logger.info(f"  Shape: {sequences.shape}")
        logger.info(f"  Size: {sequences.nbytes / 1e9:.2f} GB")

        # Save stats
        stats['output_shape'] = list(sequences.shape)
        stats['input_file'] = str(input_path)
        stats['config'] = {
            'price_norm': self.config.price_norm,
            'volume_norm': self.config.volume_norm,
            'sequence_length': self.config.sequence_length,
            'stride': self.config.stride,
            'num_levels': self.config.num_levels,
        }

        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        logger.info(f"Saved: {stats_path}")

        # Summary
        logger.info("\n" + "=" * 60)
        logger.info("Processing Complete!")
        logger.info(f"  Sequences: {sequences.shape[0]:,}")
        logger.info(f"  Sequence Length: {sequences.shape[1]}")
        logger.info(f"  Feature Dimension: {sequences.shape[2]}")
        logger.info("=" * 60)

        return output_path


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="LOB Data Processing Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a parquet file
  python process_tensor.py ./data/raw/btc_orderbook.parquet

  # Process with custom settings
  python process_tensor.py data.csv --seq-len 200 --stride 10

  # Process WebSocket collected data
  python process_tensor.py ./data/live/BTCUSDT_depth20_*.jsonl.gz
        """
    )

    parser.add_argument('input', type=str, help='Input file path')
    parser.add_argument('--output-dir', type=str, default='./data/processed',
                        help='Output directory')
    parser.add_argument('--levels', type=int, default=20,
                        help='Number of price levels (default: 20)')
    parser.add_argument('--seq-len', type=int, default=100,
                        help='Sequence length (default: 100)')
    parser.add_argument('--stride', type=int, default=1,
                        help='Sliding window stride (default: 1)')
    parser.add_argument('--price-norm', choices=['log_return', 'mid_relative', 'zscore'],
                        default='log_return', help='Price normalization method')
    parser.add_argument('--vol-norm', choices=['log1p', 'log1p_zscore', 'zscore'],
                        default='log1p', help='Volume normalization method')
    parser.add_argument('--threads', type=int, default=8,
                        help='Number of Polars threads (default: 8)')

    args = parser.parse_args()

    config = ProcessingConfig(
        output_dir=Path(args.output_dir),
        num_levels=args.levels,
        sequence_length=args.seq_len,
        stride=args.stride,
        price_norm=args.price_norm,
        volume_norm=args.vol_norm,
        n_threads=args.threads,
    )

    pipeline = LOBProcessingPipeline(config)
    output_path = pipeline.run(args.input)

    print(f"\nOutput saved to: {output_path}")


if __name__ == '__main__':
    main()
