#!/usr/bin/env python3
"""
ETL Pipeline for Binance LOB Data
=================================
Downloads, processes, and normalizes Limit Order Book data from Binance Vision
for training Diffusion-based World Models.

Author: HFT World Model Project
Target: KDD 2026
"""

import os
import sys
import json
import zipfile
import logging
import hashlib
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, Tuple, List, Dict, Any
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from functools import partial
import warnings

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

# Suppress pandas warnings
warnings.filterwarnings('ignore', category=pd.errors.PerformanceWarning)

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
class PipelineConfig:
    """Configuration for the ETL pipeline."""

    # Data source settings
    symbol: str = "BTCUSDT"
    data_type: str = "depth20"  # depth5, depth10, depth20
    market_type: str = "um"  # um = USDT-M Futures, cm = Coin-M Futures

    # Date range (inclusive)
    start_date: str = "2024-11-01"
    end_date: str = "2024-11-30"

    # Paths
    raw_data_dir: Path = field(default_factory=lambda: Path("./data/raw"))
    processed_data_dir: Path = field(default_factory=lambda: Path("./data/processed"))

    # Processing settings
    sequence_length: int = 100  # Sequence length for the model
    stride: int = 1  # Stride for sliding window
    num_levels: int = 20  # Number of price levels (from depth20)

    # Normalization settings
    price_norm_method: str = "log_return"  # "log_return" or "zscore_mid"
    volume_norm_method: str = "log1p"  # "log1p" or "zscore"

    # Performance settings
    num_workers: int = 8  # For parallel processing on M3 Ultra
    chunk_size: int = 100_000  # Rows per chunk for memory efficiency

    # Output settings
    output_format: str = "both"  # "npy", "parquet", or "both"

    def __post_init__(self):
        self.raw_data_dir = Path(self.raw_data_dir)
        self.processed_data_dir = Path(self.processed_data_dir)
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Binance Data Downloader
# =============================================================================

class BinanceDataDownloader:
    """Downloads LOB data from Binance Vision."""

    BASE_URL = "https://data.binance.vision/data/futures"

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Macintosh; Apple Silicon) HFT-Research/1.0'
        })

    def _build_url(self, year: int, month: int) -> str:
        """Build the download URL for a specific month."""
        # Format: https://data.binance.vision/data/futures/um/monthly/orderBookSnapshot/BTCUSDT/BTCUSDT-depth20-2024-11.zip
        month_str = f"{year}-{month:02d}"
        filename = f"{self.config.symbol}-{self.config.data_type}-{month_str}.zip"

        url = (
            f"{self.BASE_URL}/{self.config.market_type}/monthly/"
            f"orderBookSnapshot/{self.config.symbol}/{filename}"
        )
        return url

    def _get_months_in_range(self) -> List[Tuple[int, int]]:
        """Get list of (year, month) tuples in the date range."""
        start = datetime.strptime(self.config.start_date, "%Y-%m-%d")
        end = datetime.strptime(self.config.end_date, "%Y-%m-%d")

        months = []
        current = start.replace(day=1)
        while current <= end:
            months.append((current.year, current.month))
            # Move to next month
            if current.month == 12:
                current = current.replace(year=current.year + 1, month=1)
            else:
                current = current.replace(month=current.month + 1)

        return months

    def download_file(self, url: str, dest_path: Path) -> bool:
        """Download a file with progress bar and checksum verification."""
        try:
            # First, check if file exists and get checksum
            checksum_url = url + ".CHECKSUM"
            expected_checksum = None
            try:
                checksum_resp = self.session.get(checksum_url, timeout=10)
                if checksum_resp.status_code == 200:
                    # Format: "sha256_hash  filename"
                    expected_checksum = checksum_resp.text.strip().split()[0]
            except Exception:
                pass

            # Check if already downloaded
            if dest_path.exists() and expected_checksum:
                with open(dest_path, 'rb') as f:
                    file_hash = hashlib.sha256(f.read()).hexdigest()
                if file_hash == expected_checksum:
                    logger.info(f"File already exists and verified: {dest_path.name}")
                    return True

            # Download with progress
            response = self.session.get(url, stream=True, timeout=30)
            response.raise_for_status()

            total_size = int(response.headers.get('content-length', 0))

            with open(dest_path, 'wb') as f:
                with tqdm(
                    total=total_size,
                    unit='B',
                    unit_scale=True,
                    desc=dest_path.name,
                    leave=False
                ) as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                        pbar.update(len(chunk))

            # Verify checksum
            if expected_checksum:
                with open(dest_path, 'rb') as f:
                    file_hash = hashlib.sha256(f.read()).hexdigest()
                if file_hash != expected_checksum:
                    logger.error(f"Checksum mismatch for {dest_path.name}")
                    dest_path.unlink()
                    return False

            logger.info(f"Downloaded: {dest_path.name}")
            return True

        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 404:
                logger.warning(f"File not found: {url}")
            else:
                logger.error(f"HTTP error downloading {url}: {e}")
            return False
        except Exception as e:
            logger.error(f"Error downloading {url}: {e}")
            return False

    def download_all(self) -> List[Path]:
        """Download all files in the date range."""
        months = self._get_months_in_range()
        downloaded_files = []

        logger.info(f"Downloading {len(months)} month(s) of data...")

        for year, month in tqdm(months, desc="Downloading"):
            url = self._build_url(year, month)
            filename = url.split('/')[-1]
            dest_path = self.config.raw_data_dir / filename

            if self.download_file(url, dest_path):
                downloaded_files.append(dest_path)

        logger.info(f"Downloaded {len(downloaded_files)} file(s)")
        return downloaded_files


# =============================================================================
# Data Parser
# =============================================================================

class LOBDataParser:
    """Parses and extracts LOB data from Binance zip files."""

    def __init__(self, config: PipelineConfig):
        self.config = config

    def extract_and_parse(self, zip_path: Path) -> pd.DataFrame:
        """Extract zip and parse the CSV data."""
        logger.info(f"Parsing: {zip_path.name}")

        with zipfile.ZipFile(zip_path, 'r') as zf:
            # Get the CSV filename inside the zip
            csv_files = [f for f in zf.namelist() if f.endswith('.csv')]
            if not csv_files:
                raise ValueError(f"No CSV file found in {zip_path}")

            csv_filename = csv_files[0]

            # Read CSV in chunks for memory efficiency
            chunks = []
            with zf.open(csv_filename) as f:
                # Binance depth CSV format:
                # timestamp, bid_price_1, bid_qty_1, ..., ask_price_1, ask_qty_1, ...
                # Or JSON format - need to check

                # First, read a small sample to determine format
                sample = f.read(1024).decode('utf-8')
                f.seek(0)

                if sample.strip().startswith('{') or sample.strip().startswith('['):
                    # JSON format (JSONL - one JSON per line)
                    df = self._parse_jsonl(f)
                else:
                    # CSV format
                    df = self._parse_csv(f)

            return df

    def _parse_csv(self, file_handle) -> pd.DataFrame:
        """Parse CSV format LOB data."""
        # Read the entire content
        import io
        content = file_handle.read().decode('utf-8')

        # Binance orderbook snapshot CSV columns vary by depth
        # For depth20: timestamp, then 20 bid prices, 20 bid qtys, 20 ask prices, 20 ask qtys
        # Or: symbol, timestamp, first_update_id, last_update_id, then bids and asks

        df = pd.read_csv(io.StringIO(content))

        # Check if we need to reshape
        if 'bids' in df.columns or 'asks' in df.columns:
            # Need to parse nested JSON in columns
            df = self._parse_nested_orderbook(df)

        return df

    def _parse_jsonl(self, file_handle) -> pd.DataFrame:
        """Parse JSONL (JSON Lines) format LOB data."""
        import io

        records = []
        content = file_handle.read().decode('utf-8')

        for line in content.strip().split('\n'):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                parsed = self._flatten_orderbook_record(record)
                records.append(parsed)
            except json.JSONDecodeError:
                continue

        return pd.DataFrame(records)

    def _flatten_orderbook_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Flatten a single orderbook snapshot record."""
        flat = {
            'timestamp': record.get('T', record.get('timestamp', record.get('t', 0))),
            'symbol': record.get('s', record.get('symbol', self.config.symbol)),
        }

        # Extract bids (buy orders)
        bids = record.get('bids', record.get('b', []))
        for i, (price, qty) in enumerate(bids[:self.config.num_levels]):
            flat[f'bid_price_{i+1}'] = float(price)
            flat[f'bid_vol_{i+1}'] = float(qty)

        # Pad if fewer than num_levels
        for i in range(len(bids), self.config.num_levels):
            flat[f'bid_price_{i+1}'] = 0.0
            flat[f'bid_vol_{i+1}'] = 0.0

        # Extract asks (sell orders)
        asks = record.get('asks', record.get('a', []))
        for i, (price, qty) in enumerate(asks[:self.config.num_levels]):
            flat[f'ask_price_{i+1}'] = float(price)
            flat[f'ask_vol_{i+1}'] = float(qty)

        # Pad if fewer than num_levels
        for i in range(len(asks), self.config.num_levels):
            flat[f'ask_price_{i+1}'] = 0.0
            flat[f'ask_vol_{i+1}'] = 0.0

        return flat

    def _parse_nested_orderbook(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parse DataFrame with nested JSON in bids/asks columns."""
        records = []

        for _, row in df.iterrows():
            record = {
                'timestamp': row.get('timestamp', row.get('T', 0)),
                'bids': json.loads(row['bids']) if isinstance(row['bids'], str) else row['bids'],
                'asks': json.loads(row['asks']) if isinstance(row['asks'], str) else row['asks'],
            }
            flat = self._flatten_orderbook_record(record)
            records.append(flat)

        return pd.DataFrame(records)


# =============================================================================
# Feature Engineering & Normalization
# =============================================================================

class LOBFeatureEngineer:
    """Feature engineering and normalization for LOB data."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.stats: Dict[str, Any] = {}  # Store normalization statistics

    def compute_mid_price(self, df: pd.DataFrame) -> pd.Series:
        """Compute mid-price from best bid and ask."""
        return (df['bid_price_1'] + df['ask_price_1']) / 2

    def normalize_prices(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """Normalize price columns."""
        price_cols = [c for c in df.columns if 'price' in c]

        if self.config.price_norm_method == "log_return":
            # Log returns: ln(p_t / p_t-1)
            # First, compute relative to mid-price at each timestamp
            mid_price = self.compute_mid_price(df)

            normalized = pd.DataFrame(index=df.index)

            for col in price_cols:
                # Express as percentage distance from mid-price
                # This makes the feature stationary and bounded
                normalized[col] = (df[col] - mid_price) / mid_price

            # Store statistics
            stats = {
                'method': 'log_return',
                'mid_price_mean': mid_price.mean(),
                'mid_price_std': mid_price.std(),
            }

        elif self.config.price_norm_method == "zscore_mid":
            # Z-score relative to mid-price
            mid_price = self.compute_mid_price(df)
            mid_mean = mid_price.mean()
            mid_std = mid_price.std()

            normalized = pd.DataFrame(index=df.index)

            for col in price_cols:
                normalized[col] = (df[col] - mid_mean) / mid_std

            stats = {
                'method': 'zscore_mid',
                'mid_mean': mid_mean,
                'mid_std': mid_std,
            }

        else:
            raise ValueError(f"Unknown price normalization method: {self.config.price_norm_method}")

        return normalized, stats

    def normalize_volumes(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """Normalize volume columns."""
        vol_cols = [c for c in df.columns if 'vol' in c]

        if self.config.volume_norm_method == "log1p":
            # Log(1 + x) transformation
            normalized = df[vol_cols].apply(lambda x: np.log1p(x))

            # Optionally apply z-score after log1p
            vol_mean = normalized.mean()
            vol_std = normalized.std()
            normalized = (normalized - vol_mean) / vol_std

            stats = {
                'method': 'log1p_zscore',
                'log1p_mean': vol_mean.to_dict(),
                'log1p_std': vol_std.to_dict(),
            }

        elif self.config.volume_norm_method == "zscore":
            # Simple z-score
            vol_mean = df[vol_cols].mean()
            vol_std = df[vol_cols].std()
            normalized = (df[vol_cols] - vol_mean) / vol_std

            stats = {
                'method': 'zscore',
                'mean': vol_mean.to_dict(),
                'std': vol_std.to_dict(),
            }

        else:
            raise ValueError(f"Unknown volume normalization method: {self.config.volume_norm_method}")

        return normalized, stats

    def construct_state_vector(self, df: pd.DataFrame) -> np.ndarray:
        """
        Construct the state vector for the diffusion model.

        Output shape: (num_samples, feature_dim)
        Feature order: [Ask_Price_1..20, Ask_Vol_1..20, Bid_Price_1..20, Bid_Vol_1..20]
        """
        n_levels = self.config.num_levels

        # Build column order
        feature_cols = []

        # Ask prices (1 to n_levels)
        feature_cols.extend([f'ask_price_{i}' for i in range(1, n_levels + 1)])
        # Ask volumes
        feature_cols.extend([f'ask_vol_{i}' for i in range(1, n_levels + 1)])
        # Bid prices
        feature_cols.extend([f'bid_price_{i}' for i in range(1, n_levels + 1)])
        # Bid volumes
        feature_cols.extend([f'bid_vol_{i}' for i in range(1, n_levels + 1)])

        # Extract and verify
        missing_cols = [c for c in feature_cols if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing columns: {missing_cols}")

        return df[feature_cols].values

    def process(self, df: pd.DataFrame) -> Tuple[np.ndarray, Dict]:
        """
        Full feature engineering pipeline.

        Returns:
            - state_vectors: np.ndarray of shape (num_samples, feature_dim)
            - stats: dict with normalization statistics for inverse transform
        """
        logger.info("Starting feature engineering...")

        # Store original timestamps for reference
        timestamps = df['timestamp'].values if 'timestamp' in df.columns else None

        # Separate price and volume columns
        price_cols = [c for c in df.columns if 'price' in c]
        vol_cols = [c for c in df.columns if 'vol' in c]

        # Normalize prices
        logger.info(f"Normalizing prices using {self.config.price_norm_method}...")
        price_df = df[price_cols].copy()
        norm_prices, price_stats = self.normalize_prices(df)

        # Normalize volumes
        logger.info(f"Normalizing volumes using {self.config.volume_norm_method}...")
        vol_df = df[vol_cols].copy()
        norm_volumes, vol_stats = self.normalize_volumes(df)

        # Combine normalized features
        normalized_df = pd.concat([norm_prices, norm_volumes], axis=1)

        # Handle any NaN/Inf values
        normalized_df = normalized_df.replace([np.inf, -np.inf], np.nan)
        normalized_df = normalized_df.fillna(0)

        # Construct state vector
        state_vectors = self.construct_state_vector(normalized_df)

        # Compile statistics
        stats = {
            'price_normalization': price_stats,
            'volume_normalization': vol_stats,
            'feature_dim': state_vectors.shape[1],
            'num_levels': self.config.num_levels,
            'feature_order': [
                'ask_price_1..20', 'ask_vol_1..20',
                'bid_price_1..20', 'bid_vol_1..20'
            ],
            'timestamps_start': timestamps[0] if timestamps is not None else None,
            'timestamps_end': timestamps[-1] if timestamps is not None else None,
        }

        logger.info(f"Feature engineering complete. Shape: {state_vectors.shape}")

        return state_vectors, stats


# =============================================================================
# Sequence Builder
# =============================================================================

class SequenceBuilder:
    """Builds sequences for training sequence models."""

    def __init__(self, config: PipelineConfig):
        self.config = config

    def build_sequences(self, data: np.ndarray) -> np.ndarray:
        """
        Build sequences using sliding window.

        Input: (num_samples, feature_dim)
        Output: (num_sequences, sequence_length, feature_dim)
        """
        seq_len = self.config.sequence_length
        stride = self.config.stride

        num_samples, feature_dim = data.shape
        num_sequences = (num_samples - seq_len) // stride + 1

        if num_sequences <= 0:
            raise ValueError(
                f"Not enough samples ({num_samples}) for sequence length ({seq_len})"
            )

        logger.info(f"Building {num_sequences:,} sequences (len={seq_len}, stride={stride})...")

        # Pre-allocate output array
        sequences = np.zeros((num_sequences, seq_len, feature_dim), dtype=np.float32)

        # Build sequences with progress bar
        for i in tqdm(range(num_sequences), desc="Building sequences", leave=False):
            start_idx = i * stride
            end_idx = start_idx + seq_len
            sequences[i] = data[start_idx:end_idx]

        logger.info(f"Sequences built. Shape: {sequences.shape}")
        return sequences


# =============================================================================
# Main Pipeline
# =============================================================================

class ETLPipeline:
    """Main ETL pipeline orchestrator."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.downloader = BinanceDataDownloader(config)
        self.parser = LOBDataParser(config)
        self.feature_engineer = LOBFeatureEngineer(config)
        self.sequence_builder = SequenceBuilder(config)

    def run(self) -> Path:
        """Execute the full ETL pipeline."""
        logger.info("=" * 60)
        logger.info("Starting ETL Pipeline")
        logger.info(f"Symbol: {self.config.symbol}")
        logger.info(f"Date Range: {self.config.start_date} to {self.config.end_date}")
        logger.info(f"Data Type: {self.config.data_type}")
        logger.info("=" * 60)

        # Step 1: Download
        logger.info("\n[Step 1/4] Downloading data...")
        zip_files = self.downloader.download_all()

        if not zip_files:
            raise RuntimeError("No data files downloaded!")

        # Step 2: Parse
        logger.info("\n[Step 2/4] Parsing data...")
        all_dfs = []

        for zip_file in tqdm(zip_files, desc="Parsing files"):
            try:
                df = self.parser.extract_and_parse(zip_file)
                all_dfs.append(df)
            except Exception as e:
                logger.error(f"Error parsing {zip_file}: {e}")
                continue

        if not all_dfs:
            raise RuntimeError("No data parsed successfully!")

        # Concatenate all data
        logger.info("Concatenating data...")
        combined_df = pd.concat(all_dfs, ignore_index=True)

        # Sort by timestamp
        if 'timestamp' in combined_df.columns:
            combined_df = combined_df.sort_values('timestamp').reset_index(drop=True)

        logger.info(f"Total samples: {len(combined_df):,}")

        # Step 3: Feature Engineering
        logger.info("\n[Step 3/4] Feature engineering & normalization...")
        state_vectors, stats = self.feature_engineer.process(combined_df)

        # Step 4: Build Sequences
        logger.info("\n[Step 4/4] Building sequences...")
        sequences = self.sequence_builder.build_sequences(state_vectors)

        # Save outputs
        logger.info("\nSaving outputs...")
        output_base = (
            f"{self.config.symbol}_{self.config.data_type}_"
            f"{self.config.start_date.replace('-', '')}_{self.config.end_date.replace('-', '')}"
        )

        output_paths = []

        if self.config.output_format in ["npy", "both"]:
            npy_path = self.config.processed_data_dir / f"{output_base}.npy"
            np.save(npy_path, sequences)
            output_paths.append(npy_path)
            logger.info(f"Saved: {npy_path}")

        if self.config.output_format in ["parquet", "both"]:
            # For parquet, we need to flatten sequences
            # Save as (num_sequences * seq_len, feature_dim) with sequence_id column
            parquet_path = self.config.processed_data_dir / f"{output_base}.parquet"

            # Create DataFrame with sequence info
            num_seq, seq_len, feat_dim = sequences.shape
            flat_data = sequences.reshape(-1, feat_dim)

            parquet_df = pd.DataFrame(flat_data)
            parquet_df['sequence_id'] = np.repeat(np.arange(num_seq), seq_len)
            parquet_df['timestep'] = np.tile(np.arange(seq_len), num_seq)

            parquet_df.to_parquet(parquet_path, index=False)
            output_paths.append(parquet_path)
            logger.info(f"Saved: {parquet_path}")

        # Save statistics
        stats_path = self.config.processed_data_dir / f"{output_base}_stats.json"
        stats['final_shape'] = list(sequences.shape)
        stats['config'] = {
            'symbol': self.config.symbol,
            'data_type': self.config.data_type,
            'start_date': self.config.start_date,
            'end_date': self.config.end_date,
            'sequence_length': self.config.sequence_length,
            'stride': self.config.stride,
            'num_levels': self.config.num_levels,
            'price_norm_method': self.config.price_norm_method,
            'volume_norm_method': self.config.volume_norm_method,
        }

        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2, default=str)
        logger.info(f"Saved: {stats_path}")

        logger.info("\n" + "=" * 60)
        logger.info("ETL Pipeline Complete!")
        logger.info(f"Output shape: {sequences.shape}")
        logger.info(f"  - Num sequences: {sequences.shape[0]:,}")
        logger.info(f"  - Sequence length: {sequences.shape[1]}")
        logger.info(f"  - Feature dimension: {sequences.shape[2]}")
        logger.info("=" * 60)

        return output_paths[0] if output_paths else None


# =============================================================================
# Validation
# =============================================================================

def validate_output(npy_path: Path) -> None:
    """Validate the processed output file."""
    logger.info("\n" + "=" * 60)
    logger.info("Validating Output")
    logger.info("=" * 60)

    # Load data
    data = np.load(npy_path)

    print(f"\nFile: {npy_path}")
    print(f"Shape: {data.shape}")
    print(f"  - Num sequences: {data.shape[0]:,}")
    print(f"  - Sequence length: {data.shape[1]}")
    print(f"  - Feature dimension: {data.shape[2]}")
    print(f"Dtype: {data.dtype}")
    print(f"Memory: {data.nbytes / 1e9:.2f} GB")

    # Statistics
    print("\n--- Global Statistics ---")
    print(f"Mean: {data.mean():.6f}")
    print(f"Std:  {data.std():.6f}")
    print(f"Min:  {data.min():.6f}")
    print(f"Max:  {data.max():.6f}")

    # Check for anomalies
    print("\n--- Data Quality Checks ---")
    nan_count = np.isnan(data).sum()
    inf_count = np.isinf(data).sum()
    print(f"NaN count: {nan_count}")
    print(f"Inf count: {inf_count}")

    # Feature-wise statistics (first sequence as example)
    print("\n--- Sample Sequence Stats (Sequence 0) ---")
    sample = data[0]  # (seq_len, feature_dim)
    print(f"Shape: {sample.shape}")
    print(f"Mean per timestep range: [{sample.mean(axis=1).min():.4f}, {sample.mean(axis=1).max():.4f}]")

    # Check normalization worked
    # After proper normalization, values should be roughly in [-3, 3] range
    outlier_ratio = (np.abs(data) > 5).sum() / data.size
    print(f"\nOutlier ratio (|x| > 5): {outlier_ratio:.4%}")

    if outlier_ratio > 0.01:
        logger.warning("High outlier ratio detected! Consider checking normalization.")
    else:
        print("Normalization looks good.")

    print("\n" + "=" * 60)
    print("Validation Complete!")
    print("=" * 60)


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    """Main entry point with CLI arguments."""
    import argparse

    parser = argparse.ArgumentParser(
        description="ETL Pipeline for Binance LOB Data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download and process November 2024 data
  python etl_pipeline.py --start-date 2024-11-01 --end-date 2024-11-30

  # Process specific symbol with custom sequence length
  python etl_pipeline.py --symbol ETHUSDT --seq-len 200 --stride 10

  # Validate existing output
  python etl_pipeline.py --validate-only ./data/processed/BTCUSDT_depth20_20241101_20241130.npy
        """
    )

    parser.add_argument('--symbol', default='BTCUSDT', help='Trading symbol (default: BTCUSDT)')
    parser.add_argument('--data-type', default='depth20', choices=['depth5', 'depth10', 'depth20'],
                        help='Order book depth (default: depth20)')
    parser.add_argument('--start-date', default='2024-11-01', help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end-date', default='2024-11-30', help='End date (YYYY-MM-DD)')
    parser.add_argument('--seq-len', type=int, default=100, help='Sequence length (default: 100)')
    parser.add_argument('--stride', type=int, default=1, help='Sliding window stride (default: 1)')
    parser.add_argument('--price-norm', default='log_return', choices=['log_return', 'zscore_mid'],
                        help='Price normalization method (default: log_return)')
    parser.add_argument('--vol-norm', default='log1p', choices=['log1p', 'zscore'],
                        help='Volume normalization method (default: log1p)')
    parser.add_argument('--output-format', default='both', choices=['npy', 'parquet', 'both'],
                        help='Output format (default: both)')
    parser.add_argument('--workers', type=int, default=8, help='Number of workers (default: 8)')
    parser.add_argument('--validate-only', type=str, help='Only validate existing .npy file')

    args = parser.parse_args()

    if args.validate_only:
        validate_output(Path(args.validate_only))
        return

    # Create config
    config = PipelineConfig(
        symbol=args.symbol,
        data_type=args.data_type,
        start_date=args.start_date,
        end_date=args.end_date,
        sequence_length=args.seq_len,
        stride=args.stride,
        price_norm_method=args.price_norm,
        volume_norm_method=args.vol_norm,
        output_format=args.output_format,
        num_workers=args.workers,
    )

    # Run pipeline
    pipeline = ETLPipeline(config)
    output_path = pipeline.run()

    # Validate output
    if output_path and output_path.suffix == '.npy':
        validate_output(output_path)


if __name__ == '__main__':
    main()
