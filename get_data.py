#!/usr/bin/env python3
"""
Data Acquisition Script for LOB Data
=====================================
Two strategies:
1. Primary: Download pre-processed LOB snapshots from Kaggle
2. Fallback: Live WebSocket collection from Binance Futures

Author: HFT World Model Project (KDD 2026)
"""

import os
import sys
import json
import time
import asyncio
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field
import gzip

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
class DataConfig:
    """Configuration for data acquisition."""

    # Paths
    raw_data_dir: Path = field(default_factory=lambda: Path("./data/raw"))
    kaggle_data_dir: Path = field(default_factory=lambda: Path("./data/kaggle"))
    live_data_dir: Path = field(default_factory=lambda: Path("./data/live"))

    # Symbol settings
    symbol: str = "BTCUSDT"

    # WebSocket settings
    ws_snapshot_interval_ms: int = 100  # 100ms between snapshots
    ws_collection_hours: float = 24.0   # Hours to collect

    def __post_init__(self):
        self.raw_data_dir = Path(self.raw_data_dir)
        self.kaggle_data_dir = Path(self.kaggle_data_dir)
        self.live_data_dir = Path(self.live_data_dir)

        for d in [self.raw_data_dir, self.kaggle_data_dir, self.live_data_dir]:
            d.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Strategy 1: Kaggle Dataset Download
# =============================================================================

class KaggleDownloader:
    """Download LOB datasets from Kaggle."""

    # Known high-quality LOB datasets on Kaggle
    RECOMMENDED_DATASETS = [
        # Format: (dataset_slug, description, priority)
        ("jmmonteiro/btc-orderbook-data", "BTC Order Book - High quality snapshots", 1),
        ("martingmayer/binance-btcusdt-orderbook", "Binance BTCUSDT Order Book", 2),
        ("tencars/392-crypto-currency-pairs-at-minute-resolution", "Crypto pairs minute data", 3),
    ]

    def __init__(self, config: DataConfig):
        self.config = config
        self._kaggle_api = None

    @property
    def kaggle_api(self):
        """Lazy load Kaggle API."""
        if self._kaggle_api is None:
            try:
                from kaggle.api.kaggle_api_extended import KaggleApi
                api = KaggleApi()
                api.authenticate()
                self._kaggle_api = api
                logger.info("Kaggle API authenticated successfully")
            except Exception as e:
                logger.error(f"Kaggle API authentication failed: {e}")
                logger.info("Setup instructions:")
                logger.info("  1. Go to kaggle.com → Account → Create API Token")
                logger.info("  2. mv ~/Downloads/kaggle.json ~/.kaggle/")
                logger.info("  3. chmod 600 ~/.kaggle/kaggle.json")
                raise
        return self._kaggle_api

    def search_datasets(self, query: str = "bitcoin order book", max_results: int = 10) -> List[Dict]:
        """Search Kaggle for relevant datasets."""
        logger.info(f"Searching Kaggle for: '{query}'")

        try:
            datasets = self.kaggle_api.dataset_list(search=query, file_type="csv")

            results = []
            for ds in datasets[:max_results]:
                results.append({
                    'ref': ds.ref,
                    'title': ds.title,
                    'size': ds.size,
                    'downloads': ds.downloadCount,
                    'votes': ds.voteCount,
                    'last_updated': str(ds.lastUpdated),
                })

            logger.info(f"Found {len(results)} datasets")
            return results

        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []

    def download_dataset(self, dataset_slug: str, unzip: bool = True) -> Path:
        """Download a specific dataset."""
        logger.info(f"Downloading dataset: {dataset_slug}")

        dest_path = self.config.kaggle_data_dir / dataset_slug.replace('/', '_')
        dest_path.mkdir(parents=True, exist_ok=True)

        try:
            self.kaggle_api.dataset_download_files(
                dataset_slug,
                path=str(dest_path),
                unzip=unzip,
                quiet=False
            )
            logger.info(f"Downloaded to: {dest_path}")
            return dest_path

        except Exception as e:
            logger.error(f"Download failed: {e}")
            raise

    def download_recommended(self) -> Optional[Path]:
        """Try downloading from recommended datasets in priority order."""
        for slug, desc, priority in self.RECOMMENDED_DATASETS:
            logger.info(f"Trying: {slug} ({desc})")
            try:
                return self.download_dataset(slug)
            except Exception as e:
                logger.warning(f"Failed: {e}")
                continue

        logger.error("All recommended datasets failed!")
        return None

    def list_downloaded_files(self) -> List[Path]:
        """List all downloaded data files."""
        files = []
        for ext in ['*.csv', '*.parquet', '*.csv.gz', '*.json', '*.json.gz']:
            files.extend(self.config.kaggle_data_dir.rglob(ext))
        return sorted(files)


# =============================================================================
# Strategy 2: Live WebSocket Collection
# =============================================================================

class BinanceLiveCollector:
    """Collect live LOB snapshots via Binance Futures WebSocket."""

    WS_BASE_URL = "wss://fstream.binance.com/ws"

    def __init__(self, config: DataConfig):
        self.config = config
        self.running = False
        self.snapshots = []
        self.snapshot_count = 0

    def _get_output_path(self) -> Path:
        """Generate output file path with timestamp."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        return self.config.live_data_dir / f"{self.config.symbol}_depth20_{ts}.jsonl.gz"

    async def _handle_message(self, ws, output_file):
        """Handle incoming WebSocket messages."""
        import websockets

        async for message in ws:
            try:
                data = json.loads(message)

                # Add local timestamp
                data['local_ts'] = int(time.time() * 1000)

                # Write to compressed file
                line = json.dumps(data) + '\n'
                output_file.write(line.encode('utf-8'))

                self.snapshot_count += 1

                if self.snapshot_count % 1000 == 0:
                    logger.info(f"Collected {self.snapshot_count:,} snapshots")

            except Exception as e:
                logger.error(f"Message handling error: {e}")

    async def collect_depth_stream(self, duration_hours: float = None) -> Path:
        """
        Collect depth20 snapshots from Binance Futures WebSocket.

        The stream provides full order book snapshots at 100ms intervals.
        """
        import websockets

        if duration_hours is None:
            duration_hours = self.config.ws_collection_hours

        # depth20@100ms stream
        stream = f"{self.config.symbol.lower()}@depth20@100ms"
        ws_url = f"{self.WS_BASE_URL}/{stream}"

        output_path = self._get_output_path()

        logger.info(f"Starting WebSocket collection")
        logger.info(f"  Stream: {stream}")
        logger.info(f"  Duration: {duration_hours} hours")
        logger.info(f"  Output: {output_path}")
        logger.info(f"  Expected snapshots: ~{int(duration_hours * 3600 * 10):,} (10/sec)")

        self.running = True
        self.snapshot_count = 0

        start_time = time.time()
        end_time = start_time + (duration_hours * 3600)

        try:
            with gzip.open(output_path, 'wb') as f:
                async with websockets.connect(ws_url, ping_interval=30) as ws:
                    logger.info("WebSocket connected!")

                    while self.running and time.time() < end_time:
                        try:
                            message = await asyncio.wait_for(ws.recv(), timeout=5.0)
                            data = json.loads(message)
                            data['local_ts'] = int(time.time() * 1000)

                            line = json.dumps(data) + '\n'
                            f.write(line.encode('utf-8'))

                            self.snapshot_count += 1

                            if self.snapshot_count % 10000 == 0:
                                elapsed = (time.time() - start_time) / 3600
                                remaining = duration_hours - elapsed
                                logger.info(
                                    f"Progress: {self.snapshot_count:,} snapshots | "
                                    f"{elapsed:.2f}h elapsed | {remaining:.2f}h remaining"
                                )

                        except asyncio.TimeoutError:
                            continue

        except Exception as e:
            logger.error(f"Collection error: {e}")
            raise

        finally:
            self.running = False

        elapsed = time.time() - start_time
        rate = self.snapshot_count / elapsed if elapsed > 0 else 0

        logger.info(f"Collection complete!")
        logger.info(f"  Total snapshots: {self.snapshot_count:,}")
        logger.info(f"  Duration: {elapsed/3600:.2f} hours")
        logger.info(f"  Rate: {rate:.1f} snapshots/sec")
        logger.info(f"  File: {output_path}")
        logger.info(f"  Size: {output_path.stat().st_size / 1e6:.1f} MB")

        return output_path

    def collect_sync(self, duration_hours: float = None) -> Path:
        """Synchronous wrapper for collection."""
        return asyncio.run(self.collect_depth_stream(duration_hours))


# =============================================================================
# Alternative: REST API Snapshot Collection
# =============================================================================

class BinanceRESTCollector:
    """Collect LOB snapshots via REST API (lower frequency but simpler)."""

    def __init__(self, config: DataConfig):
        self.config = config

    def collect_snapshots(
        self,
        interval_seconds: float = 1.0,
        duration_hours: float = 1.0,
        limit: int = 20
    ) -> Path:
        """
        Collect order book snapshots via REST API.

        Args:
            interval_seconds: Time between snapshots (min 0.1 for rate limits)
            duration_hours: How long to collect
            limit: Order book depth (5, 10, 20, 50, 100, 500, 1000)
        """
        from binance.um_futures import UMFutures
        import pandas as pd

        client = UMFutures()

        output_path = self.config.live_data_dir / (
            f"{self.config.symbol}_depth{limit}_rest_"
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.parquet"
        )

        logger.info(f"Starting REST collection")
        logger.info(f"  Interval: {interval_seconds}s")
        logger.info(f"  Duration: {duration_hours}h")
        logger.info(f"  Output: {output_path}")

        start_time = time.time()
        end_time = start_time + (duration_hours * 3600)

        records = []
        count = 0

        try:
            from tqdm import tqdm
            total_expected = int(duration_hours * 3600 / interval_seconds)
            pbar = tqdm(total=total_expected, desc="Collecting")
        except ImportError:
            pbar = None

        while time.time() < end_time:
            try:
                # Get order book snapshot
                ob = client.depth(symbol=self.config.symbol, limit=limit)

                record = {
                    'timestamp': int(time.time() * 1000),
                    'lastUpdateId': ob.get('lastUpdateId'),
                    'E': ob.get('E'),  # Event time
                    'T': ob.get('T'),  # Transaction time
                }

                # Flatten bids and asks
                for i, (price, qty) in enumerate(ob.get('bids', [])[:limit]):
                    record[f'bid_price_{i+1}'] = float(price)
                    record[f'bid_vol_{i+1}'] = float(qty)

                for i, (price, qty) in enumerate(ob.get('asks', [])[:limit]):
                    record[f'ask_price_{i+1}'] = float(price)
                    record[f'ask_vol_{i+1}'] = float(qty)

                records.append(record)
                count += 1

                if pbar:
                    pbar.update(1)

                if count % 100 == 0 and not pbar:
                    logger.info(f"Collected {count} snapshots")

                time.sleep(interval_seconds)

            except Exception as e:
                logger.warning(f"Snapshot error: {e}")
                time.sleep(1)

        if pbar:
            pbar.close()

        # Save to parquet
        df = pd.DataFrame(records)
        df.to_parquet(output_path, index=False)

        logger.info(f"Collection complete!")
        logger.info(f"  Total: {len(records):,} snapshots")
        logger.info(f"  File: {output_path}")

        return output_path


# =============================================================================
# Data Discovery Utilities
# =============================================================================

def discover_kaggle_datasets():
    """Interactive dataset discovery."""
    config = DataConfig()
    downloader = KaggleDownloader(config)

    print("\n" + "=" * 60)
    print("Kaggle Dataset Discovery")
    print("=" * 60)

    # Search variations
    queries = [
        "bitcoin order book",
        "btc lob",
        "crypto orderbook binance",
        "limit order book btc",
    ]

    all_results = {}

    for query in queries:
        print(f"\nSearching: '{query}'")
        results = downloader.search_datasets(query, max_results=5)

        for r in results:
            if r['ref'] not in all_results:
                all_results[r['ref']] = r

    print("\n" + "=" * 60)
    print(f"Found {len(all_results)} unique datasets:")
    print("=" * 60)

    for i, (ref, info) in enumerate(sorted(
        all_results.items(),
        key=lambda x: x[1].get('downloads', 0),
        reverse=True
    )[:15]):
        print(f"\n[{i+1}] {ref}")
        print(f"    Title: {info['title']}")
        print(f"    Size: {info['size']}")
        print(f"    Downloads: {info.get('downloads', 'N/A')}")


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="LOB Data Acquisition Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Discover available Kaggle datasets
  python get_data.py discover

  # Download a specific Kaggle dataset
  python get_data.py kaggle --dataset "jmmonteiro/btc-orderbook-data"

  # Collect live data via WebSocket (24 hours)
  python get_data.py live --hours 24

  # Collect via REST API (simpler, lower frequency)
  python get_data.py rest --hours 1 --interval 1.0
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Command to run')

    # Discover command
    discover_parser = subparsers.add_parser('discover', help='Discover Kaggle datasets')

    # Kaggle download command
    kaggle_parser = subparsers.add_parser('kaggle', help='Download from Kaggle')
    kaggle_parser.add_argument('--dataset', type=str, help='Dataset slug (e.g., user/dataset-name)')
    kaggle_parser.add_argument('--recommended', action='store_true', help='Try recommended datasets')

    # Live WebSocket collection
    live_parser = subparsers.add_parser('live', help='Collect live data via WebSocket')
    live_parser.add_argument('--hours', type=float, default=24, help='Hours to collect (default: 24)')
    live_parser.add_argument('--symbol', type=str, default='BTCUSDT', help='Symbol (default: BTCUSDT)')

    # REST API collection
    rest_parser = subparsers.add_parser('rest', help='Collect data via REST API')
    rest_parser.add_argument('--hours', type=float, default=1, help='Hours to collect (default: 1)')
    rest_parser.add_argument('--interval', type=float, default=1.0, help='Seconds between snapshots')
    rest_parser.add_argument('--depth', type=int, default=20, help='Order book depth')

    args = parser.parse_args()

    config = DataConfig()

    if args.command == 'discover':
        discover_kaggle_datasets()

    elif args.command == 'kaggle':
        downloader = KaggleDownloader(config)

        if args.dataset:
            path = downloader.download_dataset(args.dataset)
            print(f"\nDownloaded to: {path}")
            print("\nFiles:")
            for f in downloader.list_downloaded_files():
                print(f"  {f}")

        elif args.recommended:
            path = downloader.download_recommended()
            if path:
                print(f"\nDownloaded to: {path}")

        else:
            # Show available and prompt
            print("\nRecommended datasets:")
            for slug, desc, _ in KaggleDownloader.RECOMMENDED_DATASETS:
                print(f"  {slug}")
                print(f"    {desc}")
            print("\nUse --dataset <slug> to download")

    elif args.command == 'live':
        config.symbol = args.symbol
        collector = BinanceLiveCollector(config)
        output = collector.collect_sync(args.hours)
        print(f"\nData saved to: {output}")

    elif args.command == 'rest':
        collector = BinanceRESTCollector(config)
        output = collector.collect_snapshots(
            interval_seconds=args.interval,
            duration_hours=args.hours,
            limit=args.depth
        )
        print(f"\nData saved to: {output}")

    else:
        parser.print_help()


if __name__ == '__main__':
    main()
