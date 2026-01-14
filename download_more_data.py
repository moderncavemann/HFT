#!/usr/bin/env python3
"""
Background Data Downloader
==========================
Downloads additional LOB datasets from Kaggle for training.
Target: At least 3 months of data.

Run this script in the background while training.
"""

import os
import sys
import time
import logging
from pathlib import Path
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler('./data/download_log.txt'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# Datasets to download (in priority order)
DATASETS = [
    # High-quality LOB datasets
    ("siavashraz/bitcoin-perpetualbtcusdtp-limit-order-book-data", "BTC perpetual LOB"),
    ("qkxuuuu/cryptolob-2025", "CryptoLOB 2025"),
    ("jsadighian/cryptorl", "CryptoRL dataset"),

    # Additional crypto data
    ("mczielinski/bitcoin-historical-data", "BTC historical"),
    ("jorijnsmit/binance-full-history", "Binance full history"),
]


def download_dataset(api, slug: str, dest_dir: Path) -> bool:
    """Download a single dataset."""
    try:
        folder_name = slug.replace('/', '_')
        dest_path = dest_dir / folder_name

        if dest_path.exists() and any(dest_path.iterdir()):
            logger.info(f"Already exists: {slug}")
            return True

        dest_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"Downloading: {slug}")
        api.dataset_download_files(
            slug,
            path=str(dest_path),
            unzip=True,
            quiet=False
        )

        # Log downloaded files
        for f in dest_path.iterdir():
            if f.is_file():
                size_mb = f.stat().st_size / 1e6
                logger.info(f"  Downloaded: {f.name} ({size_mb:.1f} MB)")

        return True

    except Exception as e:
        logger.error(f"Failed to download {slug}: {e}")
        return False


def main():
    logger.info("=" * 60)
    logger.info("Starting Background Data Download")
    logger.info(f"Time: {datetime.now()}")
    logger.info("=" * 60)

    # Setup
    data_dir = Path("./data/kaggle")
    data_dir.mkdir(parents=True, exist_ok=True)

    # Initialize Kaggle API
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        logger.info("Kaggle API authenticated")
    except Exception as e:
        logger.error(f"Kaggle authentication failed: {e}")
        sys.exit(1)

    # Download datasets
    successful = 0
    failed = 0

    for slug, description in DATASETS:
        logger.info(f"\n--- {description} ---")
        if download_dataset(api, slug, data_dir):
            successful += 1
        else:
            failed += 1

        # Small delay between downloads
        time.sleep(2)

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("Download Complete!")
    logger.info(f"  Successful: {successful}")
    logger.info(f"  Failed:     {failed}")
    logger.info("=" * 60)

    # List all downloaded data
    logger.info("\nAll downloaded data:")
    total_size = 0
    for folder in data_dir.iterdir():
        if folder.is_dir():
            folder_size = sum(f.stat().st_size for f in folder.rglob('*') if f.is_file())
            total_size += folder_size
            logger.info(f"  {folder.name}: {folder_size/1e9:.2f} GB")

    logger.info(f"\nTotal data size: {total_size/1e9:.2f} GB")


if __name__ == '__main__':
    main()
