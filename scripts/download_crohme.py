#!/usr/bin/env python3
"""
Download CROHME dataset.

Downloads the CROHME competition data for handwritten math expression
recognition. The dataset contains InkML files with stroke data and
LaTeX labels.

Usage:
    python scripts/download_crohme.py --output_dir data/raw/

Note: If automatic download fails, download manually from:
    - https://www.isical.ac.in/~crohme/
    - https://www.kaggle.com/datasets/rtatman/handwritten-mathematical-expressions
    - https://tc11.cvc.uab.es/datasets/CROHME_2016_1
    
    Place the InkML files in:
        data/raw/CROHME2014_train/
        data/raw/CROHME2014_test/
        data/raw/CROHME2016_test/
        data/raw/CROHME2019_test/
"""

import os
import sys
import argparse
import logging
import zipfile
import tarfile
import shutil
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Known CROHME data sources
# These URLs may change — check the CROHME website for current links.
# The most reliable source is usually Kaggle or the TC11 repository.
CROHME_SOURCES = {
    "kaggle": "https://www.kaggle.com/datasets/rtatman/handwritten-mathematical-expressions",
    "tc11": "https://tc11.cvc.uab.es/datasets/CROHME_2016_1",
    "github": "https://github.com/JianshuZhang/WAP/tree/master/data",
}


def check_existing_data(output_dir: str) -> dict:
    """Check which CROHME splits are already present.
    
    Looks for directories containing .inkml files.
    
    Returns:
        Dict mapping split name to (path, count) tuples.
    """
    found = {}
    output_path = Path(output_dir)
    
    if not output_path.exists():
        return found
    
    for subdir in output_path.rglob("*"):
        if subdir.is_dir():
            inkml_files = list(subdir.glob("*.inkml")) + list(subdir.glob("*.InkML"))
            if inkml_files:
                found[subdir.name] = (str(subdir), len(inkml_files))
    
    return found


def setup_directory_structure(output_dir: str) -> None:
    """Create the expected directory structure."""
    dirs = [
        os.path.join(output_dir, "train"),
        os.path.join(output_dir, "test_2014"),
        os.path.join(output_dir, "test_2016"),
        os.path.join(output_dir, "test_2019"),
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Download CROHME dataset")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/raw/crohme",
        help="Directory to save the dataset",
    )
    args = parser.parse_args()
    
    output_dir = args.output_dir
    
    # Check what's already downloaded
    existing = check_existing_data(output_dir)
    if existing:
        logger.info("Found existing data:")
        for name, (path, count) in existing.items():
            logger.info(f"  {name}: {count} InkML files at {path}")
    
    setup_directory_structure(output_dir)
    
    # Print download instructions
    # Auto-download is fragile (URLs change, auth required), so we
    # guide the user to download manually and place files correctly.
    print("\n" + "=" * 70)
    print("CROHME Dataset Download Instructions")
    print("=" * 70)
    print()
    print("The CROHME dataset requires manual download. Here are your options:")
    print()
    print("Option 1 (Recommended): Kaggle")
    print(f"  URL: {CROHME_SOURCES['kaggle']}")
    print("  1. Download the dataset from Kaggle")
    print(f"  2. Extract InkML files into {output_dir}/")
    print()
    print("Option 2: TC11 Repository")
    print(f"  URL: {CROHME_SOURCES['tc11']}")
    print()
    print("Option 3: WAP GitHub (preprocessed)")
    print(f"  URL: {CROHME_SOURCES['github']}")
    print()
    print("Expected directory structure after download:")
    print(f"  {output_dir}/")
    print(f"  ├── train/              # 2013+2014 train InkML files (~8,836)")
    print(f"  ├── test_2014/          # 2014 test InkML files (~986)")
    print(f"  ├── test_2016/          # 2016 test InkML files (~1,147)")
    print(f"  └── test_2019/          # 2019 test InkML files")
    print()
    print("After placing the files, run:")
    print("  python scripts/cache_dataset.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
