#!/usr/bin/env python3
"""
Cache parsed CROHME data as .pkl files.

Parses all InkML files once and saves them as a single .pkl per split.
On Colab, copy the .pkl to /content at session start for fast I/O
instead of reading thousands of InkML files from Drive each epoch.

Usage:
    python scripts/cache_dataset.py --data_dir data/raw/crohme --output_dir data/cached
    
Output:
    data/cached/train.pkl
    data/cached/test_2014.pkl
    data/cached/test_2016.pkl
    data/cached/test_2019.pkl
    data/cached/vocab.json
"""

import os
import sys
import pickle
import argparse
import logging
import random

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.inkml_parser import parse_directory, get_stroke_stats
from data.normalize_latex import normalize_latex
from data.vocab import Vocabulary

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Cache CROHME dataset")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/raw/crohme",
        help="Root directory containing CROHME InkML files",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/cached",
        help="Directory to save cached .pkl and vocab files",
    )
    parser.add_argument(
        "--val_frac",
        type=float,
        default=0.05,
        help="Fraction of training data to hold out as validation (~5%%)",
    )
    parser.add_argument(
        "--min_freq",
        type=int,
        default=1,
        help="Minimum token frequency for vocabulary",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for train/val split",
    )
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Define splits and their directories
    splits = {
        "train": os.path.join(args.data_dir, "train"),
        "test_2014": os.path.join(args.data_dir, "test_2014"),
        "test_2016": os.path.join(args.data_dir, "test_2016"),
        "test_2019": os.path.join(args.data_dir, "test_2019"),
    }
    
    parsed = {}
    for split_name, split_dir in splits.items():
        if not os.path.isdir(split_dir):
            logger.warning(
                f"Directory not found: {split_dir} — skipping {split_name}"
            )
            continue
        
        logger.info(f"Parsing {split_name} from {split_dir}...")
        samples = parse_directory(split_dir)
        
        if samples:
            stats = get_stroke_stats(samples)
            logger.info(f"  {split_name}: {stats}")
            parsed[split_name] = samples
        else:
            logger.warning(f"  No samples parsed from {split_dir}")
    
    if "train" not in parsed:
        logger.error("No training data found! Check your data_dir.")
        sys.exit(1)
    
    # Split training data into train + val
    random.seed(args.seed)
    train_samples = parsed["train"]
    random.shuffle(train_samples)
    
    n_val = max(1, int(len(train_samples) * args.val_frac))
    val_samples = train_samples[:n_val]
    train_samples = train_samples[n_val:]
    
    logger.info(
        f"Train/val split: {len(train_samples)} train, {len(val_samples)} val "
        f"(val_frac={args.val_frac})"
    )
    
    # Build vocabulary from training data only
    train_labels = [s["label"] for s in train_samples]
    vocab = Vocabulary.build_from_labels(
        train_labels, min_freq=args.min_freq
    )
    logger.info(f"Vocabulary: {vocab}")
    
    # Save cached data
    for name, samples in [
        ("train", train_samples),
        ("val", val_samples),
    ]:
        path = os.path.join(args.output_dir, f"{name}.pkl")
        with open(path, "wb") as f:
            pickle.dump(samples, f)
        logger.info(f"Saved {len(samples)} samples to {path}")
    
    for split_name in ["test_2014", "test_2016", "test_2019"]:
        if split_name in parsed:
            path = os.path.join(args.output_dir, f"{split_name}.pkl")
            with open(path, "wb") as f:
                pickle.dump(parsed[split_name], f)
            logger.info(f"Saved {len(parsed[split_name])} samples to {path}")
    
    # Save vocabulary
    vocab_path = os.path.join(args.output_dir, "vocab.json")
    vocab.save(vocab_path)
    
    # Print summary
    print("\n" + "=" * 50)
    print("Cache Summary")
    print("=" * 50)
    print(f"  Train:     {len(train_samples)} samples")
    print(f"  Val:       {len(val_samples)} samples")
    for split_name in ["test_2014", "test_2016", "test_2019"]:
        if split_name in parsed:
            print(f"  {split_name}: {len(parsed[split_name])} samples")
    print(f"  Vocab:     {vocab.size} tokens")
    print(f"  Output:    {args.output_dir}")
    print("=" * 50)


if __name__ == "__main__":
    main()
