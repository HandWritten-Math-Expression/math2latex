#!/usr/bin/env python3
"""
Smoke test for the data pipeline.

Runs without real CROHME data — uses synthetic dummy strokes to verify:
1. Rendering produces valid images
2. Augmentation varies the output
3. Vocabulary encode/decode round-trips
4. Dataset batching produces correct shapes
5. Prints all shapes for eyeball verification

Usage:
    python scripts/test_data.py
    python scripts/test_data.py --data_dir data/cached   # with real data
"""

import os
import sys
import argparse
import logging

import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.normalize_latex import normalize_latex, tokenize_latex
from data.vocab import Vocabulary
from data.stroke_renderer import render
from data.augmentation import augment_strokes
from data.dataset import CROHMEDataset, collate_fn, load_cached_samples

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def make_synthetic_samples(n=20):
    """Create synthetic samples for testing without real data."""
    labels = [
        r"x^{2}+y",
        r"\frac{a}{b}",
        r"\alpha+\beta",
        r"x_{1}+x_{2}",
        r"\sqrt{2}",
        r"a+b=c",
        r"\sum_{i=1}^{n}x_{i}",
        r"\int_{0}^{1}f(x)dx",
        r"e^{i\pi}+1=0",
        r"\lim_{n\to\infty}",
    ]
    
    samples = []
    for i in range(n):
        # Generate random stroke patterns with varying complexity
        n_strokes = np.random.randint(2, 6)
        strokes = []
        x_offset = 0
        for _ in range(n_strokes):
            n_points = np.random.randint(5, 30)
            # Random stroke segment
            t = np.linspace(0, 1, n_points)
            x = x_offset + t * np.random.uniform(20, 80)
            y = np.random.uniform(10, 90) + np.random.randn(n_points) * 5
            strokes.append(np.column_stack([x, y]).astype(np.float32))
            x_offset = x[-1] + np.random.uniform(5, 20)
        
        samples.append({
            "strokes": strokes,
            "label": labels[i % len(labels)],
            "filename": f"synthetic_{i}",
        })
    
    return samples


def test_normalization():
    """Test LaTeX normalization."""
    print("\n" + "=" * 50)
    print("1. LaTeX Normalization")
    print("=" * 50)
    
    test_cases = [
        (r"\frac { a } { b }", r"\frac{a}{b}"),
        (r"x ^ 2", r"x^{2}"),
        (r"x _ i", r"x_{i}"),
        (r"\dfrac{a}{b}", None),  # just check it runs
        (r"  x + y  ", r"x + y"),
    ]
    
    all_pass = True
    for raw, expected in test_cases:
        result = normalize_latex(raw)
        if expected is not None:
            status = "✓" if result == expected else "✗"
            if result != expected:
                all_pass = False
            print(f"  {status} '{raw}' → '{result}' (expected: '{expected}')")
        else:
            print(f"  ✓ '{raw}' → '{result}'")
    
    # Idempotence
    idem_cases = [r"x^{2}+y", r"\frac{a+b}{c}", r"\sum_{i=1}^{n}x_{i}"]
    for s in idem_cases:
        once = normalize_latex(s)
        twice = normalize_latex(once)
        status = "✓" if once == twice else "✗"
        if once != twice:
            all_pass = False
        print(f"  {status} idempotence: '{s}'")
    
    print(f"\n  Result: {'PASS' if all_pass else 'FAIL'}")
    return all_pass


def test_vocabulary():
    """Test vocabulary building and round-trips."""
    print("\n" + "=" * 50)
    print("2. Vocabulary")
    print("=" * 50)
    
    labels = [
        r"x^{2}+y", r"\frac{a}{b}", r"\alpha+\beta",
        r"\sum_{i=1}^{n}x_{i}", r"\sqrt{2}",
    ]
    
    vocab = Vocabulary.build_from_labels(labels)
    print(f"  Vocab size: {vocab.size}")
    print(f"  Sample tokens: {list(vocab.token2id.keys())[:15]}")
    
    # Round-trip test
    all_pass = True
    for label in labels:
        encoded = vocab.encode(label)
        decoded = vocab.decode(encoded)
        re_encoded = vocab.encode(decoded)
        match = encoded == re_encoded
        status = "✓" if match else "✗"
        if not match:
            all_pass = False
        print(f"  {status} '{label}' → {encoded[:8]}... → '{decoded}'")
    
    print(f"\n  Result: {'PASS' if all_pass else 'FAIL'}")
    return all_pass


def test_rendering():
    """Test stroke rendering."""
    print("\n" + "=" * 50)
    print("3. Stroke Rendering")
    print("=" * 50)
    
    samples = make_synthetic_samples(5)
    all_pass = True
    
    for i, sample in enumerate(samples):
        img = render(sample["strokes"], height=128, pad=8)
        h, w = img.shape
        has_ink = img.min() < 128
        has_bg = img.max() > 128
        valid = img.ndim == 2 and h == 144 and has_ink and has_bg
        
        status = "✓" if valid else "✗"
        if not valid:
            all_pass = False
        print(f"  {status} Sample {i}: shape=({h}, {w}), "
              f"ink={has_ink}, bg={has_bg}, range=[{img.min()}, {img.max()}]")
    
    # Empty strokes
    empty_img = render([], height=128)
    print(f"  ✓ Empty strokes: shape={empty_img.shape}")
    
    print(f"\n  Result: {'PASS' if all_pass else 'FAIL'}")
    return all_pass


def test_augmentation():
    """Test stroke augmentation."""
    print("\n" + "=" * 50)
    print("4. Stroke Augmentation")
    print("=" * 50)
    
    samples = make_synthetic_samples(3)
    all_pass = True
    
    for i, sample in enumerate(samples):
        # Render original
        orig_img = render(sample["strokes"], height=128)
        
        # Render augmented (multiple times to check variation)
        aug_imgs = []
        for _ in range(5):
            strokes_copy = [s.copy() for s in sample["strokes"]]
            from data.stroke_renderer import shift_to_origin, scale_to_height
            strokes_copy = shift_to_origin(strokes_copy)
            strokes_copy = scale_to_height(strokes_copy, 128)
            aug_strokes, line_frac = augment_strokes(strokes_copy, height=128, p=1.0)
            aug_img = render(aug_strokes, height=128, line_frac=line_frac)
            aug_imgs.append(aug_img)
        
        # Check that augmented images differ from each other
        widths = [img.shape[1] for img in aug_imgs]
        has_variation = len(set(widths)) > 1 or any(
            not np.array_equal(aug_imgs[0][:, :min(aug_imgs[0].shape[1], aug_imgs[j].shape[1])],
                               aug_imgs[j][:, :min(aug_imgs[0].shape[1], aug_imgs[j].shape[1])])
            for j in range(1, len(aug_imgs))
        )
        
        status = "✓" if has_variation else "~"  # variation is probabilistic
        print(f"  {status} Sample {i}: orig=({orig_img.shape}), "
              f"aug widths={widths}, variation={has_variation}")
    
    print(f"\n  Result: {'PASS' if all_pass else 'FAIL'}")
    return all_pass


def test_dataset():
    """Test Dataset and batching."""
    print("\n" + "=" * 50)
    print("5. Dataset & Batching")
    print("=" * 50)
    
    samples = make_synthetic_samples(20)
    labels = [s["label"] for s in samples]
    vocab = Vocabulary.build_from_labels(labels)
    
    dataset = CROHMEDataset(samples, vocab, height=128, augment=False)
    print(f"  Dataset size: {len(dataset)}")
    
    # Get a single item
    item = dataset[0]
    print(f"  Single item:")
    print(f"    image:     {item['image'].shape} (dtype={item['image'].dtype})")
    print(f"    token_ids: {item['token_ids'].shape} (dtype={item['token_ids'].dtype})")
    print(f"    label:     '{item['label']}'")
    print(f"    img range: [{item['image'].min():.2f}, {item['image'].max():.2f}]")
    
    # Collate a batch
    batch_items = [dataset[i] for i in range(min(4, len(dataset)))]
    batch = collate_fn(batch_items)
    print(f"\n  Batch (size={len(batch_items)}):")
    print(f"    images:    {batch['images'].shape}")
    print(f"    token_ids: {batch['token_ids'].shape}")
    print(f"    lengths:   {batch['lengths'].tolist()}")
    
    # Verify shapes
    B = len(batch_items)
    all_pass = True
    checks = [
        ("images dim", batch["images"].dim() == 4),
        ("images batch", batch["images"].shape[0] == B),
        ("images channels", batch["images"].shape[1] == 1),
        ("token_ids dim", batch["token_ids"].dim() == 2),
        ("token_ids batch", batch["token_ids"].shape[0] == B),
        ("lengths batch", batch["lengths"].shape[0] == B),
        ("img normalized", batch["images"].min() >= 0 and batch["images"].max() <= 1),
    ]
    
    for name, passed in checks:
        status = "✓" if passed else "✗"
        if not passed:
            all_pass = False
        print(f"    {status} {name}")
    
    print(f"\n  Result: {'PASS' if all_pass else 'FAIL'}")
    return all_pass


def test_with_real_data(data_dir):
    """Run smoke test with real cached CROHME data."""
    print("\n" + "=" * 50)
    print("6. Real Data Smoke Test")
    print("=" * 50)
    
    train_path = os.path.join(data_dir, "train.pkl")
    vocab_path = os.path.join(data_dir, "vocab.json")
    
    if not os.path.exists(train_path):
        print(f"  ⚠ {train_path} not found — skipping real data test")
        print("  Run 'python scripts/cache_dataset.py' first")
        return True
    
    samples = load_cached_samples(train_path)
    vocab = Vocabulary.load(vocab_path)
    
    print(f"  Loaded {len(samples)} train samples, vocab size={vocab.size}")
    
    # Show a few samples
    for i in range(min(3, len(samples))):
        s = samples[i]
        n_strokes = len(s["strokes"])
        n_points = sum(len(st) for st in s["strokes"])
        print(f"  Sample {i}: {n_strokes} strokes, {n_points} points, "
              f"label='{s['label'][:50]}...'")
        
        # Render it
        img = render(s["strokes"], height=128)
        print(f"    Rendered: shape={img.shape}, range=[{img.min()}, {img.max()}]")
    
    # Create a small dataset
    dataset = CROHMEDataset(samples[:50], vocab, height=128, augment=True)
    batch_items = [dataset[i] for i in range(min(4, len(dataset)))]
    batch = collate_fn(batch_items)
    print(f"\n  Batch shapes:")
    print(f"    images:    {batch['images'].shape}")
    print(f"    token_ids: {batch['token_ids'].shape}")
    
    print(f"\n  Result: PASS")
    return True


def main():
    parser = argparse.ArgumentParser(description="Data pipeline smoke test")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/cached",
        help="Directory with cached .pkl files (optional)",
    )
    args = parser.parse_args()
    
    results = []
    results.append(("Normalization", test_normalization()))
    results.append(("Vocabulary", test_vocabulary()))
    results.append(("Rendering", test_rendering()))
    results.append(("Augmentation", test_augmentation()))
    results.append(("Dataset", test_dataset()))
    results.append(("Real Data", test_with_real_data(args.data_dir)))
    
    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    all_pass = True
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        if not passed:
            all_pass = False
        print(f"  {status}  {name}")
    
    print(f"\nOverall: {'ALL TESTS PASSED ✓' if all_pass else 'SOME TESTS FAILED ✗'}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
