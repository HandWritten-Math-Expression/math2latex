"""
PyTorch Dataset and DataLoader for Math2LaTeX.

Renders images on-the-fly from cached strokes (enables stroke-level
augmentation without storing multiple copies of the data).
Width-bucketed batching groups similarly-sized images together,
minimizing padding waste.
"""

import pickle
import random
import logging
from typing import List, Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler

from data.stroke_renderer import render, shift_to_origin, scale_to_height, rasterize, compute_width
from data.augmentation import augment_strokes
from data.vocab import Vocabulary, PAD_ID

logger = logging.getLogger(__name__)


class CROHMEDataset(Dataset):
    """Dataset that renders stroke data on-the-fly.
    
    Each sample is loaded from the cached .pkl file containing
    pre-parsed strokes and labels. Images are rendered at access time,
    which enables stroke-level augmentation.
    
    Args:
        samples: List of dicts with 'strokes' and 'label' keys.
        vocab: Vocabulary instance for encoding labels.
        height: Render height in pixels.
        line_frac: Line width as fraction of height.
        pad: Image padding in pixels.
        max_seq_len: Maximum output sequence length (longer samples are skipped).
        augment: Whether to apply stroke-level augmentation.
    """
    
    def __init__(
        self,
        samples: List[Dict],
        vocab: Vocabulary,
        height: int = 128,
        line_frac: float = 0.02,
        pad: int = 8,
        max_seq_len: int = 200,
        augment: bool = False,
    ):
        self.vocab = vocab
        self.height = height
        self.line_frac = line_frac
        self.pad = pad
        self.max_seq_len = max_seq_len
        self.augment = augment
        
        # Filter samples by sequence length
        self.samples = []
        n_skipped = 0
        for sample in samples:
            token_ids = vocab.encode(sample["label"])
            if len(token_ids) <= max_seq_len:
                self.samples.append({
                    "strokes": sample["strokes"],
                    "label": sample["label"],
                    "token_ids": token_ids,
                    "filename": sample.get("filename", ""),
                })
            else:
                n_skipped += 1
        
        if n_skipped > 0:
            logger.info(
                f"Skipped {n_skipped} samples exceeding max_seq_len={max_seq_len}"
            )
        logger.info(f"Dataset: {len(self.samples)} samples, augment={augment}")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        strokes = [s.copy() for s in sample["strokes"]]  # don't mutate cached data
        
        # Normalize strokes
        strokes = shift_to_origin(strokes)
        strokes = scale_to_height(strokes, self.height)
        
        # Augment (after height normalization, before rasterization)
        line_frac = self.line_frac
        if self.augment:
            strokes, line_frac = augment_strokes(
                strokes, height=self.height, line_frac=line_frac,
            )
        
        # Rasterize
        width = compute_width(strokes)
        image = rasterize(
            strokes,
            height=self.height,
            width=width,
            line_px=line_frac * self.height,
            pad=self.pad,
        )
        
        # Convert to tensor: (1, H, W), float32, normalized to [0, 1]
        image_tensor = torch.from_numpy(image).float().unsqueeze(0) / 255.0
        
        # Token IDs as tensor
        token_ids = torch.tensor(sample["token_ids"], dtype=torch.long)
        
        return {
            "image": image_tensor,
            "token_ids": token_ids,
            "label": sample["label"],
            "filename": sample["filename"],
        }


class BucketBatchSampler(Sampler):
    """Groups samples by image width into buckets for efficient batching.
    
    Within each bucket, samples have similar widths, so padding waste
    is minimized. Buckets are shuffled each epoch.
    
    Args:
        dataset: CROHMEDataset instance.
        batch_size: Number of samples per batch.
        shuffle: Whether to shuffle within and across buckets.
        num_buckets: Number of width buckets.
    """
    
    def __init__(
        self,
        dataset: CROHMEDataset,
        batch_size: int,
        shuffle: bool = True,
        num_buckets: int = 10,
    ):
        self.batch_size = batch_size
        self.shuffle = shuffle
        
        # Estimate width for each sample (without rendering)
        widths = []
        for sample in dataset.samples:
            strokes = shift_to_origin(sample["strokes"])
            strokes = scale_to_height(strokes, dataset.height)
            w = compute_width(strokes)
            widths.append(w)
        
        # Sort indices by width and split into buckets
        sorted_indices = np.argsort(widths)
        bucket_size = max(1, len(sorted_indices) // num_buckets)
        
        self.buckets = []
        for i in range(0, len(sorted_indices), bucket_size):
            bucket = sorted_indices[i:i + bucket_size].tolist()
            self.buckets.append(bucket)
    
    def __iter__(self):
        batches = []
        
        for bucket in self.buckets:
            indices = bucket.copy()
            if self.shuffle:
                random.shuffle(indices)
            
            for i in range(0, len(indices), self.batch_size):
                batch = indices[i:i + self.batch_size]
                if batch:  # don't yield empty batches
                    batches.append(batch)
        
        if self.shuffle:
            random.shuffle(batches)
        
        yield from batches
    
    def __len__(self) -> int:
        # Each bucket independently produces ceil(len(bucket) / batch_size)
        # batches, so we must sum per-bucket counts rather than computing
        # one global ceiling over total samples.
        return sum(
            (len(b) + self.batch_size - 1) // self.batch_size
            for b in self.buckets
        )


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Collate function that pads images and token sequences.
    
    Images are padded with white (1.0) to the max width in the batch.
    Token sequences are padded with PAD_ID to the max length.
    
    Args:
        batch: List of sample dicts from CROHMEDataset.__getitem__.
        
    Returns:
        Batched dict with:
            'images': (B, 1, H, max_W) float tensor
            'token_ids': (B, max_L) long tensor
            'lengths': (B,) long tensor (original sequence lengths)
            'labels': List[str]
            'filenames': List[str]
    """
    images = [s["image"] for s in batch]
    token_ids = [s["token_ids"] for s in batch]
    labels = [s["label"] for s in batch]
    filenames = [s["filename"] for s in batch]
    
    # Original image widths before padding
    widths = torch.tensor([img.shape[2] for img in images], dtype=torch.long)
    
    # Pad images to max width in batch (height is fixed)
    max_w = max(img.shape[2] for img in images)
    padded_images = []
    for img in images:
        # img shape: (1, H, W)
        pad_w = max_w - img.shape[2]
        if pad_w > 0:
            # Pad with white (1.0) on the right
            padding = torch.ones(1, img.shape[1], pad_w)
            img = torch.cat([img, padding], dim=2)
        padded_images.append(img)
    
    images_tensor = torch.stack(padded_images, dim=0)  # (B, 1, H, max_W)
    
    # Pad token sequences
    lengths = torch.tensor(
        [len(ids) for ids in token_ids], dtype=torch.long
    )
    max_len = lengths.max().item()
    
    padded_ids = torch.full(
        (len(token_ids), max_len), PAD_ID, dtype=torch.long
    )
    for i, ids in enumerate(token_ids):
        padded_ids[i, :len(ids)] = ids
    
    return {
        "images": images_tensor,
        "token_ids": padded_ids,
        "lengths": lengths,
        "widths": widths,
        "labels": labels,
        "filenames": filenames,
    }


def create_dataloader(
    samples: List[Dict],
    vocab: Vocabulary,
    batch_size: int = 32,
    height: int = 128,
    max_seq_len: int = 200,
    augment: bool = False,
    shuffle: bool = True,
    num_workers: int = 4,
    num_buckets: int = 10,
) -> DataLoader:
    """Create a DataLoader with width-bucketed batching.
    
    Args:
        samples: Parsed samples (list of dicts with 'strokes', 'label').
        vocab: Vocabulary instance.
        batch_size: Batch size.
        height: Render height.
        max_seq_len: Max sequence length filter.
        augment: Enable stroke augmentation.
        shuffle: Shuffle batches.
        num_workers: DataLoader workers. Tune so rendering doesn't
                     starve the GPU.
        num_buckets: Number of width buckets.
        
    Returns:
        PyTorch DataLoader.
    """
    dataset = CROHMEDataset(
        samples=samples,
        vocab=vocab,
        height=height,
        max_seq_len=max_seq_len,
        augment=augment,
    )
    
    sampler = BucketBatchSampler(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_buckets=num_buckets,
    )
    
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return loader


def load_cached_samples(cache_path: str) -> List[Dict]:
    """Load pre-parsed samples from a .pkl cache file.
    
    Args:
        cache_path: Path to the .pkl file created by cache_dataset.py.
        
    Returns:
        List of sample dicts.
    """
    with open(cache_path, "rb") as f:
        samples = pickle.load(f)
    logger.info(f"Loaded {len(samples)} samples from {cache_path}")
    return samples
