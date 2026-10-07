"""
Tests for the data pipeline (Phase 0 gate).

Tests:
1. InkML parsing — correct structure, handles edge cases
2. LaTeX normalization — canonicalization + idempotence
3. Vocabulary — encode/decode round-trip, special tokens
4. Stroke rendering — valid image shapes, no all-white/all-black
5. Augmentation — produces valid strokes, doesn't crash
6. Dataset — correct batch shapes, padding
"""

import os
import sys
import pytest
import numpy as np
import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.normalize_latex import normalize_latex, tokenize_latex
from data.vocab import Vocabulary, PAD_ID, SOS_ID, EOS_ID, UNK_ID
from data.stroke_renderer import (
    render, shift_to_origin, scale_to_height, compute_width, rasterize,
)
from data.augmentation import (
    augment_strokes, jitter_points, random_rotate, random_scale,
    random_point_dropout, coarser_sampling,
)
from data.dataset import CROHMEDataset, collate_fn


# ============================================================
# Fixtures
# ============================================================

def make_dummy_strokes():
    """Create simple dummy strokes for testing."""
    # A simple "L" shape: horizontal + vertical stroke
    stroke1 = np.array([[0, 0], [0, 50], [0, 100]], dtype=np.float32)  # vertical
    stroke2 = np.array([[0, 100], [50, 100], [100, 100]], dtype=np.float32)  # horizontal
    return [stroke1, stroke2]


def make_dummy_samples(n=5):
    """Create dummy parsed samples for testing."""
    labels = [
        r"x^{2}+y",
        r"\frac{a}{b}",
        r"\alpha+\beta",
        r"x_{1}+x_{2}",
        r"\sqrt{2}",
    ]
    samples = []
    for i in range(n):
        strokes = make_dummy_strokes()
        # Add some variation to widths
        for s in strokes:
            s[:, 0] *= (1 + i * 0.5)
        samples.append({
            "strokes": strokes,
            "label": labels[i % len(labels)],
            "filename": f"test_{i}",
        })
    return samples


# ============================================================
# LaTeX Normalization Tests
# ============================================================

class TestNormalization:
    """Test LaTeX normalization and tokenization."""
    
    def test_whitespace_normalization(self):
        assert normalize_latex("x  +  y") == "x + y"
        assert normalize_latex("  x + y  ") == "x + y"
    
    def test_brace_spacing(self):
        result = normalize_latex(r"\frac { a } { b }")
        assert "{ " not in result
        assert " }" not in result
    
    def test_single_char_scripts(self):
        """Single-char sub/superscripts get braces."""
        assert normalize_latex("x^2") == "x^{2}"
        assert normalize_latex("x_i") == "x_{i}"
    
    def test_already_braced_scripts(self):
        """Already-braced scripts stay unchanged."""
        result = normalize_latex("x^{2}")
        assert result == "x^{2}"
    
    def test_fraction_normalization(self):
        """\\dfrac and \\tfrac normalize to \\frac."""
        assert "\\frac" in normalize_latex(r"\dfrac{a}{b}")
        assert "\\dfrac" not in normalize_latex(r"\dfrac{a}{b}")
    
    def test_idempotence(self):
        """normalize(normalize(s)) == normalize(s) for various inputs."""
        test_cases = [
            r"x^{2} + y_{1}",
            r"\frac{a+b}{c}",
            r"\sum_{i=1}^{n} x_{i}",
            r"\sqrt{x^{2}+y^{2}}",
            r"\alpha + \beta = \gamma",
            r"\left(\frac{a}{b}\right)",
            r"a^{2}+b^{2}=c^{2}",
        ]
        for latex in test_cases:
            once = normalize_latex(latex)
            twice = normalize_latex(once)
            assert once == twice, (
                f"Idempotence failed for '{latex}':\n"
                f"  once:  '{once}'\n"
                f"  twice: '{twice}'"
            )
    
    def test_tokenization_basic(self):
        tokens = tokenize_latex(r"\frac{a}{b}")
        assert "\\frac" in tokens
        assert "a" in tokens
        assert "b" in tokens
        assert "{" in tokens
        assert "}" in tokens
    
    def test_tokenization_commands(self):
        tokens = tokenize_latex(r"\alpha + \beta")
        assert "\\alpha" in tokens
        assert "\\beta" in tokens
        assert "+" in tokens
    
    def test_empty_input(self):
        assert normalize_latex("") == ""
        assert tokenize_latex("") == []


# ============================================================
# Vocabulary Tests
# ============================================================

class TestVocabulary:
    """Test vocabulary building and encode/decode."""
    
    def test_special_tokens(self):
        vocab = Vocabulary()
        assert vocab.token2id["<pad>"] == PAD_ID
        assert vocab.token2id["<sos>"] == SOS_ID
        assert vocab.token2id["<eos>"] == EOS_ID
        assert vocab.token2id["<unk>"] == UNK_ID
    
    def test_build_from_labels(self):
        labels = [r"x + y", r"x^{2}", r"\alpha"]
        vocab = Vocabulary.build_from_labels(labels)
        assert vocab.size > 4  # more than just special tokens
        assert "x" in vocab.token2id
        assert "+" in vocab.token2id
    
    def test_encode_decode_roundtrip(self):
        labels = [r"x + y", r"\frac{a}{b}", r"\alpha + \beta"]
        vocab = Vocabulary.build_from_labels(labels)
        
        for label in labels:
            encoded = vocab.encode(label)
            assert encoded[0] == SOS_ID
            assert encoded[-1] == EOS_ID
            
            decoded = vocab.decode(encoded)
            # Re-encode to verify round-trip (decoded has spaces between tokens)
            re_encoded = vocab.encode(decoded)
            assert encoded == re_encoded, (
                f"Round-trip failed for '{label}':\n"
                f"  encoded:    {encoded}\n"
                f"  decoded:    '{decoded}'\n"
                f"  re_encoded: {re_encoded}"
            )
    
    def test_unknown_token(self):
        vocab = Vocabulary.build_from_labels(["x + y"])
        encoded = vocab.encode(r"\omega")  # not in training data
        assert UNK_ID in encoded
    
    def test_save_load(self, tmp_path):
        labels = [r"x + y", r"\frac{a}{b}"]
        vocab = Vocabulary.build_from_labels(labels)
        
        path = str(tmp_path / "vocab.json")
        vocab.save(path)
        
        loaded = Vocabulary.load(path)
        assert loaded.size == vocab.size
        assert loaded.token2id == vocab.token2id


# ============================================================
# Stroke Rendering Tests
# ============================================================

class TestRendering:
    """Test stroke rendering pipeline."""
    
    def test_shift_to_origin(self):
        strokes = [np.array([[10, 20], [30, 40]], dtype=np.float32)]
        shifted = shift_to_origin(strokes)
        assert shifted[0][0, 0] == 0.0  # min x = 0
        assert shifted[0][0, 1] == 0.0  # min y = 0
    
    def test_scale_to_height(self):
        strokes = [np.array([[0, 0], [100, 200]], dtype=np.float32)]
        scaled = scale_to_height(strokes, target_height=128)
        all_pts = np.concatenate(scaled)
        assert np.isclose(all_pts[:, 1].max(), 128.0, atol=1.0)
    
    def test_render_shape(self):
        strokes = make_dummy_strokes()
        img = render(strokes, height=128, pad=8)
        assert img.ndim == 2
        assert img.shape[0] == 128 + 2 * 8  # height + padding
        assert img.shape[1] > 0
        assert img.dtype == np.uint8
    
    def test_render_not_blank(self):
        """Rendered image should have both ink and background."""
        strokes = make_dummy_strokes()
        img = render(strokes, height=128)
        assert img.min() < 128  # has dark pixels (ink)
        assert img.max() > 128  # has light pixels (background)
    
    def test_render_variable_width(self):
        """Different expressions should produce different widths."""
        short = [np.array([[0, 0], [10, 10]], dtype=np.float32)]
        long = [np.array([[0, 0], [200, 10]], dtype=np.float32)]
        
        img_short = render(short, height=128)
        img_long = render(long, height=128)
        
        assert img_long.shape[1] > img_short.shape[1]
    
    def test_empty_strokes(self):
        """Empty strokes should produce a blank image, not crash."""
        img = render([], height=128)
        assert img.ndim == 2
        assert img.shape[0] > 0
        assert img.shape[1] > 0


# ============================================================
# Augmentation Tests
# ============================================================

class TestAugmentation:
    """Test stroke-level augmentation."""
    
    def test_jitter_preserves_shape(self):
        strokes = make_dummy_strokes()
        jittered = jitter_points(strokes, sigma_frac=0.01, height=128)
        assert len(jittered) == len(strokes)
        for orig, aug in zip(strokes, jittered):
            assert orig.shape == aug.shape
    
    def test_rotate_preserves_count(self):
        strokes = make_dummy_strokes()
        rotated = random_rotate(strokes, max_deg=5)
        assert len(rotated) == len(strokes)
    
    def test_point_dropout_min_points(self):
        strokes = [np.array([[0, 0], [1, 1], [2, 2]], dtype=np.float32)]
        dropped = random_point_dropout(strokes, p=0.9, min_points=3)
        assert len(dropped[0]) >= 3
    
    def test_coarser_sampling(self):
        strokes = [np.random.rand(100, 2).astype(np.float32)]
        coarse = coarser_sampling(strokes, keep_frac=0.5)
        assert len(coarse[0]) < len(strokes[0])
        assert len(coarse[0]) >= 3  # min_points
    
    def test_augment_pipeline_no_crash(self):
        """Full pipeline should run without errors."""
        strokes = make_dummy_strokes()
        for _ in range(20):  # run many times to hit different branches
            aug_strokes, line_frac = augment_strokes(strokes, height=128)
            assert len(aug_strokes) == len(strokes)
            assert line_frac > 0
    
    def test_augmented_render_valid(self):
        """Augmented strokes should produce valid images."""
        strokes = make_dummy_strokes()
        aug_strokes, line_frac = augment_strokes(strokes, height=128, p=1.0)
        img = render(aug_strokes, height=128, line_frac=line_frac)
        assert img.ndim == 2
        assert img.dtype == np.uint8


# ============================================================
# Dataset Tests
# ============================================================

class TestDataset:
    """Test Dataset and collate function."""
    
    def test_dataset_getitem(self):
        samples = make_dummy_samples()
        vocab = Vocabulary.build_from_labels([s["label"] for s in samples])
        dataset = CROHMEDataset(samples, vocab, augment=False)
        
        item = dataset[0]
        assert "image" in item
        assert "token_ids" in item
        assert item["image"].dim() == 3  # (1, H, W)
        assert item["image"].shape[0] == 1  # single channel
        assert item["token_ids"].dim() == 1
        assert item["token_ids"][0] == SOS_ID
        assert item["token_ids"][-1] == EOS_ID
    
    def test_collate_fn(self):
        samples = make_dummy_samples()
        vocab = Vocabulary.build_from_labels([s["label"] for s in samples])
        dataset = CROHMEDataset(samples, vocab, augment=False)
        
        batch_items = [dataset[i] for i in range(min(3, len(dataset)))]
        batch = collate_fn(batch_items)
        
        B = len(batch_items)
        assert batch["images"].shape[0] == B
        assert batch["images"].dim() == 4  # (B, 1, H, W)
        assert batch["token_ids"].shape[0] == B
        assert batch["token_ids"].dim() == 2  # (B, max_L)
        assert batch["lengths"].shape[0] == B
        assert len(batch["labels"]) == B
    
    def test_image_values_normalized(self):
        """Images should be in [0, 1] range."""
        samples = make_dummy_samples()
        vocab = Vocabulary.build_from_labels([s["label"] for s in samples])
        dataset = CROHMEDataset(samples, vocab, augment=False)
        
        item = dataset[0]
        assert item["image"].min() >= 0.0
        assert item["image"].max() <= 1.0
    
    def test_padding_value(self):
        """Padded positions should use PAD_ID."""
        samples = make_dummy_samples()
        vocab = Vocabulary.build_from_labels([s["label"] for s in samples])
        dataset = CROHMEDataset(samples, vocab, augment=False)
        
        batch_items = [dataset[i] for i in range(min(3, len(dataset)))]
        batch = collate_fn(batch_items)
        
        # Check that padding positions in shorter sequences have PAD_ID
        for i in range(len(batch_items)):
            seq_len = batch["lengths"][i].item()
            if seq_len < batch["token_ids"].shape[1]:
                padded_region = batch["token_ids"][i, seq_len:]
                assert (padded_region == PAD_ID).all()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
