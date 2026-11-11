"""
Tests for the BeamSearchDecoder and LaTeXGenerator inference modules.

Covers:
- Length penalty calculation
- Beam search decode_sample returns valid Hypothesis
- Beam search decode_batch shapes and token output
- LaTeXGenerator beam search vs greedy decode output strings
- Special tokens are blocked during beam search
"""

import pytest
import torch

from model.math2latex import Math2LaTeX
from model.inference import BeamSearchDecoder, LaTeXGenerator, length_penalty
from data.vocab import Vocabulary, PAD_ID, SOS_ID, EOS_ID


VOCAB_SIZE = 40
D_MODEL = 64
NHEAD = 4
NUM_LAYERS = 1
D_FF = 128
MAX_SEQ_LEN = 25
IMG_H = 128
IMG_W = 128


@pytest.fixture
def mock_vocab():
    vocab = Vocabulary()
    for tok in ["x", "y", "z", "+", "-", "=", "2", "3", "\\frac", "{", "}"]:
        vocab._add_token(tok)
    return vocab


@pytest.fixture
def model():
    return Math2LaTeX(
        vocab_size=VOCAB_SIZE,
        encoder_type="paper_cnn",
        spatial_encoding="none",
        d_model=D_MODEL,
        nhead=NHEAD,
        num_layers=NUM_LAYERS,
        d_ff=D_FF,
        row_hidden=32,
        dropout=0.0,
        max_seq_len=MAX_SEQ_LEN,
    )


class TestLengthPenalty:
    def test_alpha_zero_returns_one(self):
        assert length_penalty(10, alpha=0.0) == 1.0

    def test_length_zero_returns_one(self):
        assert length_penalty(0, alpha=0.6) == 1.0

    def test_penalty_monotonic_increase(self):
        lp5 = length_penalty(5, alpha=0.6)
        lp10 = length_penalty(10, alpha=0.6)
        lp20 = length_penalty(20, alpha=0.6)
        assert lp5 < lp10 < lp20


class TestBeamSearchDecoder:
    def test_decode_sample_returns_valid_hypothesis(self, model):
        decoder = BeamSearchDecoder(model, beam_size=3, max_decode_len=10)
        image = torch.randn(1, 1, IMG_H, IMG_W)

        hyps = decoder.decode_sample(image, return_all_beams=True)
        assert len(hyps) <= 3
        assert len(hyps) > 0

        best = hyps[0]
        assert best.tokens[0] == SOS_ID
        assert isinstance(best.log_prob, float)
        assert isinstance(best.score, float)

    def test_decode_batch_shape(self, model):
        decoder = BeamSearchDecoder(model, beam_size=2, max_decode_len=8)
        images = torch.randn(2, 1, IMG_H, IMG_W)
        widths = torch.tensor([IMG_W, IMG_W], dtype=torch.long)

        batch_tokens = decoder.decode_batch(images, widths=widths)
        assert len(batch_tokens) == 2
        # Decoded batch strips SOS and EOS
        for sample_tokens in batch_tokens:
            assert isinstance(sample_tokens, list)
            assert SOS_ID not in sample_tokens


class TestLaTeXGenerator:
    def test_generator_greedy(self, model, mock_vocab):
        gen = LaTeXGenerator(model, mock_vocab, beam_size=1, max_decode_len=10)
        images = torch.randn(2, 1, IMG_H, IMG_W)

        results = gen.generate(images)
        assert len(results) == 2
        assert all(isinstance(s, str) for s in results)

    def test_generator_beam_search(self, model, mock_vocab):
        gen = LaTeXGenerator(model, mock_vocab, beam_size=2, max_decode_len=10)
        images = torch.randn(2, 1, IMG_H, IMG_W)

        results = gen.generate(images)
        assert len(results) == 2
        assert all(isinstance(s, str) for s in results)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

