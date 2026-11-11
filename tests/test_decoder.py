"""
Tests for the LaTeXDecoder Transformer module.

Covers:
- Output shape validation
- Causal masking (no future token leakage)
- Padding mask behaviour
- Embedding scaling (√d_model) prevents PE drowning
- Weight tying between embedding and output projection
- Memory masking (garbled masked positions don't affect output)
- End-to-end gradient flow
- Autoregressive decode_step
- Length bound assertion
"""

import math
import pytest
import torch

from model.decoder import LaTeXDecoder
from data.vocab import PAD_ID, SOS_ID, EOS_ID


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

VOCAB_SIZE = 150
D_MODEL = 256
NHEAD = 8
NUM_LAYERS = 2  # 2 layers for faster tests (3 in production)
D_FF = 512
MAX_SEQ_LEN = 50
BATCH = 2
ENC_SEQ_LEN = 64  # e.g. 8x8 encoder grid flattened


@pytest.fixture
def decoder():
    """Create a small LaTeXDecoder for testing."""
    return LaTeXDecoder(
        vocab_size=VOCAB_SIZE,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_layers=NUM_LAYERS,
        d_ff=D_FF,
        dropout=0.0,  # disable dropout for deterministic tests
        max_seq_len=MAX_SEQ_LEN,
        pad_id=PAD_ID,
    )


@pytest.fixture
def encoder_memory():
    """Fake encoder output: (B, S, d_model)."""
    return torch.randn(BATCH, ENC_SEQ_LEN, D_MODEL)


def _make_tgt(seq_len: int, batch: int = BATCH) -> torch.Tensor:
    """Create random token id sequences starting with SOS."""
    tgt = torch.randint(4, VOCAB_SIZE, (batch, seq_len))
    tgt[:, 0] = SOS_ID
    return tgt


# ---------------------------------------------------------------------------
# Shape tests
# ---------------------------------------------------------------------------

class TestDecoderShape:
    """Verify output tensor shapes for various sequence lengths."""

    @pytest.mark.parametrize("seq_len", [1, 5, 20, MAX_SEQ_LEN])
    def test_output_shape(self, decoder, encoder_memory, seq_len):
        """Forward produces (B, T, vocab_size) logits."""
        decoder.eval()
        tgt = _make_tgt(seq_len)

        with torch.no_grad():
            logits = decoder(tgt, encoder_memory)

        assert logits.shape == (BATCH, seq_len, VOCAB_SIZE)

    def test_single_token_input(self, decoder, encoder_memory):
        """Single SOS token produces (B, 1, vocab_size)."""
        decoder.eval()
        tgt = torch.full((BATCH, 1), SOS_ID, dtype=torch.long)

        with torch.no_grad():
            logits = decoder(tgt, encoder_memory)

        assert logits.shape == (BATCH, 1, VOCAB_SIZE)

    def test_no_nans_or_infs(self, decoder, encoder_memory):
        """Output contains no NaN or Inf values."""
        decoder.eval()
        tgt = _make_tgt(10)

        with torch.no_grad():
            logits = decoder(tgt, encoder_memory)

        assert not torch.isnan(logits).any()
        assert not torch.isinf(logits).any()


# ---------------------------------------------------------------------------
# Embedding scaling (Fix #1)
# ---------------------------------------------------------------------------

class TestEmbeddingScaling:
    """Verify embeddings are not drowned by positional encoding."""

    def test_init_std_matches_d_model(self, decoder):
        """Embedding init std should be d_model^{-0.5} ≈ 0.0625."""
        weight = decoder.token_embedding.weight.detach()
        # Exclude PAD row (zeros)
        non_pad = torch.cat([weight[1:PAD_ID], weight[PAD_ID + 1:]])
        actual_std = non_pad.std().item()
        expected_std = D_MODEL ** -0.5
        # Allow 20% tolerance due to finite sample
        assert abs(actual_std - expected_std) / expected_std < 0.2, (
            f"Expected std ≈ {expected_std:.4f}, got {actual_std:.4f}"
        )

    def test_embed_scale_factor(self, decoder):
        """_embed_scale should be √d_model."""
        assert decoder._embed_scale == pytest.approx(math.sqrt(D_MODEL))

    def test_scaled_embedding_magnitude(self, decoder):
        """After scaling, embedding vectors should have entries ~O(1),
        comparable to sinusoidal PE values (±1)."""
        decoder.eval()
        tgt = _make_tgt(10)
        with torch.no_grad():
            raw = decoder.token_embedding(tgt)
            scaled = raw * decoder._embed_scale
        # Raw embeddings have std ≈ 0.06, scaled should be ≈ 1.0
        assert scaled.std().item() > 0.5, "Scaled embeddings still too small"
        assert scaled.std().item() < 2.0, "Scaled embeddings too large"


# ---------------------------------------------------------------------------
# Length bound (Fix #2)
# ---------------------------------------------------------------------------

class TestLengthBound:
    """Verify length assertions and PE margin."""

    def test_within_max_seq_len(self, decoder, encoder_memory):
        """Sequences up to max_seq_len pass without error."""
        decoder.eval()
        tgt = _make_tgt(MAX_SEQ_LEN)
        with torch.no_grad():
            logits = decoder(tgt, encoder_memory)
        assert logits.shape[1] == MAX_SEQ_LEN

    def test_within_margin(self, decoder, encoder_memory):
        """Sequences up to max_seq_len + 16 (PE margin) still work."""
        decoder.eval()
        tgt = _make_tgt(MAX_SEQ_LEN + 16)
        with torch.no_grad():
            logits = decoder(tgt, encoder_memory)
        assert logits.shape[1] == MAX_SEQ_LEN + 16

    def test_exceeds_margin_raises(self, decoder, encoder_memory):
        """Sequences beyond max_seq_len + 16 raise AssertionError."""
        decoder.eval()
        tgt = _make_tgt(MAX_SEQ_LEN + 17)
        with pytest.raises(AssertionError, match="exceeds PE buffer"):
            decoder(tgt, encoder_memory)


# ---------------------------------------------------------------------------
# Causal masking
# ---------------------------------------------------------------------------

class TestCausalMask:
    """Verify the decoder cannot attend to future tokens."""

    def test_causal_mask_shape(self, decoder):
        """Causal mask is (T, T) upper triangular."""
        mask = decoder._causal_mask(10, torch.device("cpu"))
        assert mask.shape == (10, 10)
        # Diagonal should be False (can attend to self)
        assert not mask[0, 0]
        # Above diagonal should be True (masked)
        assert mask[0, 1]
        assert mask[0, 9]
        # Below diagonal should be False (can attend)
        assert not mask[9, 0]

    def test_no_future_leakage(self, decoder, encoder_memory):
        """Changing future tokens must NOT affect logits at earlier positions.

        Constructs two sequences that differ only at position t=5.
        Logits at positions 0..4 must be identical.
        """
        decoder.eval()

        tgt_a = _make_tgt(10)
        tgt_b = tgt_a.clone()
        # Change token at position 5
        tgt_b[:, 5] = (tgt_a[:, 5] + 1) % VOCAB_SIZE

        with torch.no_grad():
            logits_a = decoder(tgt_a, encoder_memory)
            logits_b = decoder(tgt_b, encoder_memory)

        # Positions 0..4 should be identical
        assert torch.allclose(logits_a[:, :5, :], logits_b[:, :5, :], atol=1e-5)
        # Position 5 onwards may differ (position 5 sees its own changed embedding)


# ---------------------------------------------------------------------------
# Memory masking
# ---------------------------------------------------------------------------

class TestMemoryMask:
    """Verify memory_key_padding_mask prevents attending to masked positions."""

    def test_garbled_masked_memory_ignored(self, decoder):
        """Garbling memory at masked positions should not change output logits."""
        decoder.eval()
        tgt = _make_tgt(8)

        # Create memory with some positions masked
        memory = torch.randn(BATCH, ENC_SEQ_LEN, D_MODEL)
        mask = torch.zeros(BATCH, ENC_SEQ_LEN, dtype=torch.bool)
        # Mask out positions 32..63
        mask[:, 32:] = True

        with torch.no_grad():
            logits_clean = decoder(tgt, memory, memory_key_padding_mask=mask)

        # Garble the masked positions with large values
        memory_garbled = memory.clone()
        memory_garbled[:, 32:] = torch.randn_like(memory_garbled[:, 32:]) * 1000.0

        with torch.no_grad():
            logits_garbled = decoder(tgt, memory_garbled, memory_key_padding_mask=mask)

        assert torch.allclose(logits_clean, logits_garbled, atol=1e-4), (
            "Logits changed when garbling masked memory positions — "
            "memory_key_padding_mask is not working correctly."
        )


# ---------------------------------------------------------------------------
# Padding mask
# ---------------------------------------------------------------------------

class TestPaddingMask:
    """Verify PAD tokens are properly masked."""

    def test_padding_mask_construction(self, decoder):
        """PAD positions produce True in padding mask."""
        tgt = torch.tensor([[SOS_ID, 5, 10, PAD_ID, PAD_ID]])
        mask = decoder._padding_mask(tgt)

        assert mask.shape == (1, 5)
        assert not mask[0, 0]  # SOS — not masked
        assert not mask[0, 1]  # real token
        assert mask[0, 3]      # PAD — masked
        assert mask[0, 4]      # PAD — masked

    def test_padded_vs_unpadded_agreement(self, decoder, encoder_memory):
        """Logits for real tokens should be the same with or without trailing PAD.

        Sequence A: [SOS, 5, 10]          (length 3)
        Sequence B: [SOS, 5, 10, PAD, PAD] (length 5, padded)

        Logits at positions 0, 1, 2 should be close.
        """
        decoder.eval()

        tgt_short = torch.tensor([[SOS_ID, 5, 10]] * BATCH)
        tgt_padded = torch.tensor([[SOS_ID, 5, 10, PAD_ID, PAD_ID]] * BATCH)

        with torch.no_grad():
            logits_short = decoder(tgt_short, encoder_memory)
            logits_padded = decoder(tgt_padded, encoder_memory)

        # First 3 positions should match (PAD tokens are after, so causal mask
        # prevents them from affecting earlier positions)
        assert torch.allclose(
            logits_short[:, :3, :],
            logits_padded[:, :3, :],
            atol=1e-4,
        )


# ---------------------------------------------------------------------------
# Weight tying
# ---------------------------------------------------------------------------

class TestWeightTying:
    """Verify embedding and output projection share weights."""

    def test_weight_sharing(self, decoder):
        """token_embedding.weight and output_proj.weight should be the same object."""
        assert decoder.token_embedding.weight is decoder.output_proj.weight

    def test_pad_embedding_is_zero(self, decoder):
        """PAD token embedding should be initialised to zeros."""
        pad_emb = decoder.token_embedding.weight[PAD_ID]
        assert torch.allclose(pad_emb, torch.zeros_like(pad_emb))


# ---------------------------------------------------------------------------
# Gradient flow
# ---------------------------------------------------------------------------

class TestGradientFlow:
    """Verify end-to-end gradient flow through the decoder."""

    def test_gradients_reach_all_parameters(self, decoder, encoder_memory):
        """All decoder parameters receive non-None gradients."""
        decoder.train()
        tgt = _make_tgt(10)

        logits = decoder(tgt, encoder_memory)
        loss = logits.sum()
        loss.backward()

        for name, param in decoder.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"

    def test_encoder_memory_receives_gradient(self, decoder):
        """Gradients flow back into encoder memory through cross-attention."""
        decoder.train()
        memory = torch.randn(BATCH, ENC_SEQ_LEN, D_MODEL, requires_grad=True)
        tgt = _make_tgt(8)

        logits = decoder(tgt, memory)
        loss = logits.mean()
        loss.backward()

        assert memory.grad is not None
        assert not torch.allclose(memory.grad, torch.zeros_like(memory.grad))


# ---------------------------------------------------------------------------
# Autoregressive decode_step
# ---------------------------------------------------------------------------

class TestDecodeStep:
    """Test the step-by-step autoregressive decoding helper."""

    def test_decode_step_shape(self, decoder, encoder_memory):
        """decode_step returns (B, vocab_size) for next token."""
        decoder.eval()
        tgt = torch.full((BATCH, 1), SOS_ID, dtype=torch.long)

        with torch.no_grad():
            logits = decoder.decode_step(tgt, encoder_memory)

        assert logits.shape == (BATCH, VOCAB_SIZE)

    def test_decode_step_consistency(self, decoder, encoder_memory):
        """decode_step(seq[:t]) matches forward(seq[:t])[:, -1, :].

        The autoregressive helper should give the same result as
        running the full forward and taking the last position.
        """
        decoder.eval()
        tgt = _make_tgt(8)

        with torch.no_grad():
            full_logits = decoder(tgt, encoder_memory)
            step_logits = decoder.decode_step(tgt, encoder_memory)

        assert torch.allclose(full_logits[:, -1, :], step_logits, atol=1e-5)

    def test_greedy_autoregressive_loop(self, decoder, encoder_memory):
        """Simulates a short greedy decoding loop without crashing."""
        decoder.eval()
        max_steps = 15

        # Start with just SOS
        generated = torch.full((BATCH, 1), SOS_ID, dtype=torch.long)

        with torch.no_grad():
            for _ in range(max_steps):
                logits = decoder.decode_step(generated, encoder_memory)
                next_token = logits.argmax(dim=-1, keepdim=True)  # (B, 1)
                generated = torch.cat([generated, next_token], dim=1)

        # Should have SOS + max_steps tokens
        assert generated.shape == (BATCH, 1 + max_steps)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
