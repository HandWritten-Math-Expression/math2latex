"""
Tests for the Math2LaTeX full model (encoder + decoder wiring).

Covers:
- End-to-end shape: image → logits with and without widths
- Shift convention: input = SOS..last_token, label = first_token..EOS
- Memory padding mask equivalence (batch with no padding gives identical logits with/without mask)
- Training state preservation in greedy_decode (eval mode does not leak into training)
- Greedy decode blocks special tokens (never generates PAD or SOS)
- Strict from_config constructor (catches missing / typo keys)
- Parameter counting
- Full forward & backward gradient check across parameter groups (CNN, Row-LSTM, Decoder embedding)
- Overfit 8 synthetic samples (loss → 0, greedy decode matches labels)
"""

import pytest
import torch
import torch.nn as nn

from model.math2latex import Math2LaTeX
from data.vocab import PAD_ID, SOS_ID, EOS_ID


VOCAB_SIZE = 50
D_MODEL = 64
NHEAD = 4
NUM_LAYERS = 1
D_FF = 128
MAX_SEQ_LEN = 30
IMG_H = 128
IMG_W = 128


@pytest.fixture
def model():
    return Math2LaTeX(
        vocab_size=VOCAB_SIZE,
        encoder_type="paper_cnn",
        spatial_encoding="row_lstm",  # test with row_lstm so row_h0 / row_c0 are present
        d_model=D_MODEL,
        nhead=NHEAD,
        num_layers=NUM_LAYERS,
        d_ff=D_FF,
        row_hidden=32,
        dropout=0.0,
        max_seq_len=MAX_SEQ_LEN,
    )


def _make_batch(batch_size: int = 2, seq_len: int = 8, width: int = IMG_W):
    images = torch.randn(batch_size, 1, IMG_H, width)
    full_seq = torch.randint(4, VOCAB_SIZE, (batch_size, seq_len))
    full_seq[:, 0] = SOS_ID
    full_seq[:, -1] = EOS_ID
    tgt_input = full_seq[:, :-1]
    tgt_label = full_seq[:, 1:]
    widths = torch.tensor([width] * batch_size, dtype=torch.long)
    return images, tgt_input, tgt_label, widths


class TestFullModelShape:
    def test_forward_shape(self, model):
        model.eval()
        images, tgt_input, _, widths = _make_batch()
        with torch.no_grad():
            logits, grid_shape = model(images, tgt_input, widths=widths)
        B, T = tgt_input.shape
        assert logits.shape == (B, T, VOCAB_SIZE)
        assert len(grid_shape) == 2
        assert grid_shape[0] > 0 and grid_shape[1] > 0

    def test_no_nans(self, model):
        model.eval()
        images, tgt_input, _, _ = _make_batch()
        with torch.no_grad():
            logits, _ = model(images, tgt_input)
        assert not torch.isnan(logits).any()
        assert not torch.isinf(logits).any()


class TestMaskEquivalence:
    def test_unpadded_batch_mask_gives_identical_logits(self, model):
        """When images have no padding (width == max_w), passing widths vs None
        should produce identical logits."""
        model.eval()
        images, tgt_input, _, widths = _make_batch(batch_size=2, width=128)
        
        with torch.no_grad():
            logits_no_mask, _ = model(images, tgt_input, widths=None)
            logits_with_mask, _ = model(images, tgt_input, widths=widths)
            
        assert torch.allclose(logits_no_mask, logits_with_mask, atol=1e-5)


class TestShiftConvention:
    def test_loss_with_correct_shift(self, model):
        model.train()
        images, tgt_input, tgt_label, widths = _make_batch(batch_size=2, seq_len=10)
        logits, _ = model(images, tgt_input, widths=widths)
        criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
        loss = criterion(
            logits.reshape(-1, VOCAB_SIZE),
            tgt_label.reshape(-1),
        )
        assert not torch.isnan(loss)
        assert loss.item() > 0

    def test_shift_alignment(self):
        full = torch.tensor([[SOS_ID, 10, 20, 30, EOS_ID]])
        tgt_input = full[:, :-1]
        tgt_label = full[:, 1:]
        assert tgt_input[0, 0] == SOS_ID
        assert tgt_label[0, -1] == EOS_ID
        assert tgt_input.shape == tgt_label.shape


class TestGreedyDecode:
    def test_training_mode_preserved(self, model):
        """Calling greedy_decode must restore model.training state."""
        images = torch.randn(2, 1, IMG_H, IMG_W)
        
        # When model was in train mode
        model.train()
        assert model.training is True
        _ = model.greedy_decode(images, max_len=5)
        assert model.training is True
        
        # When model was in eval mode
        model.eval()
        assert model.training is False
        _ = model.greedy_decode(images, max_len=5)
        assert model.training is False

    def test_special_tokens_blocked(self, model):
        """Greedy decode must never emit PAD or SOS at generated positions."""
        model.eval()
        images = torch.randn(2, 1, IMG_H, IMG_W)
        generated = model.greedy_decode(images, max_len=10)
        
        # Position 0 is SOS by convention; positions 1.. should never be SOS or PAD
        # (until after EOS where sequences are masked with PAD)
        for i in range(2):
            tokens = generated[i].tolist()
            # If EOS is present, check before EOS
            if EOS_ID in tokens:
                eos_idx = tokens.index(EOS_ID)
                pre_eos = tokens[1:eos_idx]
            else:
                pre_eos = tokens[1:]
            assert SOS_ID not in pre_eos, "Emitted SOS token during generation"
            assert PAD_ID not in pre_eos, "Emitted PAD token before EOS"

    def test_greedy_decode_max_len_respected(self, model):
        model.eval()
        images = torch.randn(1, 1, IMG_H, IMG_W)
        generated = model.greedy_decode(images, max_len=5)
        assert generated.shape[1] <= 6  # SOS + 5


class TestFromConfig:
    def test_valid_config(self):
        config = {
            "model": {
                "encoder_type": "paper_cnn",
                "spatial_encoding": "none",
                "d_model": 64,
                "nhead": 4,
                "num_layers": 1,
                "d_ff": 128,
                "row_encoder_hidden": 32,
                "dropout": 0.1,
                "max_seq_len": 30,
            }
        }
        m = Math2LaTeX.from_config(config, vocab_size=50)
        assert m.d_model == 64
        assert m.vocab_size == 50

    def test_missing_key_raises_keyerror(self):
        """Missing or typo keys in config['model'] should fail loudly."""
        config = {
            "model": {
                "encoder_type": "paper_cnn",
                # missing "spatial_encoding"
                "d_model": 64,
                "nhead": 4,
                "num_layers": 1,
                "d_ff": 128,
                "row_encoder_hidden": 32,
                "dropout": 0.1,
                "max_seq_len": 30,
            }
        }
        with pytest.raises(KeyError, match="missing required keys"):
            Math2LaTeX.from_config(config, vocab_size=50)


class TestGradientFlow:
    def test_all_parameter_groups_receive_gradients(self, model):
        """Every parameter group (CNN, Row-LSTM, decoder embedding) gets gradients."""
        model.train()
        images = torch.randn(2, 1, IMG_H, IMG_W, requires_grad=True)
        tgt_input = torch.randint(4, VOCAB_SIZE, (2, 6))
        tgt_input[:, 0] = SOS_ID
        tgt_label = torch.randint(4, VOCAB_SIZE, (2, 6))

        logits, _ = model(images, tgt_input)
        criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
        loss = criterion(logits.reshape(-1, VOCAB_SIZE), tgt_label.reshape(-1))
        loss.backward()

        assert images.grad is not None
        assert not torch.allclose(images.grad, torch.zeros_like(images.grad))

        # Check encoder CNN
        cnn_conv1_grad = model.encoder.cnn.conv1.weight.grad
        assert cnn_conv1_grad is not None
        assert not torch.isnan(cnn_conv1_grad).any()

        # Check RowEncoder learnable initial state
        assert model.encoder.row_encoder.row_h0.grad is not None

        # Check decoder token embedding
        embed_grad = model.decoder.token_embedding.weight.grad
        assert embed_grad is not None
        assert not torch.isnan(embed_grad).any()


class TestOverfit:
    def test_overfit_8_samples(self):
        """Train on 8 fixed samples. Loss should drop < 0.1 and greedy decode matches."""
        torch.manual_seed(42)
        model = Math2LaTeX(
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
        model.train()

        N = 8
        SEQ_LEN = 6
        images = torch.randn(N, 1, IMG_H, IMG_W)

        full_seqs = torch.randint(4, VOCAB_SIZE, (N, SEQ_LEN))
        full_seqs[:, 0] = SOS_ID
        full_seqs[:, -1] = EOS_ID

        tgt_input = full_seqs[:, :-1]
        tgt_label = full_seqs[:, 1:]

        criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        num_steps = 300
        for _ in range(num_steps):
            optimizer.zero_grad()
            logits, _ = model(images, tgt_input)
            loss = criterion(
                logits.reshape(-1, VOCAB_SIZE),
                tgt_label.reshape(-1),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        assert loss.item() < 0.1, f"Failed to overfit: loss = {loss.item():.4f}"

        model.eval()
        generated = model.greedy_decode(images, max_len=SEQ_LEN + 5)

        matches = 0
        for i in range(N):
            gen = generated[i].tolist()
            if EOS_ID in gen:
                eos_pos = gen.index(EOS_ID)
                gen_tokens = gen[1:eos_pos]
            else:
                gen_tokens = gen[1:]
            expected = full_seqs[i, 1:-1].tolist()
            if gen_tokens == expected:
                matches += 1

        assert matches >= 6, (
            f"Only {matches}/8 samples decoded correctly. Final loss: {loss.item():.4f}"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
