"""
Unit tests for Phase 1: CNN Encoder & Spatial Encoding.

Tests:
1. CNNEncoder architecture and output shapes matching Table 1
2. Parameter budget verification (~4.5M parameters)
3. RowEncoder Bi-LSTM with learnable row states
4. PositionalEncoding2D grid encodings
5. Master Encoder composability (row_lstm, 2d_pe, both, none)
6. Gradient flow and backpropagation check
7. Variable-width image handling (bucketed inputs)
8. Numerical stability (no NaNs or Infs)
"""

import os
import sys
import pytest
import torch
import torch.nn as nn

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.positional import PositionalEncoding2D, PositionalEncoding1D
from model.encoder import CNNEncoder, RowEncoder, ResNetEncoder, Encoder


class TestCNNEncoder:
    """Tests for the 6-layer CNN encoder."""

    def test_cnn_output_shape(self):
        """Image (B, 1, 128, 256) -> Feature map (B, 512, 16, 32)."""
        model = CNNEncoder(in_channels=1)
        model.eval()
        
        B, H, W = 2, 128, 256
        x = torch.randn(B, 1, H, W)
        
        with torch.no_grad():
            out = model(x)
            
        assert out.shape == (B, 512, 16, 32)
        assert out.dtype == torch.float32

    def test_cnn_parameter_count(self):
        """Matches Deng et al., ICML 2017 Table 1 budget (~4.5M parameters)."""
        model = CNNEncoder(in_channels=1)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # Exact calculation: ~4.50M
        assert 4_400_000 <= n_params <= 4_600_000, (
            f"Expected ~4.5M parameters, got {n_params:,}"
        )

    def test_cnn_variable_width(self):
        """Handles variable width math expressions cleanly."""
        model = CNNEncoder(in_channels=1)
        model.eval()
        
        widths = [128, 200, 384, 512]
        for w in widths:
            x = torch.randn(1, 1, 128, w)
            with torch.no_grad():
                out = model(x)
            assert out.shape[0] == 1
            assert out.shape[1] == 512
            assert out.shape[2] == 16  # 128 // 8
            assert out.shape[3] == w // 8


class TestRowEncoder:
    """Tests for the RowEncoder Bi-LSTM."""

    def test_row_encoder_shape(self):
        """Feature map (B, 512, 16, 32) -> Encoded grid (B, 512, 16, 32)."""
        model = RowEncoder(input_dim=512, hidden_size=256, max_rows=32)
        model.eval()
        
        B, C, H_prime, W_prime = 2, 512, 16, 32
        v_tilde = torch.randn(B, C, H_prime, W_prime)
        
        with torch.no_grad():
            out = model(v_tilde)
            
        assert out.shape == (B, 512, H_prime, W_prime)

    def test_row_learnable_embeddings_gradients(self):
        """Verifies row_h0 and row_c0 receive non-zero gradients."""
        model = RowEncoder(input_dim=512, hidden_size=256, max_rows=32)
        v_tilde = torch.randn(2, 512, 16, 24, requires_grad=True)
        
        out = model(v_tilde)
        loss = out.sum()
        loss.backward()
        
        assert model.row_h0.grad is not None
        assert model.row_c0.grad is not None
        assert not torch.allclose(model.row_h0.grad[:16], torch.zeros_like(model.row_h0.grad[:16]))
        assert not torch.allclose(model.row_c0.grad[:16], torch.zeros_like(model.row_c0.grad[:16]))


class TestPositionalEncoding:
    """Tests for 2D and 1D sinusoidal positional encodings."""

    def test_2d_pe_shape_and_addition(self):
        """2D PE adds spatial embeddings without changing tensor shape."""
        pe2d = PositionalEncoding2D(d_model=512)
        x = torch.zeros(2, 512, 16, 32)
        
        out = pe2d(x)
        assert out.shape == (2, 512, 16, 32)
        # Should not be all zeros since PE was added
        assert not torch.allclose(out, torch.zeros_like(out))

    def test_2d_pe_spatial_uniqueness(self):
        """Different grid coordinates must have distinct encodings."""
        pe2d = PositionalEncoding2D(d_model=512)
        x = torch.zeros(1, 512, 16, 16)
        out = pe2d(x)
        
        # Position (0, 0) vs (0, 1) vs (1, 0)
        p_00 = out[0, :, 0, 0]
        p_01 = out[0, :, 0, 1]
        p_10 = out[0, :, 1, 0]
        
        assert not torch.allclose(p_00, p_01)
        assert not torch.allclose(p_00, p_10)
        assert not torch.allclose(p_01, p_10)

    def test_1d_pe(self):
        pe1d = PositionalEncoding1D(d_model=256, max_len=100)
        tokens = torch.randn(2, 20, 256)
        out = pe1d(tokens)
        assert out.shape == (2, 20, 256)


class TestFullEncoder:
    """Tests for the master composed Encoder module."""

    @pytest.mark.parametrize("spatial_mode", ["row_lstm", "2d_pe", "both", "none"])
    def test_spatial_encoding_modes(self, spatial_mode):
        """All spatial encoding configurations produce valid (B, S, d_model) shape."""
        encoder = Encoder(
            encoder_type="paper_cnn",
            spatial_encoding=spatial_mode,
            d_model=256,
            row_hidden=256,
        )
        encoder.eval()
        
        B, H, W = 2, 128, 256
        x = torch.randn(B, 1, H, W)
        
        with torch.no_grad():
            features, grid_shape, mask = encoder(x)
            
        H_prime, W_prime = grid_shape
        assert H_prime == 16
        assert W_prime == 32
        assert features.shape == (B, 16 * 32, 256)
        assert mask is None  # no widths passed
        assert not torch.isnan(features).any()
        assert not torch.isinf(features).any()

    def test_gradient_flow_end_to_end(self):
        """Gradients flow back from output features through entire encoder."""
        encoder = Encoder(
            encoder_type="paper_cnn",
            spatial_encoding="row_lstm",
            d_model=256,
        )
        encoder.train()
        
        x = torch.randn(2, 1, 128, 160, requires_grad=True)
        features, _, _ = encoder(x)
        
        loss = features.mean()
        loss.backward()
        
        # Verify input and weights received gradients
        assert x.grad is not None
        assert not torch.allclose(x.grad, torch.zeros_like(x.grad))
        
        for name, param in encoder.named_parameters():
            if param.requires_grad and not name.startswith("row_encoder.row_h0") and not name.startswith("row_encoder.row_c0"):
                assert param.grad is not None, f"Parameter {name} has no gradient"
                assert not torch.isnan(param.grad).any(), f"Parameter {name} has NaN gradient"

    def test_variable_width_batch_processing(self):
        """Encoder processes variable-width batches without crashing."""
        encoder = Encoder(
            encoder_type="paper_cnn",
            spatial_encoding="both",
            d_model=256,
        )
        encoder.eval()
        
        test_widths = [112, 192, 336, 640]
        for w in test_widths:
            x = torch.randn(1, 1, 128, w)
            with torch.no_grad():
                feat, (hp, wp), _ = encoder(x)
            assert feat.shape == (1, hp * wp, 256)
            assert hp == 16
            assert wp == w // 8

    def test_encoder_padding_mask(self):
        """Encoder correctly creates boolean memory key padding mask from widths."""
        encoder = Encoder(encoder_type="paper_cnn", spatial_encoding="none", d_model=256)
        encoder.eval()
        # Batch of 2 images padded to width 256 (W' = 32)
        # Sample 0 has original width 128 (feat_w = 16)
        # Sample 1 has original width 256 (feat_w = 32)
        x = torch.randn(2, 1, 128, 256)
        widths = torch.tensor([128, 256], dtype=torch.long)
        
        with torch.no_grad():
            feat, (hp, wp), mask = encoder(x, widths=widths)
            
        assert mask is not None
        assert mask.shape == (2, hp * wp)
        assert mask.dtype == torch.bool
        
        # Reshape to (2, hp, wp) to inspect spatial grid
        mask_grid = mask.view(2, hp, wp)
        # Sample 0: cols 0..15 should be False (valid), cols 16..31 should be True (padded)
        assert not mask_grid[0, :, :16].any()
        assert mask_grid[0, :, 16:].all()
        # Sample 1: all cols should be False (not padded)
        assert not mask_grid[1].any()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])