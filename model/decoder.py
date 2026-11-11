"""
Transformer Decoder for Math2LaTeX.

Implements:
1. LaTeXDecoder: Autoregressive Transformer decoder with:
   - Token embedding (scaled by √d_model) + 1D sinusoidal positional encoding
   - N x TransformerDecoderLayer (masked self-attn + cross-attn + FFN)
   - Final linear projection → vocab logits (weight-tied with embedding)

Architecture follows Deng et al., ICML 2017 §3 with a Transformer
backend (d_model=256, nhead=8, num_layers=3, d_ff=1024).

NOTE: This uses nn.TransformerDecoder which cannot return per-head
cross-attention weights or do KV caching. Good enough for Phase 3
(overfit gate). Will be replaced with custom layers before Phase 3.5
(coverage attention) and Phase 4 (fast beam search).
"""

import math
from typing import Optional

import torch
import torch.nn as nn

from model.positional import PositionalEncoding1D
from data.vocab import PAD_ID


class LaTeXDecoder(nn.Module):
    """Autoregressive Transformer decoder for LaTeX token generation.

    Takes encoder memory (B, S, d_model) and partial token sequences,
    produces per-step logits over the vocabulary.

    Args:
        vocab_size:  Total vocabulary size (including special tokens).
        d_model:     Embedding / model dimension (default 256).
        nhead:       Number of attention heads (default 8).
        num_layers:  Number of TransformerDecoderLayer stacks (default 3).
        d_ff:        Feed-forward hidden dimension (default 1024).
        dropout:     Dropout rate (default 0.3).
        max_seq_len: Maximum target sequence length for 1D PE (default 200).
                     PE is built with +16 margin to avoid edge-case shape errors.
        pad_id:      Padding token ID used to build key-padding masks.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 3,
        d_ff: int = 1024,
        dropout: float = 0.3,
        max_seq_len: int = 200,
        pad_id: int = PAD_ID,
    ):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.max_seq_len = max_seq_len
        self._embed_scale = math.sqrt(d_model)

        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)

        # 1D sinusoidal positional encoding — built with margin so
        # max_decode_len or SOS+label never exceeds the buffer.
        self.pos_encoding = PositionalEncoding1D(
            d_model=d_model,
            max_len=max_seq_len + 16,
            dropout=dropout,
        )

        # Transformer decoder stack
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,  # (B, T, C) convention throughout
            norm_first=True,   # Pre-LN for training stability
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer=decoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )

        # Output projection to vocabulary logits
        self.output_proj = nn.Linear(d_model, vocab_size)

        # Weight tying: share embedding ↔ output projection weights
        # (standard practice; reduces parameters and improves generalisation)
        self.output_proj.weight = self.token_embedding.weight

        self._init_weights()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        # Fix #1: init std = d_model^{-0.5} so that after the √d_model
        # scaling the embedded vectors have unit-variance entries,
        # matching the ±1 range of the sinusoidal PE.
        nn.init.normal_(self.token_embedding.weight, std=self.d_model ** -0.5)
        # Zero padding embedding row
        with torch.no_grad():
            self.token_embedding.weight[self.pad_id].fill_(0.0)
        nn.init.zeros_(self.output_proj.bias)

    # ------------------------------------------------------------------
    # Mask helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        """Upper-triangular causal mask for masked self-attention.

        Returns a (T, T) bool tensor where True = position is masked out.
        """
        return torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=device),
            diagonal=1,
        )

    def _padding_mask(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Build key-padding mask from PAD tokens.

        Returns (B, T) bool tensor — True where token is PAD (ignored).
        """
        return token_ids == self.pad_id

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        tgt_ids: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Teacher-forced forward pass for training.

        Args:
            tgt_ids:  Target token ids, shape (B, T).
                      Should be the full sequence including SOS, excluding EOS
                      (shifted-right targets).
            memory:   Encoder output, shape (B, S, d_model).
            memory_key_padding_mask:
                      Optional bool mask (B, S) — True = ignore that
                      encoder position (e.g. padding from variable widths).

        Returns:
            logits: Raw (unnormalised) scores, shape (B, T, vocab_size).
        """
        T = tgt_ids.size(1)
        device = tgt_ids.device

        assert T <= self.max_seq_len + 16, (
            f"Target length {T} exceeds PE buffer "
            f"(max_seq_len={self.max_seq_len} + 16 margin). "
            f"Filter long sequences at the dataset level."
        )

        # 1. Embed tokens, scale by √d_model, then add PE
        # Fix #1: Without scaling, embeddings (std ≈ 0.06) get drowned
        # by sinusoidal PE (values ±1). The scale brings them to ±1 too.
        tgt = self.token_embedding(tgt_ids) * self._embed_scale  # (B, T, d_model)
        tgt = self.pos_encoding(tgt)                             # + PE + dropout

        # 2. Build masks
        causal_mask = self._causal_mask(T, device)          # (T, T)
        tgt_key_padding_mask = self._padding_mask(tgt_ids)  # (B, T)

        # 3. Transformer decoder
        out = self.transformer_decoder(
            tgt=tgt,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )  # (B, T, d_model)

        # 4. Project to vocabulary
        logits = self.output_proj(out)  # (B, T, vocab_size)
        return logits

    # ------------------------------------------------------------------
    # Autoregressive decoding helpers
    # ------------------------------------------------------------------

    def decode_step(
        self,
        tgt_ids: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Single autoregressive step — returns logits for the last position only.

        Re-runs the full prefix each call (no KV cache in nn.TransformerDecoder).
        O(T²) per step; acceptable for Phase 3, replaced with cached version
        in Phase 3.5.

        Args:
            tgt_ids: Tokens generated so far, shape (B, t).
            memory:  Encoder output, shape (B, S, d_model).

        Returns:
            logits: Shape (B, vocab_size) for the next token position.
        """
        logits = self.forward(tgt_ids, memory, memory_key_padding_mask)
        return logits[:, -1, :]  # (B, vocab_size)