"""
Full Math2LaTeX model — wires Encoder + Decoder into one nn.Module.

Provides:
- Math2LaTeX: End-to-end model for training (teacher forcing) and inference.
  Accepts raw images (B, 1, H, W) and target token sequences (B, T),
  returns per-step vocabulary logits (B, T, vocab_size).

All hyperparameters are read from configs/train_config.yaml at
training time; constructor kwargs mirror those config keys.
"""

from typing import Optional, Tuple, Dict, Any

import torch
import torch.nn as nn

from model.encoder import Encoder
from model.decoder import LaTeXDecoder
from data.vocab import PAD_ID, SOS_ID, EOS_ID


class Math2LaTeX(nn.Module):
    """End-to-end image-to-LaTeX model.

    Architecture:
      Image (B, 1, H, W)
        → Encoder  (CNN + Row-LSTM + optional 2D-PE)  → memory (B, S, d_model), mask
        → Decoder  (Transformer, causal + cross-attn) → logits (B, T, vocab_size)

    Args:
        vocab_size:        Total vocabulary size including special tokens.
        encoder_type:      'paper_cnn' or 'resnet18' (default 'paper_cnn').
        spatial_encoding:  'row_lstm', '2d_pe', 'both', or 'none'.
        d_model:           Shared embedding dimension (default 256).
        nhead:             Transformer attention heads (default 8).
        num_layers:        Transformer decoder layers (default 3).
        d_ff:              Feed-forward hidden size (default 1024).
        row_hidden:        Bi-LSTM hidden size per direction (default 256).
        dropout:           Dropout rate (default 0.3).
        max_seq_len:       Maximum target sequence length (default 200).
        pad_id:            PAD token id (default 0).
        sos_id:            SOS token id (default 1).
        eos_id:            EOS token id (default 2).
    """

    def __init__(
        self,
        vocab_size: int,
        encoder_type: str = "paper_cnn",
        spatial_encoding: str = "row_lstm",
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 3,
        d_ff: int = 1024,
        row_hidden: int = 256,
        dropout: float = 0.3,
        max_seq_len: int = 200,
        pad_id: int = PAD_ID,
        sos_id: int = SOS_ID,
        eos_id: int = EOS_ID,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.pad_id = pad_id
        self.sos_id = sos_id
        self.eos_id = eos_id
        self.max_seq_len = max_seq_len

        # Encoder
        self.encoder = Encoder(
            encoder_type=encoder_type,
            spatial_encoding=spatial_encoding,
            d_model=d_model,
            row_hidden=row_hidden,
            dropout=dropout,
        )

        # Decoder
        self.decoder = LaTeXDecoder(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            d_ff=d_ff,
            dropout=dropout,
            max_seq_len=max_seq_len,
            pad_id=pad_id,
        )

    # ------------------------------------------------------------------
    # Forward (training — teacher forcing)
    # ------------------------------------------------------------------

    def forward(
        self,
        images: torch.Tensor,
        tgt_ids: torch.Tensor,
        widths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """Teacher-forced forward pass for training.

        Args:
            images:  Input images, shape (B, 1, H, W).
            tgt_ids: Target token ids (shifted right, includes SOS,
                     excludes final EOS), shape (B, T).
            widths:  Optional (B,) tensor of original pixel widths before padding.

        Returns:
            Tuple of:
              - logits: (B, T, vocab_size) — raw scores for each position.
              - grid_shape: (H', W') from encoder, useful for coverage / visualisation.
        """
        # Encode image → memory (B, S, d_model), grid_shape (H', W'), mem_mask (B, S)
        memory, grid_shape, mem_mask = self.encoder(images, widths=widths)

        # Decode with teacher forcing & memory key padding mask
        logits = self.decoder(tgt_ids, memory, memory_key_padding_mask=mem_mask)

        return logits, grid_shape

    # ------------------------------------------------------------------
    # Encode-only (for inference)
    # ------------------------------------------------------------------

    def encode(
        self,
        images: torch.Tensor,
        widths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[int, int], Optional[torch.Tensor]]:
        """Run encoder only. Used by inference / greedy decode.

        Args:
            images: (B, 1, H, W)
            widths: Optional (B,) tensor of original image widths.

        Returns:
            Tuple of (memory, grid_shape, mem_mask).
        """
        return self.encoder(images, widths=widths)

    # ------------------------------------------------------------------
    # Greedy decode (convenience method)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def greedy_decode(
        self,
        images: torch.Tensor,
        max_len: Optional[int] = None,
        widths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Greedy autoregressive decoding.

        Safely preserves training mode state using try/finally.
        Blocks special tokens (PAD, SOS) from being generated.

        Args:
            images:  (B, 1, H, W).
            max_len: Maximum decoding steps (defaults to self.max_seq_len).
            widths:  Optional (B,) tensor of original image widths.

        Returns:
            generated: (B, T_gen) tensor of token ids including SOS.
        """
        if max_len is None:
            max_len = self.max_seq_len

        was_training = self.training
        self.eval()

        try:
            B = images.size(0)
            device = images.device

            # Encode once with memory padding mask
            memory, _, mem_mask = self.encode(images, widths=widths)

            # Start with SOS
            generated = torch.full(
                (B, 1), self.sos_id, dtype=torch.long, device=device
            )

            # Track which sequences have finished (hit EOS)
            finished = torch.zeros(B, dtype=torch.bool, device=device)

            for _ in range(max_len):
                logits = self.decoder.decode_step(
                    generated, memory, memory_key_padding_mask=mem_mask
                )  # (B, V)

                # Block special tokens (PAD and SOS) from being emitted
                logits[:, [self.pad_id, self.sos_id]] = float("-inf")
                next_token = logits.argmax(dim=-1)  # (B,)

                # Replace next token with PAD for already-finished sequences
                next_token = next_token.masked_fill(finished, self.pad_id)

                generated = torch.cat(
                    [generated, next_token.unsqueeze(1)], dim=1
                )

                # Update finished mask
                finished = finished | (next_token == self.eos_id)

                # Early exit if all sequences have finished
                if finished.all():
                    break

            return generated
        finally:
            self.train(was_training)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def count_parameters(self) -> Dict[str, int]:
        """Count trainable parameters per component."""
        enc_params = sum(
            p.numel() for p in self.encoder.parameters() if p.requires_grad
        )
        dec_params = sum(
            p.numel() for p in self.decoder.parameters() if p.requires_grad
        )
        total = enc_params + dec_params
        return {
            "encoder": enc_params,
            "decoder": dec_params,
            "total": total,
        }

    @classmethod
    def from_config(cls, config: Dict[str, Any], vocab_size: int) -> "Math2LaTeX":
        """Construct model from a config dict (matches train_config.yaml structure).

        Strictly validates that required keys exist to avoid silent fallback bugs.

        Args:
            config: Parsed YAML config dict with 'model' section.
            vocab_size: Vocabulary size.

        Returns:
            Math2LaTeX model instance.
        """
        if "model" not in config:
            raise KeyError("Config missing 'model' section.")
        mc = config["model"]

        required_keys = [
            "encoder_type",
            "spatial_encoding",
            "d_model",
            "nhead",
            "num_layers",
            "d_ff",
            "row_encoder_hidden",
            "dropout",
            "max_seq_len",
        ]
        missing = [k for k in required_keys if k not in mc]
        if missing:
            raise KeyError(f"Config 'model' section missing required keys: {missing}")

        return cls(
            vocab_size=vocab_size,
            encoder_type=mc["encoder_type"],
            spatial_encoding=mc["spatial_encoding"],
            d_model=mc["d_model"],
            nhead=mc["nhead"],
            num_layers=mc["num_layers"],
            d_ff=mc["d_ff"],
            row_hidden=mc["row_encoder_hidden"],
            dropout=mc["dropout"],
            max_seq_len=mc["max_seq_len"],
        )