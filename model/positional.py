"""
2D and 1D Positional Encodings for Math2LaTeX.

Provides:
- PositionalEncoding2D: 2D sinusoidal coordinate embeddings for feature grids (H', W')
- PositionalEncoding1D: 1D sinusoidal sequence embeddings for tokens
"""

import math
import torch
import torch.nn as nn


class PositionalEncoding2D(nn.Module):
    """2D Sinusoidal Positional Encoding for 2D spatial feature grids.
    
    Splits the embedding dimension D into two halves:
    - D // 2 channels encode the vertical (row / y) position
    - D // 2 channels encode the horizontal (col / x) position
    
    Concatenates [pe_y, pe_x] to form the full D-dimensional encoding.
    Works dynamically for any (H, W) without fixed maximum grid sizes.
    
    Args:
        d_model: Total feature dimension (must be even).
        temperature: Temperature factor for frequency scaling (default 10000.0).
    """

    def __init__(self, d_model: int = 512, temperature: float = 10000.0):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be divisible by 2 for 2D PE, got {d_model}")
        
        self.d_model = d_model
        self.d_half = d_model // 2
        self.temperature = temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute and add 2D positional encoding to input tensor.
        
        Args:
            x: Feature tensor of shape (B, C, H, W) where C == d_model,
               or (B, H*W, C) if already flattened.
               
        Returns:
            Tensor of the same shape with 2D positional encoding added.
        """
        is_4d = x.dim() == 4
        if is_4d:
            B, C, H, W = x.shape
        else:
            raise ValueError(
                f"Expected 4D tensor (B, C, H, W) for PositionalEncoding2D, got shape {x.shape}"
            )
        
        device = x.device
        dtype = x.dtype
        
        # Dim allocation for y and x
        d_y = self.d_half
        d_x = self.d_model - self.d_half  # handles edge cases where d_model is not multiple of 4
        
        # 1D encodings for Y (H) and X (W)
        y_pos = torch.arange(H, device=device, dtype=dtype).unsqueeze(1)  # (H, 1)
        x_pos = torch.arange(W, device=device, dtype=dtype).unsqueeze(1)  # (W, 1)
        
        # Division frequencies
        div_y = torch.exp(
            torch.arange(0, d_y, 2, device=device, dtype=dtype)
            * (-math.log(self.temperature) / d_y)
        )
        div_x = torch.exp(
            torch.arange(0, d_x, 2, device=device, dtype=dtype)
            * (-math.log(self.temperature) / d_x)
        )
        
        # Compute sinusoidal components
        pe_y = torch.zeros(H, d_y, device=device, dtype=dtype)
        pe_y[:, 0::2] = torch.sin(y_pos * div_y)
        pe_y[:, 1::2] = torch.cos(y_pos * div_y)
        
        pe_x = torch.zeros(W, d_x, device=device, dtype=dtype)
        pe_x[:, 0::2] = torch.sin(x_pos * div_x)
        pe_x[:, 1::2] = torch.cos(x_pos * div_x)
        
        # Broadcast across grid: (H, W, d_y) and (H, W, d_x)
        pe_y = pe_y.unsqueeze(1).expand(H, W, d_y)
        pe_x = pe_x.unsqueeze(0).expand(H, W, d_x)
        
        # Concatenate along channel dimension: (H, W, C) -> (1, C, H, W)
        pe = torch.cat([pe_y, pe_x], dim=-1).permute(2, 0, 1).unsqueeze(0)
        
        return x + pe


class PositionalEncoding1D(nn.Module):
    """Standard 1D Sinusoidal Positional Encoding for sequence decoders.
    
    Args:
        d_model: Embedding dimension.
        max_len: Maximum sequence length precomputed.
        dropout: Dropout rate applied to embeddings.
    """

    def __init__(self, d_model: int = 256, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add 1D positional encoding.
        
        Args:
            x: Tensor of shape (B, T, d_model)
            
        Returns:
            Tensor of shape (B, T, d_model) with positional encoding added.
        """
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)