"""
CNN Encoder and Spatial Encoding for Math2LaTeX.

Implements:
1. CNNEncoder: Exact 6-layer CNN from Deng et al., ICML 2017 Table 1 (~4.5M parameters)
2. RowEncoder: Bidirectional LSTM per row with learnable row positional embeddings
3. ResNetEncoder: Optional ResNet-18 ablation encoder
4. Encoder: Master composable module combining CNN + spatial encoding + projection
"""

import math
from typing import Tuple, Optional
import torch
import torch.nn as nn
import torchvision.models as models

from model.positional import PositionalEncoding2D


class CNNEncoder(nn.Module):
    """6-layer CNN encoder matching Deng et al., ICML 2017 Table 1.
    
    Architecture (~4.5M parameters):
      Conv1: 64, 3x3, pad 1  -> ReLU -> MaxPool2d (2, 2)
      Conv2: 128, 3x3, pad 1 -> ReLU -> MaxPool2d (2, 2)
      Conv3: 256, 3x3, pad 1 -> BatchNorm2d -> ReLU
      Conv4: 256, 3x3, pad 1 -> ReLU -> MaxPool2d (2, 1) (downsamples height only)
      Conv5: 512, 3x3, pad 1 -> BatchNorm2d -> ReLU -> MaxPool2d (1, 2) (downsamples width only)
      Conv6: 512, 3x3, pad 1 -> BatchNorm2d -> ReLU
      
    For input image of shape (B, 1, 128, W):
      Output feature grid is (B, 512, 16, W // 8).
    """

    def __init__(self, in_channels: int = 1):
        super().__init__()
        
        # Layer 1: Conv1 (64) + Pool1 (2x2)
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Layer 2: Conv2 (128) + Pool2 (2x2)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Layer 3: Conv3 (256) + BN
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.relu3 = nn.ReLU(inplace=True)
        
        # Layer 4: Conv4 (256) + Pool3 (2x1, downsample height only)
        self.conv4 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.relu4 = nn.ReLU(inplace=True)
        self.pool3 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
        
        # Layer 5: Conv5 (512) + BN + Pool4 (1x2, downsample width only)
        self.conv5 = nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1)
        self.bn5 = nn.BatchNorm2d(512)
        self.relu5 = nn.ReLU(inplace=True)
        self.pool4 = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))
        
        # Layer 6: Conv6 (512) + BN
        self.conv6 = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)
        self.bn6 = nn.BatchNorm2d(512)
        self.relu6 = nn.ReLU(inplace=True)
        
        self.out_channels = 512
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through CNN.
        
        Args:
            x: Input grayscale images of shape (B, 1, H, W).
            
        Returns:
            Feature grid tensor of shape (B, 512, H', W').
        """
        # Block 1
        x = self.pool1(self.relu1(self.conv1(x)))
        # Block 2
        x = self.pool2(self.relu2(self.conv2(x)))
        # Block 3
        x = self.relu3(self.bn3(self.conv3(x)))
        # Block 4 (downsamples height only)
        x = self.pool3(self.relu4(self.conv4(x)))
        # Block 5 (downsamples width only)
        x = self.pool4(self.relu5(self.bn5(self.conv5(x))))
        # Block 6
        x = self.relu6(self.bn6(self.conv6(x)))
        
        return x


class RowEncoder(nn.Module):
    """Bidirectional LSTM along each row of the feature grid.
    
    Grounded in Deng et al., Section 3.1:
    Runs a Bi-LSTM along horizontal width sequence for each row r in H'.
    Each row r has a trainable initial hidden state (h_0^(r), c_0^(r)) acting
    as the row's positional embedding.
    
    Fully vectorized across (B * H') rows without Python loops.
    
    Args:
        input_dim: Input channel dimension from CNN (default 512).
        hidden_size: Hidden dimension of Bi-LSTM per direction (default 256 -> outputs 512).
        max_rows: Maximum number of rows supported (default 32, input height 128 gives 16 rows).
    """

    def __init__(
        self,
        input_dim: int = 512,
        hidden_size: int = 256,
        max_rows: int = 32,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.max_rows = max_rows
        self.out_dim = hidden_size * 2
        
        self.bi_lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        
        # Learnable initial states per row: shape (max_rows, 2, hidden_size)
        # 2 corresponds to num_directions (forward, backward)
        self.row_h0 = nn.Parameter(torch.empty(max_rows, 2, hidden_size))
        self.row_c0 = nn.Parameter(torch.empty(max_rows, 2, hidden_size))
        
        nn.init.normal_(self.row_h0, std=0.02)
        nn.init.normal_(self.row_c0, std=0.02)

    def forward(self, v_tilde: torch.Tensor) -> torch.Tensor:
        """Run Bi-LSTM across each row of the feature map.
        
        Args:
            v_tilde: Feature grid tensor of shape (B, C, H', W').
            
        Returns:
            Encoded feature grid of shape (B, out_dim, H', W') where out_dim = 2 * hidden_size.
        """
        B, C, H_prime, W_prime = v_tilde.shape
        
        if H_prime > self.max_rows:
            raise ValueError(
                f"Feature height {H_prime} exceeds max_rows {self.max_rows} configured in RowEncoder."
            )
        
        # Reshape to treat each (batch, row) as an independent sequence of length W'
        # (B, C, H', W') -> (B, H', W', C) -> (B * H', W', C)
        x_rows = v_tilde.permute(0, 2, 3, 1).contiguous().view(B * H_prime, W_prime, C)
        
        # Select initial states for the first H' rows:
        # row_h0[:H_prime] has shape (H', 2, hidden_size)
        # Expand across batch B: (B, H', 2, hidden_size) -> permute & reshape to (2, B * H', hidden_size)
        h0 = (
            self.row_h0[:H_prime]
            .unsqueeze(0)
            .expand(B, H_prime, 2, self.hidden_size)
            .permute(2, 0, 1, 3)
            .contiguous()
            .view(2, B * H_prime, self.hidden_size)
        )
        c0 = (
            self.row_c0[:H_prime]
            .unsqueeze(0)
            .expand(B, H_prime, 2, self.hidden_size)
            .permute(2, 0, 1, 3)
            .contiguous()
            .view(2, B * H_prime, self.hidden_size)
        )
        
        # Forward through Bi-LSTM: output shape is (B * H', W', 2 * hidden_size)
        lstm_out, _ = self.bi_lstm(x_rows, (h0, c0))
        
        # Reshape back to (B, out_dim, H', W')
        # (B * H', W', 2 * hidden_size) -> (B, H', W', out_dim) -> (B, out_dim, H', W')
        out = (
            lstm_out.view(B, H_prime, W_prime, self.out_dim)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        return out


class ResNetEncoder(nn.Module):
    """ResNet-18 feature encoder (ablation against custom CNN).
    
    Modifies standard ResNet-18:
    - 1 input channel instead of 3
    - Adjusted strides to preserve spatial resolution suitable for math expressions
    """

    def __init__(self, in_channels: int = 1, pretrained: bool = False):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        base = models.resnet18(weights=weights)
        
        # Adapt first conv to 1 channel
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if pretrained:
            with torch.no_grad():
                self.conv1.weight.copy_(base.conv1.weight.mean(dim=1, keepdim=True))
                
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1  # 64 channels
        self.layer2 = base.layer2  # 128 channels
        self.layer3 = base.layer3  # 256 channels
        self.layer4 = base.layer4  # 512 channels
        self.out_channels = 512

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


class Encoder(nn.Module):
    """Composed visual encoder for Math2LaTeX.
    
    Flow:
      Input (B, 1, H, W)
      -> CNN (paper Table 1 or ResNet ablation) -> (B, C_cnn, H', W')
      -> Spatial Encoding (row_lstm / 2d_pe / both / none) -> (B, C_enc, H', W')
      -> Project & LayerNorm -> (B, d_model, H', W')
      -> Flatten -> (B, H'*W', d_model)
      
    Args:
        encoder_type: 'paper_cnn' (default) or 'resnet18'
        spatial_encoding: 'row_lstm' (default), '2d_pe', 'both', or 'none'
        d_model: Output embedding dimension expected by Transformer decoder (default 256)
        row_hidden: Hidden size for RowEncoder Bi-LSTM (default 256 -> 512 output)
        dropout: Feature dropout rate (default 0.1)
    """

    def __init__(
        self,
        encoder_type: str = "paper_cnn",
        spatial_encoding: str = "row_lstm",
        d_model: int = 256,
        row_hidden: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder_type = encoder_type
        self.spatial_encoding = spatial_encoding
        self.d_model = d_model
        
        # 1. Base Backbone
        if encoder_type == "paper_cnn":
            self.cnn = CNNEncoder(in_channels=1)
            cnn_dim = self.cnn.out_channels
        elif encoder_type == "resnet18":
            self.cnn = ResNetEncoder(in_channels=1, pretrained=False)
            cnn_dim = self.cnn.out_channels
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}")
        
        # 2. Spatial Encoding components
        curr_dim = cnn_dim
        if spatial_encoding in ("row_lstm", "both"):
            self.row_encoder = RowEncoder(
                input_dim=curr_dim,
                hidden_size=row_hidden,
            )
            curr_dim = self.row_encoder.out_dim
        else:
            self.row_encoder = None
            
        if spatial_encoding in ("2d_pe", "both"):
            self.pe_2d = PositionalEncoding2D(d_model=curr_dim)
        else:
            self.pe_2d = None
            
        # 3. Projection to Transformer d_model
        self.proj = nn.Linear(curr_dim, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, widths: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Tuple[int, int], Optional[torch.Tensor]]:
        """Forward pass.
        
        Args:
            x: Input image tensor of shape (B, 1, H, W).
            widths: Optional (B,) tensor of original pixel widths before padding.
            
        Returns:
            Tuple of:
              - features: Encoded grid flattened to (B, S, d_model), where S = H' * W'
              - grid_shape: (H', W') spatial tuple for downstream attention / coverage
              - mask: (B, S) bool tensor where True = padded position (or None if widths is None)
        """
        # Step 1: CNN feature extraction -> (B, 512, H', W')
        feat = self.cnn(x)
        
        # Step 2: Row Bi-LSTM if enabled
        if self.row_encoder is not None:
            feat = self.row_encoder(feat)
            
        # Step 3: 2D Sinusoidal Positional Encoding if enabled
        if self.pe_2d is not None:
            feat = self.pe_2d(feat)
            
        B, C, H_prime, W_prime = feat.shape
        grid_shape = (H_prime, W_prime)
        
        # Step 4: Permute & project to d_model
        # (B, C, H', W') -> (B, H', W', C) -> (B, H'*W', C)
        feat_flat = feat.permute(0, 2, 3, 1).contiguous().view(B, H_prime * W_prime, C)
        
        # Step 5: Linear projection, LayerNorm & Dropout
        out = self.dropout(self.norm(self.proj(feat_flat)))
        
        # Step 6: Memory key padding mask for downstream attention
        mask = None
        if widths is not None:
            feat_widths = widths // 8
            cols = torch.arange(W_prime, device=x.device).unsqueeze(0).expand(B, W_prime)
            col_mask = cols >= feat_widths.unsqueeze(1)  # (B, W') True = padded
            mask = col_mask.unsqueeze(1).expand(B, H_prime, W_prime).reshape(B, H_prime * W_prime)
        
        return out, grid_shape, mask