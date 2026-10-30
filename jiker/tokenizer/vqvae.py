"""
Mô hình Multiscale VQ-VAE cho Jiker.
Kiến trúc bất đối xứng:
- Encoder: 0-layer (chỉ embedding lookup + GroupNorm không có trọng số học).
- Quantizer: Multiscale Residual VQ.
- Decoder: 1 Transformer block siêu nhẹ giải mã latent z_hat thành phân phối token.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
from .quantizer import MultiscaleResidualVectorQuantizer

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


class TransformerBlock(nn.Module):
    """Một block transformer chuẩn với SDPA (Flash Attention tương thích)."""
    def __init__(self, dim: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv_proj = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

        self.norm2 = RMSNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim, bias=False),
            nn.GELU(),
            nn.Linear(4 * dim, dim, bias=False),
            nn.Dropout(dropout),
        )
        self.dropout = dropout

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
        B, L, C = x.shape
        h = self.norm1(x)
        
        # Self Attention
        qkv = self.qkv_proj(h).view(B, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, L, C)
        x = x + self.out_proj(attn_out)

        # Feed Forward
        x = x + self.mlp(self.norm2(x))
        return x


class MultiscaleVQVAE(nn.Module):
    def __init__(
        self,
        vocab_size: int = 4096,
        target_length: int = 64,
        embed_dim: int = 256,
        levels: List[int] = None,
        codebook_size: int = 2048,
        commitment_cost: float = 0.25,
        ema_decay: float = 0.99,
        nested_dropout: float = 0.5,
        groupnorm_groups: int = 8,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.target_length = target_length
        self.embed_dim = embed_dim
        self.levels = levels or [1, 4, 8, 16, 24, 32, 48, 64]

        # Encoder: Giữ kiến trúc 0-layer (wte + wpe) theo thiết kế Stanford NCM
        # affine=False trong GroupNorm để tránh bùng nổ scale khi tính khoảng cách latent
        self.wte = nn.Embedding(vocab_size, embed_dim)
        self.wpe = nn.Embedding(target_length, embed_dim)
        self.pre_quant_norm = nn.GroupNorm(groupnorm_groups, embed_dim, affine=False)

        # Bộ lượng tử hóa đa tỉ lệ với EMA codebook và Nested Dropout
        self.vq = MultiscaleResidualVectorQuantizer(
            embed_dim=embed_dim,
            levels=self.levels,
            codebook_size=codebook_size,
            commitment_cost=commitment_cost,
            ema_decay=ema_decay,
            nested_dropout=nested_dropout,
        )

        # Decoder chỉ dùng 1 block transformer siêu nhẹ để giảm độ trễ tối đa trên di động
        self.decoder_block = TransformerBlock(dim=embed_dim, n_heads=4)
        self.ln_out = RMSNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size, bias=False)

    def _encode_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Đưa token IDs sang biểu diễn liên tục (Continuous latent z)."""
        B, L = token_ids.shape
        pos = torch.arange(L, device=token_ids.device).unsqueeze(0)
        z = self.wte(token_ids) + self.wpe(pos)
        
        # GroupNorm trên chiều channels
        z = self.pre_quant_norm(z.transpose(1, 2)).transpose(1, 2)
        return z

    def decode(self, z_hat: torch.Tensor) -> torch.Tensor:
        """Từ biểu diễn liên tục z_hat giải mã thành phân phối logits token."""
        h = self.decoder_block(z_hat)
        h = self.ln_out(h)
        logits = self.head(h)
        return logits

    def encode(self, token_ids: torch.Tensor) -> List[torch.Tensor]:
        """Từ văn bản mã hóa thành chuỗi các mã rời rạc ở K tầng."""
        z = self._encode_tokens(token_ids)
        return self.vq.z_to_idx(z)

    def forward(self, token_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """
        Huấn luyện End-to-End VQ-VAE:
        token_ids -> z -> RVQ quantize -> z_hat -> decode -> logits
        """
        z = self._encode_tokens(token_ids)
        z_hat, vq_loss, indices = self.vq(z)
        logits = self.decode(z_hat)
        return logits, vq_loss, indices
