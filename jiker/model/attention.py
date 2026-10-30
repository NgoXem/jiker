"""
Cơ chế Attention tối ưu cho Next-Concept Modeling:
- RoPE (Rotary Position Embeddings)
- RMSNorm
- Block-Diagonal Attention Mask (cho phép mỗi tầng nhìn thấy Prompt Prefix và chính nó, tránh leak tương lai)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


def precompute_rope_freqs(head_dim: int, max_seq_len: int = 2048, theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tính trước tần số sin/cos cho RoPE."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    cos = freqs.cos()
    sin = freqs.sin()
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    Áp dụng RoPE lên tensor q hoặc k:
    x shape: (B, num_heads, seq_len, head_dim)
    """
    seq_len = x.shape[2]
    head_dim = x.shape[3]
    cos = cos[:seq_len, :].unsqueeze(0).unsqueeze(0).to(x.device) # (1, 1, seq_len, head_dim // 2)
    sin = sin[:seq_len, :].unsqueeze(0).unsqueeze(0).to(x.device)

    x1 = x[..., :head_dim // 2]
    x2 = x[..., head_dim // 2:]

    # RoPE rotation: [x1 * cos - x2 * sin, x1 * sin + x2 * cos]
    rx1 = x1 * cos - x2 * sin
    rx2 = x1 * sin + x2 * cos
    return torch.cat([rx1, rx2], dim=-1)


def build_ncm_attention_mask(
    prefix_len: int,
    levels: List[int],
    device: torch.device
) -> torch.Tensor:
    """
    Tạo ma trận Block-Diagonal Attention Mask cho NCM.
    Tổng chiều dài: S = prefix_len + sum(levels)
    Quy tắc:
    - Prompt Prefix (0..P-1) chú ý đến toàn bộ Prefix.
    - Từng khối Level k chú ý đến toàn bộ Prefix VÀ chú ý đến chính nó.
    - Không chú ý đến các Level khác (Block-Diagonal).
    """
    total_len = prefix_len + sum(levels)
    mask = torch.full((total_len, total_len), float('-inf'), device=device)

    # Prefix attend đầy đủ lên chính nó
    if prefix_len > 0:
        mask[:prefix_len, :prefix_len] = 0.0

    # Mỗi block tầng k attend vào prefix và nội tại block đó, tách biệt với các tầng khác
    curr_offset = prefix_len
    for l_k in levels:
        if prefix_len > 0:
            mask[curr_offset : curr_offset + l_k, :prefix_len] = 0.0
        mask[curr_offset : curr_offset + l_k, curr_offset : curr_offset + l_k] = 0.0
        curr_offset += l_k

    return mask.unsqueeze(0).unsqueeze(0) # (1, 1, S, S)


class NCMTransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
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

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        B, S, C = x.shape
        h = self.norm1(x)

        qkv = self.qkv_proj(h).view(B, S, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        if rope_cos is not None and rope_sin is not None:
            q = apply_rope(q, rope_cos, rope_sin)
            k = apply_rope(k, rope_cos, rope_sin)

        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, S, C)
        x = x + self.out_proj(attn_out)

        x = x + self.mlp(self.norm2(x))
        return x
