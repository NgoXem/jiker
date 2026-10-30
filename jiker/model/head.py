"""
Tied Codebook Head:
Tính toán logit phân phối mã rời rạc dựa trên khoảng cách Euclidean nghịch đảo với chính vector codebook.
Tiết kiệm bộ nhớ RAM trên điện thoại và giữ kích thước trọng số cực nhỏ.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class TiedCodebookHead(nn.Module):
    def __init__(self, hidden_dim: int, codebook: torch.Tensor, learn_scale: bool = True):
        """
        hidden_dim: Chiều không gian của Transformer (C)
        codebook: Tensor trọng số của tầng k trong VQ-VAE (V, d)
        """
        super().__init__()
        V, d = codebook.shape
        self.codebook_size = V
        self.embed_dim = d
        self.proj = nn.Linear(hidden_dim, d, bias=False)

        # Đăng ký codebook làm buffer cố định (không tốn gradient)
        self.register_buffer("E", codebook.detach().clone(), persistent=False)
        
        # Bình phương độ dài vector: ||E_i||^2
        E_sq = (codebook.detach() ** 2).sum(-1)
        self.register_buffer("E_sq", E_sq, persistent=False)
        self.register_buffer("d_scale", E_sq.mean().clamp(min=1e-12), persistent=False)

        # Tham số nhiệt độ học được (learned temperature)
        self.log_inv_T = nn.Parameter(torch.tensor(0.0)) if learn_scale else torch.tensor(0.0)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        h: (B, L_k, hidden_dim)
        Trả về: logits (B, L_k, codebook_size)
        """
        z = self.proj(h) # (B, L_k, d)
        
        # logit = (2 * z @ E^T - ||E||^2) / d_scale * exp(log_inv_T)
        neg_d2 = (2.0 * (z @ self.E.t()) - self.E_sq) / self.d_scale
        scale = torch.exp(self.log_inv_T) if isinstance(self.log_inv_T, nn.Parameter) else 1.0
        logits = neg_d2 * scale
        return logits
