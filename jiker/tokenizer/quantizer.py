"""
Bộ lượng tử hóa vector thặng dư đa tỉ lệ (Multiscale Residual Vector Quantizer - RVQ).
Triển khai kỹ thuật của Stanford NCM:
- Nested Dropout ép các tầng thô (Level 0-2) học biểu diễn ý niệm/cảm xúc (Concept).
- Cập nhật Codebook bằng EMA (Exponential Moving Average) ổn định.
- Phi 1D Residual Convolution làm mượt các bước nội suy (Upsampling/Downsampling).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

class Phi(nn.Module):
    """Mạng tích chập phần dư 1D sau khi phóng to tỉ lệ (Upsampling)."""
    def __init__(self, embed_dim: int, ratio: float = 0.5):
        super().__init__()
        self.conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1)
        self.ratio = ratio

    def forward(self, h_blc: torch.Tensor) -> torch.Tensor:
        # Chuyển (Batch, Length, Channels) -> (Batch, Channels, Length)
        h_bcl = h_blc.transpose(1, 2)
        out = (1.0 - self.ratio) * h_bcl + self.ratio * self.conv(h_bcl)
        return out.transpose(1, 2)


class MultiscaleResidualVectorQuantizer(nn.Module):
    def __init__(
        self,
        embed_dim: int = 256,
        levels: List[int] = None,
        codebook_size: int = 2048,
        commitment_cost: float = 0.25,
        ema_decay: float = 0.99,
        nested_dropout: float = 0.5,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.levels = levels or [1, 4, 8, 16, 24, 32, 48, 64]
        self.num_levels = len(self.levels)
        self.target_length = self.levels[-1]
        self.codebook_size = codebook_size
        self.commitment_cost = commitment_cost
        self.ema_decay = ema_decay
        self.nested_dropout = nested_dropout

        # Danh sách các bảng mã (Codebooks) rời rạc cho từng tầng
        self.embeddings = nn.ModuleList([
            nn.Embedding(codebook_size, embed_dim) for _ in range(self.num_levels)
        ])
        
        # Khởi tạo trọng số codebook chuẩn và ngắt gradient trực tiếp (cập nhật qua EMA)
        for emb in self.embeddings:
            nn.init.normal_(emb.weight, std=0.02)
            emb.weight.requires_grad_(False)

        # Buffer theo dõi cụm cho EMA
        for i in range(self.num_levels):
            self.register_buffer(f"ema_cluster_size_{i}", torch.ones(codebook_size))
            self.register_buffer(f"ema_weight_{i}", self.embeddings[i].weight.data.clone())

        # Mạng Phi làm mượt cho từng tầng
        self.phi_blocks = nn.ModuleList([Phi(embed_dim) for _ in range(self.num_levels)])

    def _down_to_level(self, z_blc: torch.Tensor, target_len: int) -> torch.Tensor:
        """Thu nhỏ độ dài chuỗi biểu diễn (Downsampling bằng nội suy diện tích - area)."""
        if z_blc.size(1) == target_len:
            return z_blc
        z_bcl = z_blc.transpose(1, 2)
        out = F.interpolate(z_bcl, size=(target_len,), mode="area")
        return out.transpose(1, 2)

    def _up_to_full(self, q_blc: torch.Tensor, target_len: int) -> torch.Tensor:
        """Phóng đại độ dài chuỗi biểu diễn lên kích thước tối đa L (Linear mode)."""
        if q_blc.size(1) == target_len:
            return q_blc
        q_bcl = q_blc.transpose(1, 2)
        out = F.interpolate(q_bcl, size=(target_len,), mode="linear", align_corners=False)
        return out.transpose(1, 2)

    def _quantize_level(self, z: torch.Tensor, level_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Tìm vector gần nhất trong codebook cho tầng level_idx.
        z shape: (B, len_k, d)
        """
        B, L_k, D = z.shape
        flat_z = z.reshape(-1, D)
        codebook = self.embeddings[level_idx].weight # (V, D)

        # Tính khoảng cách Euclidean: ||z - e||^2 = ||z||^2 + ||e||^2 - 2 * z @ e^T
        d = (
            torch.sum(flat_z**2, dim=1, keepdim=True)
            + torch.sum(codebook**2, dim=1)
            - 2 * torch.matmul(flat_z, codebook.t())
        )

        indices = torch.argmin(d, dim=1) # (B * L_k)
        z_q = F.embedding(indices, codebook).view(B, L_k, D)
        indices = indices.view(B, L_k)

        # Cập nhật EMA khi đang huấn luyện
        if self.training:
            with torch.no_grad():
                ema_cs = getattr(self, f"ema_cluster_size_{level_idx}")
                ema_w = getattr(self, f"ema_weight_{level_idx}")
                
                # Đếm tần suất xuất hiện của từng index (One-hot)
                encoding_onehot = F.one_hot(indices.view(-1), num_classes=self.codebook_size).float()
                n_i = encoding_onehot.sum(dim=0)
                
                # EMA cluster size
                ema_cs.mul_(self.ema_decay).add_(n_i, alpha=1.0 - self.ema_decay)
                
                # EMA weights
                m_i = torch.matmul(encoding_onehot.t(), flat_z)
                ema_w.mul_(self.ema_decay).add_(m_i, alpha=1.0 - self.ema_decay)
                
                # Chuẩn hóa Laplace để tránh chia cho 0
                n = ema_cs.sum()
                smoothed_cs = (ema_cs + 1e-5) / (n + self.codebook_size * 1e-5) * n
                self.embeddings[level_idx].weight.data.copy_(ema_w / smoothed_cs.unsqueeze(1))

        return z_q, indices

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """
        z shape: (B, L, d) - đầu ra của Encoder
        Trả về:
        - z_q_cumulative: Biểu diễn tái tạo hoàn chỉnh (B, L, d)
        - vq_loss: Hàm mất mát lượng tử hóa
        - indices_per_level: Danh sách mã rời rạc ở từng tầng
        """
        B, L, D = z.shape
        z_residual = z.clone()
        z_cumulative = torch.zeros_like(z)
        
        vq_loss = torch.tensor(0.0, device=z.device)
        indices_per_level = []

        # Nested Dropout: Chọn ngẫu nhiên số tầng giữ lại khi train
        if self.training and torch.rand(1).item() < self.nested_dropout:
            active_levels = torch.randint(1, self.num_levels + 1, (1,)).item()
        else:
            active_levels = self.num_levels

        for k in range(active_levels):
            target_len = self.levels[k]
            
            # Thu nhỏ phần thặng dư về độ dài của tầng k
            z_down = self._down_to_level(z_residual, target_len)
            
            # Lượng tử hóa
            z_q_k, idx_k = self._quantize_level(z_down, k)
            indices_per_level.append(idx_k)

            # Phóng to trở lại chiều dài L
            z_q_up = self._up_to_full(z_q_k, self.target_length)
            z_q_up = self.phi_blocks[k](z_q_up)

            # Straight-through estimator
            z_q_up_ste = z_down + (z_q_k - z_down).detach()
            z_q_up_ste = self._up_to_full(z_q_up_ste, self.target_length)
            
            z_cumulative = z_cumulative + z_q_up
            z_residual = z - z_cumulative

            # Tính commitment loss cho tầng k
            level_loss = F.mse_loss(z_cumulative.detach(), z) + self.commitment_cost * F.mse_loss(z_cumulative, z.detach())
            vq_loss = vq_loss + level_loss

        return z_cumulative, vq_loss / max(1, active_levels), indices_per_level

    @torch.no_grad()
    def z_to_idx(self, z: torch.Tensor) -> List[torch.Tensor]:
        """Mã hóa văn bản thành phân cấp các mã rời rạc."""
        z_residual = z.clone()
        z_cumulative = torch.zeros_like(z)
        all_indices = []

        for k in range(self.num_levels):
            target_len = self.levels[k]
            z_down = self._down_to_level(z_residual, target_len)
            _, idx_k = self._quantize_level(z_down, k)
            all_indices.append(idx_k)

            z_q_k = self.embeddings[k](idx_k)
            z_q_up = self._up_to_full(z_q_k, self.target_length)
            z_q_up = self.phi_blocks[k](z_q_up)
            z_cumulative = z_cumulative + z_q_up
            z_residual = z - z_cumulative

        return all_indices

    def get_next_autoregressive_input(
        self, level_idx: int, z_hat: torch.Tensor, z_q_level: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Cập nhật z_hat và tính đầu vào cho tầng kế tiếp level_idx + 1.
        Đúng chuẩn thuật toán của Stanford NCM (quant.py).
        """
        upsampled = self._up_to_full(z_q_level, self.target_length)
        upsampled = self.phi_blocks[level_idx](upsampled)
        z_hat = z_hat + upsampled

        if level_idx < self.num_levels - 1:
            next_len = self.levels[level_idx + 1]
            next_input = self._down_to_level(z_hat, next_len)
            return z_hat, next_input
        else:
            return z_hat, z_hat
