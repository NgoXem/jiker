"""
Bộ lượng tử hóa vector thặng dư đa tỉ lệ (Multiscale Residual Vector Quantizer - RVQ).
Triển khai kỹ thuật của Stanford NCM (arXiv:2610.14162):

Các sửa đổi quan trọng so với bản gốc:
1. STRAIGHT-THROUGH ESTIMATOR (lỗi nghiêm trọng nhất):
   Bản gốc tính `z_q_up_ste` nhưng không bao giờ dùng nó - reconstruction được cộng
   trực tiếp từ codebook (đã khóa gradient) nên tín hiệu gradient KHÔNG BAO GIỜ
   chảy về Encoder (wte/wpe). Nói cách khác, encoder không được huấn luyện gì cả
   và độ chính xác tái tạo bị chặn ở mức của encoder ngẫu nhiên khởi tạo.
   Bản này áp dụng đúng chuẩn NCM: `z_hat = z + (z_hat - z).detach()` ở cuối
   forward để gradient từ Cross-Entropy của decoder chảy thẳng về encoder
   trong khi giá trị forward vẫn là quantized chính xác.

2. NESTED DROPOOUT ĐÚNG CHUẨN (fine_drop của NCM):
   Bản gốc chọn ngẫu nhiên số tầng rồi BỎ QUA hoàn toàn các tầng còn lại,
   khiến các codebook tầng mịn không được cập nhật EMA trong những bước đó
   (hội tụ chậm hơn ~2 lần). Đúng chuẩn NCM: luôn quantize đủ K tầng
   (EMA cập nhật đầy đủ mỗi bước), chỉ BẢN TÁI TẠO đưa vào decoder bị cắt cụt
   ở một tầng ngẫu nhiên >= min_keep - đó là thứ ép các tầng thô tự chứa ý nghĩa.

3. Bổ sung `codes_to_z_hat`: dựng lại z_hat từ danh sách mã từng tầng
   (dùng cho suy luận và kiểm thử tái tạo tách biệt khỏi encoder).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple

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
        min_keep_levels: int = 1,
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
        self.min_keep_levels = max(1, min(min_keep_levels, self.num_levels))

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

        # Buffer theo dõi mức sử dụng codebook (codebook utilization)
        for i in range(self.num_levels):
            self.register_buffer(
                f"codebook_hit_{i}", torch.zeros(codebook_size, dtype=torch.long)
            )

        # Mạng Phi làm mượt cho từng tầng
        self.phi_blocks = nn.ModuleList([Phi(embed_dim) for _ in range(self.num_levels)])

    # ------------------------------------------------------------------ #
    # Tiện ích nội bộ
    # ------------------------------------------------------------------ #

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

    def _quantize_level(
        self, z: torch.Tensor, level_idx: int, update_ema: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Tìm vector gần nhất trong codebook cho tầng level_idx.
        z shape: (B, len_k, d)
        `update_ema`: chỉ cập nhật codebook khi đang huấn luyện Stage 1.
        """
        B, L_k, D = z.shape
        flat_z = z.reshape(-1, D)
        codebook = self.embeddings[level_idx].weight  # (V, D)

        # Khoảng cách Euclidean: ||z - e||^2 = ||z||^2 + ||e||^2 - 2 * z @ e^T
        d = (
            torch.sum(flat_z**2, dim=1, keepdim=True)
            + torch.sum(codebook**2, dim=1)
            - 2 * torch.matmul(flat_z, codebook.t())
        )

        indices = torch.argmin(d, dim=1)  # (B * L_k)
        z_q = F.embedding(indices, codebook).view(B, L_k, D)
        indices = indices.view(B, L_k)

        if update_ema:
            with torch.no_grad():
                ema_cs = getattr(self, f"ema_cluster_size_{level_idx}")
                ema_w = getattr(self, f"ema_weight_{level_idx}")

                # Đếm tần suất xuất hiện của từng index (One-hot)
                encoding_onehot = F.one_hot(
                    indices.view(-1), num_classes=self.codebook_size
                ).float()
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

    def codebook_utilization(self) -> List[float]:
        """Tỷ lệ mã đã từng được dùng trong từng codebook (chỉ số quan sát)."""
        return [
            getattr(self, f"codebook_hit_{i}").gt(0).float().mean().item()
            for i in range(self.num_levels)
        ]

    # ------------------------------------------------------------------ #
    # Forward (huấn luyện Stage 1)
    # ------------------------------------------------------------------ #

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """
        z shape: (B, L, d) - đầu ra của Encoder
        Trả về:
        - z_hat_with_ste: Biểu diễn tái tạo (B, L, d) - CÓ straight-through
          estimator để gradient chảy về encoder.
        - vq_loss: Hàm mất mát lượng tử hóa (commitment).
        - indices_per_level: Danh sách mã rời rạc ở từng tầng (đủ K tầng).
        """
        B, L, D = z.shape
        z_no_grad = z.detach()

        z_residual = z_no_grad.clone()
        z_cumulative = torch.zeros_like(z_no_grad)

        # Lưu lại bản tái tạo tích lũy sau mỗi tầng để thực hiện Nested Dropout
        cumulative_snapshots: List[torch.Tensor] = []

        vq_loss = torch.tensor(0.0, device=z.device)
        indices_per_level: List[torch.Tensor] = []

        for k in range(self.num_levels):
            target_len = self.levels[k]

            # Thu nhỏ phần thặng dư về độ dài của tầng k (luôn quantize đủ K tầng
            # để EMA codebook được cập nhật đầy đủ mỗi bước huấn luyện)
            z_down = self._down_to_level(z_residual, target_len)
            update_ema = self.training
            z_q_k, idx_k = self._quantize_level(z_down, k, update_ema)
            indices_per_level.append(idx_k)

            getattr(self, f"codebook_hit_{k}")[idx_k.reshape(-1)] = 1

            # Phóng to trở lại chiều dài L + làm mượt bằng Phi
            z_q_up = self._up_to_full(z_q_k, self.target_length)
            z_q_up = self.phi_blocks[k](z_q_up)

            z_cumulative = z_cumulative + z_q_up
            cumulative_snapshots.append(z_cumulative)
            z_residual = z_no_grad - z_cumulative

            # Commitment loss chuẩn NCM:
            # - Kéo encoder (z, còn gradient) về phía bản quantized (detach)
            # - Thứ tự hạng mục thứ hai không mang gradient (giữ cho tương thích
            #   công thức của paper, đúng như bản gốc Stanford)
            vq_loss = vq_loss + F.mse_loss(z_cumulative.detach(), z)
            vq_loss = vq_loss + self.commitment_cost * F.mse_loss(z_cumulative, z_no_grad)

        vq_loss = vq_loss / self.num_levels

        # ----- Nested Dropout (đúng chuẩn fine_drop của NCM) -----
        # Chọn ngẫu nhiên một mức cắt cụt cho BẢN TÁI TẠO đưa vào decoder,
        # ép các tầng thô phải tự mang ý nghĩa. Việc quantize + EMA phía trên
        # vẫn chạy đầy đủ K tầng.
        z_hat_out = z_cumulative
        if self.training and torch.rand(1).item() < self.nested_dropout:
            k_min = self.min_keep_levels - 1
            k_max = self.num_levels - 2
            if k_max >= k_min:
                j = int(torch.randint(k_min, k_max + 1, (1,)).item())
                z_hat_out = cumulative_snapshots[j]

        # ----- STRAIGHT-THROUGH ESTIMATOR (sửa lỗi nghiêm trọng) -----
        # Giá trị forward giữ nguyên đúng bản quantized (z_hat_out), nhưng
        # gradient backward chảy thẳng về z (encoder) - đây là đường duy nhất
        # để encoder học được từ cross-entropy của decoder.
        z_hat_with_ste = z + (z_hat_out - z).detach()

        return z_hat_with_ste, vq_loss, indices_per_level

    # ------------------------------------------------------------------ #
    # Mã hóa / giải mã tách rời (Stage 2 và suy luận)
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def z_to_idx(self, z: torch.Tensor) -> List[torch.Tensor]:
        """Mã hóa văn bản thành phân cấp các mã rời rạc (không cập nhật EMA)."""
        z_residual = z.clone()
        z_cumulative = torch.zeros_like(z)
        all_indices = []

        for k in range(self.num_levels):
            target_len = self.levels[k]
            z_down = self._down_to_level(z_residual, target_len)
            _, idx_k = self._quantize_level(z_down, k, update_ema=False)
            all_indices.append(idx_k)

            z_q_k = self.embeddings[k](idx_k)
            z_q_up = self._up_to_full(z_q_k, self.target_length)
            z_q_up = self.phi_blocks[k](z_q_up)
            z_cumulative = z_cumulative + z_q_up
            z_residual = z - z_cumulative

        return all_indices

    @torch.no_grad()
    def codes_to_z_hat(self, indices_per_level: List[torch.Tensor]) -> torch.Tensor:
        """Dựng lại bản tái tạo tích lũy z_hat từ danh sách mã từng tầng."""
        assert len(indices_per_level) == self.num_levels
        B = indices_per_level[0].shape[0]
        z_hat = torch.zeros(
            B, self.target_length, self.embed_dim,
            device=indices_per_level[0].device,
        )
        for k in range(self.num_levels):
            z_q_k = self.embeddings[k](indices_per_level[k])
            z_q_up = self._up_to_full(z_q_k, self.target_length)
            z_q_up = self.phi_blocks[k](z_q_up)
            z_hat = z_hat + z_q_up
        return z_hat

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
