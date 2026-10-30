"""
Conditioning Corruption:
Kỹ thuật then chốt của Stanford NCM để ngăn chặn hiện tượng dồn lỗi (Error Accumulation).
Trong lúc huấn luyện Generator, một phần các mã đầu vào (conditioning codes) sẽ bị thay thế
ngẫu nhiên bằng các mã khác từ bảng mã, nhưng nhãn mục tiêu (targets) vẫn giữ nguyên.
"""

import torch
from typing import List

class ConditioningCorruptor:
    def __init__(
        self,
        num_levels: int,
        codebook_size: int,
        corruption_start: float = 0.40,
        corruption_end: float = 0.05,
    ):
        self.num_levels = num_levels
        self.codebook_size = codebook_size
        
        # Lịch trình giảm dần tỷ lệ làm nhiễu từ tầng thô (40%) đến tầng mịn (5%)
        if num_levels > 1:
            step = (corruption_start - corruption_end) / (num_levels - 1)
            self.corruption_rates = [corruption_start - i * step for i in range(num_levels)]
        else:
            self.corruption_rates = [corruption_start]

    def corrupt(self, code_indices: torch.Tensor, level_idx: int) -> torch.Tensor:
        """
        code_indices: Tensor (B, L_k) chứa các mã rời rạc ở tầng level_idx.
        Trả về: Tensor đã được làm nhiễu với xác suất p_k.
        """
        rate = self.corruption_rates[level_idx]
        if rate <= 0.0:
            return code_indices

        # Tạo mask các vị trí bị thay thế
        mask = torch.rand_like(code_indices.float()) < rate
        
        # Sinh mã ngẫu nhiên thay thế
        random_codes = torch.randint(
            0, self.codebook_size, code_indices.shape, device=code_indices.device
        )
        
        corrupted = torch.where(mask, random_codes, code_indices)
        return corrupted
