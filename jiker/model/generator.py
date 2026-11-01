"""
Jiker Next-Concept Transformer Generator:
Mô hình sinh văn bản Coarse-to-Fine dựa trên phân cấp concept:
- Prefix-LM: Nhận lịch sử chat và persona làm tiền đề.
- Block-Diagonal Attention: Tối ưu hóa tính toán song song giữa các tầng.
- Tied Codebook Heads: Dự đoán phân phối mã của từng tầng dựa trên không gian latent.

Sửa đổi quan trọng so với bản gốc:
1. LEARNED QUERY cho tầng 0 (thay vector 0):
   Bản gốc dùng `q_0 = zeros` cho cả hai đường train (nhúng trong embed_dim
   rồi latent_proj) và generate (trực tiếp trong hidden_dim) - hai đường
   KHÔNG cùng một phép biến đổi. Bản này dùng một tham số học được
   `self.l0_query` (chuẩn l0_queries của NCM) được dùng Y HỆT trong
   forward_train lẫn generate.

2. VỊ TRÍ RoPE NHẤT QUÁN (sửa kèm attention.py):
   forward_train và generate cùng dùng bảng position
   `build_level_position_ids` (prefix 0..P-1, mỗi block reset 0..l_k-1).

3. Level embedding vector hóa bằng buffer thay vì vòng lặp gán in-place
   từng bước (tránh hàng loạt kernel nhỏ + in-place trên tensor autograd).

4. Che vị trí PAD trong prefix bằng bias -inf (left-padding chuẩn).

5. `forward_train` giờ nhận `stacked_level_inputs` cho các tầng 1..K-1
   (tổng chiều dài sum(levels[1:])) - khối query tầng 0 được thêm tự động
   bên trong để đảm bảo hai đường đi dùng chung một nguồn.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

from .attention import (
    RMSNorm,
    NCMTransformerBlock,
    precompute_rope_freqs,
    build_ncm_attention_mask,
    build_level_position_ids,
    build_prefix_pad_bias,
)
from .head import TiedCodebookHead
from jiker.tokenizer.vqvae import MultiscaleVQVAE

class JikerNextConceptTransformer(nn.Module):
    def __init__(
        self,
        vqvae: MultiscaleVQVAE,
        n_layers: int = 8,
        n_heads: int = 8,
        hidden_dim: int = 512,
        prefix_length: int = 128,
        dropout: float = 0.1,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        self.vqvae = vqvae
        self.levels = vqvae.levels
        self.num_levels = len(self.levels)
        self.total_target_codes = sum(self.levels)
        self.target_length = self.levels[-1]
        self.embed_dim = vqvae.embed_dim
        self.hidden_dim = hidden_dim
        self.prefix_length = prefix_length

        # Chiếu vector latent từ không gian tokenizer sang chiều ẩn của Generator
        self.latent_proj = nn.Linear(self.embed_dim, hidden_dim, bias=False)
        self.prefix_emb = nn.Embedding(vqvae.vocab_size, hidden_dim)

        # Phân biệt ngữ cảnh giữa các tầng phân cấp
        self.level_emb = nn.Embedding(self.num_levels, hidden_dim)

        # Lõi Transformer xử lý đồng thời các tầng theo block-diagonal attention
        self.blocks = nn.ModuleList([
            NCMTransformerBlock(dim=hidden_dim, n_heads=n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.norm_out = RMSNorm(hidden_dim)

        # Mã hóa vị trí RoPE tính trước - chỉ cần đủ cho (prefix + block dài nhất)
        max_block = max(self.levels)
        head_dim = hidden_dim // n_heads
        cos, sin = precompute_rope_freqs(head_dim, max_seq_len=prefix_length + max_block + 1, theta=rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # Bảng position IDs chuẩn NCM cho forward_train (prefix + query + các block)
        train_positions = build_level_position_ids(prefix_length, self.levels)
        self.register_buffer("train_position_ids", train_positions, persistent=False)
        # Bảng level ID cho từng vị trí target (để cộng level embedding vector hóa)
        level_ids = torch.cat([
            torch.full((l_k,), k, dtype=torch.long) for k, l_k in enumerate(self.levels)
        ])
        self.register_buffer("level_ids", level_ids, persistent=False)

        # Learned query cho tầng 0 (concept trừu tượng nhất) - dùng chung
        # cho cả forward_train lẫn generate
        self.l0_query = nn.Parameter(torch.zeros(1, self.levels[0], hidden_dim))
        nn.init.trunc_normal_(self.l0_query, mean=0.0, std=0.02)

        # Tied Codebook Head: tận dụng trực tiếp codebook VQ-VAE
        self.heads = nn.ModuleList([
            TiedCodebookHead(hidden_dim, vqvae.vq.embeddings[k].weight)
            for k in range(self.num_levels)
        ])

    # ------------------------------------------------------------------ #
    # Huấn luyện: dự đoán toàn bộ K tầng trong 1 forward pass
    # ------------------------------------------------------------------ #

    def forward_train(
        self,
        prefix_ids: torch.Tensor,
        stacked_level_inputs: torch.Tensor,
    ) -> List[torch.Tensor]:
        """
        Forward pass trong quá trình huấn luyện:
        Dự đoán toàn bộ K tầng mã trong ĐÚNG 1 lượt forward duy nhất!

        prefix_ids: (B, P)
        stacked_level_inputs: (B, sum(levels[1:]), embed_dim)
            - đầu vào điều kiện của các tầng 1..K-1 (đã có thể bị corruption)
            - khối query tầng 0 được thêm tự động bên trong bằng self.l0_query
        """
        B = prefix_ids.shape[0]
        device = prefix_ids.device
        P = self.prefix_length

        # Nhúng prefix
        p_emb = self.prefix_emb(prefix_ids)  # (B, P, hidden_dim)

        # Query tầng 0 (learned) + các block điều kiện tầng 1..K-1
        q0 = self.l0_query.expand(B, -1, -1)  # (B, l_0, hidden_dim)
        t_emb = self.latent_proj(stacked_level_inputs)  # (B, sum(levels[1:]), hidden)
        t_emb = t_emb + self.level_emb(self.level_ids[1:].to(device))  # level 1..K-1

        # Ghép [prefix, query tầng 0, các block tầng 1..K-1]
        x = torch.cat([p_emb, q0, t_emb], dim=1)

        # Block-Diagonal Mask (+ bias che các vị trí PAD trong prefix,
        # viết branch-free để tương thích torch.export/ONNX)
        mask = build_ncm_attention_mask(P, self.levels, device=device)
        mask = mask + build_prefix_pad_bias(prefix_ids, self.vqvae.pad_id, x.shape[1])

        # Vị trí RoPE chuẩn NCM: prefix 0..P-1, mỗi block reset về 0..l_k-1
        positions = self.train_position_ids.to(device)

        for block in self.blocks:
            x = block(x, attn_mask=mask, rope_cos=self.rope_cos, rope_sin=self.rope_sin, positions=positions)
        x = self.norm_out(x)

        # Tách đầu ra của từng tầng và tính logits (bao gồm tầng 0 từ query)
        target_out = x[:, P:, :]
        all_logits = []
        curr = 0
        for k, l_k in enumerate(self.levels):
            h_k = target_out[:, curr : curr + l_k, :]
            logits_k = self.heads[k](h_k)
            all_logits.append(logits_k)
            curr += l_k

        return all_logits

    # ------------------------------------------------------------------ #
    # Suy luận: sinh Coarse-to-Fine qua K bước
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def generate(
        self,
        prefix_ids: torch.Tensor,
        temperature: float = 0.8,
        top_k: int = 20,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        return_trajectory: bool = False
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Quá trình sinh câu Coarse-to-Fine (K bước song song):
        Trả về:
        - generated_tokens: (B, target_length)
        - trajectory: danh sách các câu giải mã trung gian qua từng tầng
        """
        self.eval()
        B, P = prefix_ids.shape
        dev = prefix_ids.device
        vq = self.vqvae.vq

        z_hat = torch.zeros(B, self.target_length, self.embed_dim, device=dev)
        p_emb = self.prefix_emb(prefix_ids)
        pad_bias_full = build_prefix_pad_bias(prefix_ids, self.vqvae.pad_id, P)

        generated_codes = []
        trajectory = []

        # Chuẩn bị các bảng vị trí RoPE cho từng bước generate:
        # prefix giữ 0..P-1, block tầng k reset về 0..l_k-1 (khớp forward_train)
        step_positions = [
            torch.cat([
                torch.arange(P, device=dev),
                torch.arange(l_k, device=dev),
            ])
            for l_k in self.levels
        ]

        next_input = None
        for k in range(self.num_levels):
            l_k = self.levels[k]

            # Block đầu vào của bước k:
            # - k == 0: learned query (giống hệt forward_train)
            # - k >= 1: điều kiện tích lũy từ các tầng trước
            if k == 0:
                h_in = self.l0_query.expand(B, -1, -1)
            else:
                h_in = self.latent_proj(next_input) + self.level_emb.weight[k].view(1, 1, -1)

            x_k = torch.cat([p_emb, h_in], dim=1)

            # Mask cho bước này: prefix + chỉ block tầng k
            mask_k = torch.zeros(1, 1, P + l_k, P + l_k, device=dev)
            mask_k[:, :, :P, P:] = float("-inf")
            mask_k = mask_k + F.pad(pad_bias_full, (0, l_k))

            h_step = x_k
            for block in self.blocks:
                h_step = block(
                    h_step,
                    attn_mask=mask_k,
                    rope_cos=self.rope_cos,
                    rope_sin=self.rope_sin,
                    positions=step_positions[k],
                )
            h_step = self.norm_out(h_step)

            logits_k = self.heads[k](h_step[:, P:, :])
            codes_k = self._sample_logits(logits_k, temperature, top_k)
            generated_codes.append(codes_k)

            # Cập nhật z_hat và điều kiện cho tầng kế tiếp
            z_q_k = vq.embeddings[k](codes_k)
            z_hat, next_input = vq.get_next_autoregressive_input(k, z_hat, z_q_k)

            if return_trajectory:
                decoded_k = self.vqvae.decode(z_hat).argmax(dim=-1)
                trajectory.append(decoded_k)

        # GIẢI MÃ HOÀN TẤT: Dùng VQ-VAE Decoder để xuất chuỗi token cuối cùng
        final_logits = self.vqvae.decode(z_hat)
        if repetition_penalty != 1.0:
            B, L, V = final_logits.shape
            final_tokens = torch.zeros(B, L, dtype=torch.long, device=dev)
            for i in range(L):
                logits_i = final_logits[:, i, :].clone()
                if i > 0:
                    for b in range(B):
                        prev = final_tokens[b, :i]
                        for token_id in prev.unique():
                            val = logits_i[b, token_id]
                            logits_i[b, token_id] = val / repetition_penalty if val > 0 else val * repetition_penalty
                final_tokens[:, i] = torch.argmax(logits_i, dim=-1)
        else:
            final_tokens = torch.argmax(final_logits, dim=-1)

        return final_tokens, trajectory

    def _sample_logits(
        self,
        logits: torch.Tensor,
        temperature: float = 0.8,
        top_k: int = 20,
        top_p: float = 0.9,
    ) -> torch.Tensor:
        """Lấy mẫu xác suất từ logits có điều khiển nhiệt độ, top-k và top-p (nucleus)."""
        if temperature <= 0.0 or (top_k == 1 and top_p >= 1.0):
            return torch.argmax(logits, dim=-1)

        logits = logits / max(temperature, 1e-5)
        if top_k > 0:
            top_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            min_val = top_vals[..., -1, None]
            logits = torch.where(logits < min_val, torch.full_like(logits, float('-inf')), logits)

        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False
            indices_to_remove = sorted_indices_to_remove.scatter(dim=-1, index=sorted_indices, src=sorted_indices_to_remove)
            logits = logits.masked_fill(indices_to_remove, float('-inf'))

        probs = F.softmax(logits, dim=-1)
        B, L, V = probs.shape
        flat_probs = probs.reshape(-1, V)
        samples = torch.multinomial(flat_probs, num_samples=1).view(B, L)
        return samples
