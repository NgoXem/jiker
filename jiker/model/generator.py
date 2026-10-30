"""
Jiker Next-Concept Transformer Generator:
Mô hình sinh văn bản Coarse-to-Fine dựa trên phân cấp concept:
- Prefix-LM: Nhận lịch sử chat và persona làm tiền đề.
- Block-Diagonal Attention: Tối ưu hóa tính toán song song giữa các tầng.
- Tied Codebook Heads: Dự đoán phân phối mã của từng tầng dựa trên không gian latent.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional

from .attention import RMSNorm, NCMTransformerBlock, precompute_rope_freqs, build_ncm_attention_mask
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

        # Mã hóa vị trí RoPE tính trước
        max_seq = prefix_length + self.total_target_codes + 64
        head_dim = hidden_dim // n_heads
        cos, sin = precompute_rope_freqs(head_dim, max_seq_len=max_seq, theta=rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # Tied Codebook Head: tận dụng trực tiếp codebook VQ-VAE, không tạo thêm weight ma trận lớn
        self.heads = nn.ModuleList([
            TiedCodebookHead(hidden_dim, vqvae.vq.embeddings[k].weight)
            for k in range(self.num_levels)
        ])

    def forward_train(
        self,
        prefix_ids: torch.Tensor,
        stacked_level_inputs: torch.Tensor,
    ) -> List[torch.Tensor]:
        """
        Forward pass trong quá trình huấn luyện:
        Dự đoán toàn bộ K tầng mã trong ĐÚNG 1 lượt forward duy nhất!
        
        prefix_ids: (B, P)
        stacked_level_inputs: (B, total_target_codes, embed_dim)
        """
        B = prefix_ids.shape[0]
        device = prefix_ids.device

        # Nhúng prefix
        p_emb = self.prefix_emb(prefix_ids) # (B, P, hidden_dim)

        # Nhúng target concepts từ các tầng
        t_emb = self.latent_proj(stacked_level_inputs) # (B, total_codes, hidden_dim)

        # Cộng level embedding cho từng block của từng tầng
        curr = 0
        for k, l_k in enumerate(self.levels):
            lvl_vec = self.level_emb(torch.tensor(k, device=device))
            t_emb[:, curr : curr + l_k, :] = t_emb[:, curr : curr + l_k, :] + lvl_vec
            curr += l_k

        # Ghép Prefix + Target blocks
        x = torch.cat([p_emb, t_emb], dim=1) # (B, P + total_codes, hidden_dim)

        # Tạo Block-Diagonal Mask
        mask = build_ncm_attention_mask(self.prefix_length, self.levels, device=device)

        # Đi qua các Transformer blocks
        for block in self.blocks:
            x = block(x, attn_mask=mask, rope_cos=self.rope_cos, rope_sin=self.rope_sin)
        x = self.norm_out(x)

        # Tách đầu ra của từng tầng và tính logits
        target_out = x[:, self.prefix_length:, :]
        all_logits = []
        curr = 0
        for k, l_k in enumerate(self.levels):
            h_k = target_out[:, curr : curr + l_k, :]
            logits_k = self.heads[k](h_k)
            all_logits.append(logits_k)
            curr += l_k

        return all_logits

    @torch.no_grad()
    def generate(
        self,
        prefix_ids: torch.Tensor,
        temperature: float = 0.8,
        top_k: int = 20,
        return_trajectory: bool = False
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Quá trình sinh câu Coarse-to-Fine (K bước song song):
        Trả về:
        - generated_tokens: (B, target_length)
        - trajectory: danh sách các câu giải mã trung gian qua từng tầng (để quan sát)
        """
        self.eval()
        B, P = prefix_ids.shape
        dev = prefix_ids.device
        vq = self.vqvae.vq

        z_hat = torch.zeros(B, self.target_length, self.embed_dim, device=dev)
        p_emb = self.prefix_emb(prefix_ids)

        generated_codes = []
        trajectory = []

        # BƯỚC 0: Tầng 1 (Concept trừu tượng - L_0 mã)
        # Sử dụng vector truy vấn khởi tạo ban đầu
        l_0 = self.levels[0]
        q_0 = torch.zeros(B, l_0, self.hidden_dim, device=dev)
        lvl_0 = self.level_emb(torch.tensor(0, device=dev))
        q_0 = q_0 + lvl_0

        x_0 = torch.cat([p_emb, q_0], dim=1)
        mask_0 = torch.zeros(1, 1, P + l_0, P + l_0, device=dev)
        mask_0[:, :, :P, P:] = float('-inf')

        # Căn chỉnh vị trí RoPE đúng với vị trí trong Block-Diagonal mask
        step_cos_0 = torch.cat([self.rope_cos[:P], self.rope_cos[P : P + l_0]], dim=0)
        step_sin_0 = torch.cat([self.rope_sin[:P], self.rope_sin[P : P + l_0]], dim=0)

        h_0 = x_0
        for block in self.blocks:
            h_0 = block(h_0, attn_mask=mask_0, rope_cos=step_cos_0, rope_sin=step_sin_0)
        h_0 = self.norm_out(h_0)

        logits_0 = self.heads[0](h_0[:, P:, :])
        codes_0 = self._sample_logits(logits_0, temperature, top_k)
        generated_codes.append(codes_0)

        # Lấy vector nhúng của codes_0
        z_q_0 = vq.embeddings[0](codes_0)
        z_hat, next_input = vq.get_next_autoregressive_input(0, z_hat, z_q_0)

        if return_trajectory:
            decoded_0 = self.vqvae.decode(z_hat).argmax(dim=-1)
            trajectory.append(decoded_0)

        # CÁC BƯỚC TIẾP THEO: Từ Level 1 đến Level K-1
        for k in range(1, self.num_levels):
            l_k = self.levels[k]
            
            # Chiếu next_input lên hidden_dim + cộng level embedding
            h_in = self.latent_proj(next_input) + self.level_emb(torch.tensor(k, device=dev))
            x_k = torch.cat([p_emb, h_in], dim=1)

            mask_k = torch.zeros(1, 1, P + l_k, P + l_k, device=dev)
            mask_k[:, :, :P, P:] = float('-inf')

            # Đồng bộ lát cắt tần số RoPE theo vị trí tuyệt đối của tầng k
            offset = P + sum(self.levels[:k])
            step_cos_k = torch.cat([self.rope_cos[:P], self.rope_cos[offset : offset + l_k]], dim=0)
            step_sin_k = torch.cat([self.rope_sin[:P], self.rope_sin[offset : offset + l_k]], dim=0)

            h_step = x_k
            for block in self.blocks:
                h_step = block(h_step, attn_mask=mask_k, rope_cos=step_cos_k, rope_sin=step_sin_k)
            h_step = self.norm_out(h_step)

            logits_k = self.heads[k](h_step[:, P:, :])
            codes_k = self._sample_logits(logits_k, temperature, top_k)
            generated_codes.append(codes_k)

            z_q_k = vq.embeddings[k](codes_k)
            z_hat, next_input = vq.get_next_autoregressive_input(k, z_hat, z_q_k)

            if return_trajectory:
                decoded_k = self.vqvae.decode(z_hat).argmax(dim=-1)
                trajectory.append(decoded_k)

        # GIẢI MÃ HOÀN TẤT: Dùng VQ-VAE Decoder để xuất chuỗi token cuối cùng
        final_logits = self.vqvae.decode(z_hat)
        final_tokens = torch.argmax(final_logits, dim=-1)

        return final_tokens, trajectory

    def _sample_logits(self, logits: torch.Tensor, temperature: float = 0.8, top_k: int = 20) -> torch.Tensor:
        """Lấy mẫu xác suất từ logits có điều khiển nhiệt độ và top-k."""
        if temperature <= 0.0 or top_k == 1:
            return torch.argmax(logits, dim=-1)

        logits = logits / max(temperature, 1e-5)
        if top_k > 0:
            top_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            min_val = top_vals[..., -1, None]
            logits = torch.where(logits < min_val, torch.full_like(logits, float('-inf')), logits)

        probs = F.softmax(logits, dim=-1)
        B, L, V = probs.shape
        flat_probs = probs.reshape(-1, V)
        samples = torch.multinomial(flat_probs, num_samples=1).view(B, L)
        return samples
