"""
MoE Next-Concept Transformer: Generator 500M-1B voi Mixture of Experts.

Ket hop:
- NCM coarse-to-fine (8 tang, block-diagonal attention)
- MoE (40 experts, top-4, level-aware routing)
- Tied codebook heads
- RoPE per-level reset

500M config: 12 layers, 40 experts, expert_dim 320 → ~527M total, 102M active
1B config: 16 layers, 40 experts, expert_dim 512 → ~1.08B total, 173M active
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional

from jiker.model.attention import (
    RMSNorm, precompute_rope_freqs,
    build_ncm_attention_mask, build_level_position_ids,
    build_prefix_pad_bias,
)
from jiker.model.head import TiedCodebookHead
from jiker.model.moe import MoETransformerBlock
from jiker.tokenizer.vqvae import MultiscaleVQVAE


class MoENextConceptTransformer(nn.Module):
    def __init__(
        self,
        vqvae: MultiscaleVQVAE,
        n_layers: int = 12,
        n_heads: int = 16,
        hidden_dim: int = 1024,
        prefix_length: int = 128,
        dropout: float = 0.1,
        rope_base: float = 100000.0,
        # MoE
        num_experts: int = 40,
        top_k: int = 4,
        expert_dim: int = 320,
        load_balance_weight: float = 0.01,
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

        # Projections
        self.latent_proj = nn.Linear(self.embed_dim, hidden_dim, bias=False)
        self.prefix_emb = nn.Embedding(vqvae.vocab_size, hidden_dim)
        self.level_emb = nn.Embedding(self.num_levels, hidden_dim)

        # MoE Transformer blocks — num_levels + 1 (thêm prefix level)
        self.blocks = nn.ModuleList([
            MoETransformerBlock(
                dim=hidden_dim, n_heads=n_heads, dropout=dropout,
                expert_dim=expert_dim, num_experts=num_experts,
                top_k=top_k, num_levels=self.num_levels + 1,  # +1 cho prefix
            ) for _ in range(n_layers)
        ])
        self.n_layers = n_layers
        self.num_experts = num_experts
        self.norm_out = RMSNorm(hidden_dim)

        # Full level IDs: prefix = num_levels (special), target = 0..num_levels-1
        full_level_ids = torch.cat([
            torch.full((prefix_length,), self.num_levels, dtype=torch.long),
            torch.cat([torch.full((l_k,), k, dtype=torch.long)
                       for k, l_k in enumerate(self.levels)]),
        ])
        self.register_buffer("full_level_ids", full_level_ids, persistent=False)

        # RoPE
        max_block = max(self.levels)
        head_dim = hidden_dim // n_heads
        cos, sin = precompute_rope_freqs(
            head_dim, max_seq_len=prefix_length + max_block + 1, theta=rope_base
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # Position IDs (train) — per-level reset
        self.register_buffer(
            "train_position_ids",
            build_level_position_ids(prefix_length, self.levels),
            persistent=False,
        )
        level_ids = torch.cat([
            torch.full((l_k,), k, dtype=torch.long) for k, l_k in enumerate(self.levels)
        ])
        self.register_buffer("level_ids", level_ids, persistent=False)

        # Learned query
        self.l0_query = nn.Parameter(torch.zeros(1, self.levels[0], hidden_dim))
        nn.init.trunc_normal_(self.l0_query, mean=0.0, std=0.02)

        # Tied codebook heads
        self.heads = nn.ModuleList([
            TiedCodebookHead(hidden_dim, vqvae.vq.embeddings[k].weight)
            for k in range(self.num_levels)
        ])

        # Init
        for pn, p in self.named_parameters():
            if pn.endswith("out_proj.weight") or pn.endswith("c_proj.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * n_layers))

    def forward_train(
        self,
        prefix_ids: torch.Tensor,
        stacked_level_inputs: torch.Tensor,
    ) -> List[torch.Tensor]:
        """1 forward pass du doan tat ca K tang."""
        B = prefix_ids.shape[0]
        device = prefix_ids.device
        P = self.prefix_length

        p_emb = self.prefix_emb(prefix_ids)
        q0 = self.l0_query.expand(B, -1, -1)
        t_emb = self.latent_proj(stacked_level_inputs)
        t_emb = t_emb + self.level_emb(self.level_ids[1:].to(device))

        x = torch.cat([p_emb, q0, t_emb], dim=1)

        # Block-diagonal mask + prefix pad bias
        mask = build_ncm_attention_mask(P, self.levels, device=device)
        mask = mask + build_prefix_pad_bias(
            prefix_ids, self.vqvae.pad_id, x.shape[1]
        )

        positions = self.train_position_ids.to(device)
        level_ids_full = self.full_level_ids.to(device)  # (P + total_codes,)

        # Forward qua MoE blocks
        total_aux = 0.0
        rope = (self.rope_cos, self.rope_sin)
        for block in self.blocks:
            x, aux = block(x, attn_mask=mask, rope_cos_sin=rope,
                          level_ids=level_ids_full, positions=positions)
            total_aux = total_aux + aux

        x = self.norm_out(x)
        target_out = x[:, P:, :]

        all_logits = []
        curr = 0
        for k, l_k in enumerate(self.levels):
            all_logits.append(self.heads[k](target_out[:, curr:curr + l_k, :]))
            curr += l_k

        # Save aux for loss
        self._last_aux_loss = total_aux / self.n_layers
        return all_logits

    @torch.no_grad()
    def generate(
        self,
        prefix_ids: torch.Tensor,
        temperature: float = 0.8,
        top_k: int = 20,
    ):
        """Sinh K tang (coarse-to-fine)."""
        self.eval()
        B, P = prefix_ids.shape
        dev = prefix_ids.device
        vq = self.vqvae.vq

        z_hat = torch.zeros(B, self.target_length, self.embed_dim, device=dev)
        p_emb = self.prefix_emb(prefix_ids)
        pad_bias = build_prefix_pad_bias(prefix_ids, self.vqvae.pad_id, P)

        step_positions = [
            torch.cat([torch.arange(P, device=dev), torch.arange(l_k, device=dev)])
            for l_k in self.levels
        ]

        next_input = None
        generated_codes = []
        for k in range(self.num_levels):
            l_k = self.levels[k]
            if k == 0:
                h_in = self.l0_query.expand(B, -1, -1)
                h_in = h_in + self.level_emb.weight[0].view(1, 1, -1)
            else:
                h_in = self.latent_proj(next_input) + self.level_emb.weight[k].view(1, 1, -1)

            x_k = torch.cat([p_emb, h_in], dim=1)
            mask_k = torch.zeros(1, 1, P + l_k, P + l_k, device=dev)
            mask_k[:, :, :P, P:] = float("-inf")
            if pad_bias is not None:
                mask_k = mask_k + F.pad(pad_bias, (0, l_k))

            level_ids_k = torch.full((l_k,), k, dtype=torch.long, device=dev)

            for block in self.blocks:
                # Use sparse MoE for inference
                from jiker.model.attention import RMSNorm
                h = block.norm1(x_k)
                qkv = block.qkv_proj(h).view(
                    B, -1, 3, block.n_heads, block.head_dim
                ).permute(2, 0, 3, 1, 4)
                q, k_, v_ = qkv[0], qkv[1], qkv[2]
                q = apply_rope(q, self.rope_cos, self.rope_sin, step_positions[k])
                k_ = apply_rope(k_, self.rope_cos, self.rope_sin, step_positions[k])
                attn = F.scaled_dot_product_attention(q, k_, v_, attn_mask=mask_k)
                attn = attn.transpose(1, 2).reshape(B, -1, block.hidden_dim if hasattr(block, 'hidden_dim') else self.hidden_dim)
                # Fix: use block's out_proj
                attn = block.out_proj(attn)
                x_k = x_k + attn

                h = block.norm2(x_k)
                moe_out = block.moe.sparse_forward(h, level_ids_k)
                x_k = x_k + moe_out

            x_k = self.norm_out(x_k)
            logits_k = self.heads[k](x_k[:, P:, :])

            # Sample
            if temperature <= 0.0 or top_k == 1:
                codes_k = torch.argmax(logits_k, dim=-1)
            else:
                logits_k = logits_k / max(temperature, 1e-5)
                if top_k > 0:
                    topv, _ = torch.topk(logits_k, min(top_k, logits_k.size(-1)))
                    logits_k = torch.where(
                        logits_k < topv[..., -1, None],
                        torch.full_like(logits_k, float("-inf")),
                        logits_k,
                    )
                probs = F.softmax(logits_k, dim=-1)
                flat = probs.reshape(-1, probs.size(-1))
                samples = torch.multinomial(flat, 1).view(B, -1)
                codes_k = samples

            generated_codes.append(codes_k)
            z_q_k = vq.embeddings[k](codes_k)
            z_hat, next_input = vq.get_next_autoregressive_input(k, z_hat, z_q_k)

        # Decode
        final_logits = self.vqvae.decode(z_hat)
        final_tokens = torch.argmax(final_logits, dim=-1)
        return final_tokens, generated_codes

    def get_aux_loss(self):
        """Lay auxiliary loss (load balance + z-loss) tu forward gan nhat."""
        return getattr(self, "_last_aux_loss", torch.tensor(0.0))
