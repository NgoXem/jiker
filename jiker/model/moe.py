"""
MoE-NCM: Mixture of Experts cho Next-Concept Modeling.

500M config: 12 layers, hidden 1024, 40 experts (top-4), expert_dim 320.
~527M total params, ~102M active/token (19%).
1B config: 16 layers, hidden 1024, 40 experts (top-4), expert_dim 512.
~1.08B total params, ~173M active/token (16%).

NaN safeguards (5 lop):
1. Router z-loss (chan softmax saturation)
2. Expert output clamp ±10 (chan explosion)
3. Epsilon trong load balance (chan chia 0)
4. fp32 weighted sum (chan bf16 accumulation)
5. Gradient clip 1.0 (chan lan truyen NaN — trong training script)

Level-Aware Routing: router nhan them level embedding → hoc route
khac nhau cho tung tang (thou/min). Dóng gop moi cua Jiker.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from jiker.model.attention import RMSNorm, apply_rope


class Expert(nn.Module):
    """Mot expert (SwiGLU MLP) voi output clamp."""
    def __init__(self, hidden_dim: int, expert_dim: int):
        super().__init__()
        self.w_gate = nn.Linear(hidden_dim, expert_dim, bias=False)
        self.w_up = nn.Linear(hidden_dim, expert_dim, bias=False)
        self.w_down = nn.Linear(expert_dim, hidden_dim, bias=False)
        self.act = nn.SiLU()

    def forward(self, x):
        # [NaN guard 2] Clamp output chan explosion
        out = self.w_down(self.act(self.w_gate(x)) * self.w_up(x))
        return torch.clamp(out, -10.0, 10.0)


class MoELayer(nn.Module):
    """
    Mixture of Experts voi top-k routing + level-aware + NaN safeguards.

    Training: dense (compute all experts) cho gradient flow.
    Inference: sparse (chi top-k) cho toc do.
    """
    def __init__(
        self,
        hidden_dim: int,
        expert_dim: int,
        num_experts: int = 40,
        top_k: int = 4,
        num_levels: int = 8,
        load_balance_weight: float = 0.01,
        z_loss_weight: float = 0.001,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.load_balance_weight = load_balance_weight
        self.z_loss_weight = z_loss_weight

        self.experts = nn.ModuleList([
            Expert(hidden_dim, expert_dim) for _ in range(num_experts)
        ])
        self.router = nn.Linear(hidden_dim, num_experts, bias=False)
        self.level_router_emb = nn.Embedding(num_levels, hidden_dim)

        # Init: router nho de bat dau gan uniform
        nn.init.normal_(self.router.weight, std=0.01)
        nn.init.normal_(self.level_router_emb.weight, std=0.02)

        # Track expert usage (cho monitoring)
        self.register_buffer("expert_usage", torch.zeros(num_experts))

    def _route(self, x, level_ids):
        """Router: chon top-k experts cho moi token."""
        if level_ids is not None:
            if level_ids.dim() == 1:
                level_ids = level_ids.unsqueeze(0).expand(x.shape[0], -1)
            route_in = x + self.level_router_emb(level_ids)
        else:
            route_in = x
        return self.router(route_in)  # (B, T, E) logits

    def forward(
        self, x: torch.Tensor, level_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass — auto sparse if VRAM constrained."""
        # Check available VRAM: if < 50GB, use sparse (memory-efficient)
        free_gb = torch.cuda.mem_get_info()[0] / 1e9 if x.is_cuda else 999
        if free_gb < 50:
            return self.sparse_forward_grad(x, level_ids)
        return self._dense_forward(x, level_ids)

    def _dense_forward(
        self, x: torch.Tensor, level_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Dense: compute all experts (full VRAM, best gradient flow)."""
        B, T, C = x.shape

        logits = self._route(x, level_ids)  # (B, T, E)

        # [NaN guard 1] Router z-loss: phat logits lon
        z_loss = torch.mean(torch.logsumexp(logits.float(), dim=-1) ** 2)

        # Top-k weights
        topk_w, topk_idx = torch.topk(
            F.softmax(logits.float(), dim=-1), self.top_k, dim=-1
        )  # (B, T, k)

        # Expert mask: (B, T, E) — weights cho moi expert duoc chon
        expert_mask = torch.zeros(
            B, T, self.num_experts, device=x.device, dtype=torch.float32
        )
        for k in range(self.top_k):
            expert_mask.scatter_(-1, topk_idx[..., k:k+1], topk_w[..., k:k+1])

        # Dense: compute all experts
        all_out = torch.stack(
            [e(x) for e in self.experts], dim=-2
        )  # (B, T, E, C)

        # [NaN guard 4] fp32 weighted sum
        output = (all_out.float() * expert_mask.unsqueeze(-1)).sum(dim=2).to(x.dtype)

        # [NaN guard 3] Load balance voi epsilon
        with torch.no_grad():
            sel = torch.zeros(self.num_experts, device=x.device)
            for k in range(self.top_k):
                sel.scatter_add_(0, topk_idx[..., k].reshape(-1),
                                torch.ones(B * T, device=x.device))
            sel = (sel + 1e-6) / (sel.sum() + self.num_experts * 1e-6)
            router_p = F.softmax(logits.float(), dim=-1).mean(dim=(0, 1))
            router_p = (router_p + 1e-6) / (router_p.sum() + self.num_experts * 1e-6)
            self.expert_usage.mul_(0.99).add_(sel, alpha=0.01)

        aux_loss = (
            self.load_balance_weight * self.num_experts * torch.sum(sel * router_p)
            + self.z_loss_weight * z_loss
        )
        return output, aux_loss

    @torch.no_grad()
    def sparse_forward(self, x, level_ids=None):
        """Sparse inference: chi compute top-k experts ( nhanh 10x )."""
        B, T, C = x.shape
        logits = self._route(x, level_ids)
        topk_w, topk_idx = torch.topk(
            F.softmax(logits.float(), dim=-1), self.top_k, dim=-1
        )
        output = torch.zeros_like(x)
        for k in range(self.top_k):
            w = topk_w[..., k].to(x.dtype)
            idx = topk_idx[..., k]
            for e in range(self.num_experts):
                mask = idx == e
                if mask.any():
                    output[mask] += w[mask].unsqueeze(-1) * self.experts[e](x[mask])
        return output

    def sparse_forward_grad(self, x, level_ids=None):
        """Sparse training: only top-k experts, gradients flow through router."""
        B, T, C = x.shape
        logits = self._route(x, level_ids)

        # Z-loss
        z_loss = torch.mean(torch.logsumexp(logits.float(), dim=-1) ** 2)

        topk_w, topk_idx = torch.topk(
            F.softmax(logits.float(), dim=-1), self.top_k, dim=-1
        )

        # Group by expert: compute only selected experts
        output = torch.zeros_like(x)
        for e in range(self.num_experts):
            # Find tokens routed to this expert (in any of top-k slots)
            expert_mask = torch.zeros(B, T, dtype=torch.bool, device=x.device)
            for k in range(self.top_k):
                expert_mask |= (topk_idx[..., k] == e)

            if expert_mask.any():
                # Weight for this expert per token
                weight = torch.zeros(B, T, device=x.device, dtype=torch.float32)
                for k in range(self.top_k):
                    weight = torch.where(
                        topk_idx[..., k] == e,
                        topk_w[..., k], weight
                    )
                tokens = x[expert_mask]
                expert_out = self.experts[e](tokens)
                output[expert_mask] += (
                    weight[expert_mask].unsqueeze(-1).to(x.dtype) * expert_out
                )

        # Load balance
        with torch.no_grad():
            sel = torch.zeros(self.num_experts, device=x.device)
            for k in range(self.top_k):
                sel.scatter_add_(0, topk_idx[..., k].reshape(-1),
                                torch.ones(B * T, device=x.device))
            sel = (sel + 1e-6) / (sel.sum() + self.num_experts * 1e-6)
            router_p = F.softmax(logits.float(), dim=-1).mean(dim=(0, 1))
            router_p = (router_p + 1e-6) / (router_p.sum() + self.num_experts * 1e-6)
            self.expert_usage.mul_(0.99).add_(sel, alpha=0.01)

        aux_loss = (
            self.load_balance_weight * self.num_experts * torch.sum(sel * router_p.detach())
            + self.z_loss_weight * z_loss
        )
        return output, aux_loss


class MoETransformerBlock(nn.Module):
    """Transformer block: attention + MoE (thay MLP)."""
    def __init__(self, dim, n_heads, dropout, expert_dim, num_experts, top_k, num_levels):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.qkv_proj = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.moe = MoELayer(dim, expert_dim, num_experts, top_k, num_levels)
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.dropout = dropout

    def forward(self, x, attn_mask=None, rope_cos_sin=None, level_ids=None, positions=None):
        B, T, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv_proj(h).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if rope_cos_sin is not None:
            q = apply_rope(q, rope_cos_sin[0], rope_cos_sin[1], positions)
            k = apply_rope(k, rope_cos_sin[0], rope_cos_sin[1], positions)
        attn = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0
        )
        attn = attn.transpose(1, 2).reshape(B, T, C)
        x = x + self.out_proj(attn)

        h = self.norm2(x)
        if not self.training:
            moe_out = self.moe.sparse_forward(h, level_ids)
            aux = torch.tensor(0.0, device=x.device)
        else:
            moe_out, aux = self.moe(h, level_ids)
        x = x + moe_out
        return x, aux
