"""
Huấn luyện Giai đoạn 2: Jiker Next-Concept Transformer Generator.
Nhiệm vụ của Thành viên B:
- Khóa (freeze) VQ-VAE đã huấn luyện từ Giai đoạn 1.
- Huấn luyện Generator sinh song song từng tầng concept dựa trên Prompt Prefix.
- Tích hợp Conditioning Corruption chống trôi lỗi khi suy luận thực tế.

Sửa đổi so với bản gốc:
1. Khối query tầng 0 giờ do Generator tự thêm bên trong (learned query) -
   `stacked_level_inputs` chỉ còn chứa điều kiện các tầng 1..K-1, đảm bảo
   train và generate dùng Y HỆT một nguồn đầu vào tầng 0.
2. Cosine LR schedule + warmup (thay LR cố định) - recipe đã kiểm chứng.
3. bf16 autocast tự động trên CUDA.
4. Corruption mặc định 0.25 -> 0.05 (mức "vừa phải" theo khuyến nghị paper).
5. Thêm val_dataloader tùy chọn: đo loss trên tập kiểm định với corruption
   cố định seed, lưu checkpoint tốt nhất theo val.
"""

import math
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import List, Optional

from jiker.tokenizer.vqvae import MultiscaleVQVAE
from jiker.model.generator import JikerNextConceptTransformer
from .corruption import ConditioningCorruptor
from .trainer_vqvae import _lr_at


def train_stage2_generator(
    generator: JikerNextConceptTransformer,
    vqvae: MultiscaleVQVAE,
    dataloader: DataLoader,
    num_epochs: int = 10,
    lr: float = 3e-4,
    device: str = "cpu",
    corruption_start: float = 0.25,
    corruption_end: float = 0.05,
    loss_alpha: float = 0.5,
    checkpoint_out: str = "jiker_generator.pt",
    val_dataloader: Optional[DataLoader] = None,
    warmup_steps: int = 100,
    min_lr: float = 3e-5,
) -> JikerNextConceptTransformer:
    # Đóng băng hoàn toàn Tokenizer VQ-VAE trước khi train Generator
    vqvae.eval()
    for param in vqvae.parameters():
        param.requires_grad_(False)

    generator.to(device)
    vqvae.to(device)

    optimizer = torch.optim.AdamW(generator.parameters(), lr=lr, weight_decay=0.01)
    corruptor = ConditioningCorruptor(
        num_levels=len(generator.levels),
        codebook_size=vqvae.vq.codebook_size,
        corruption_start=corruption_start,
        corruption_end=corruption_end,
    )

    # Trọng số từng tầng theo công thức bài báo: w_k proportional to l_k^(-alpha)
    levels = generator.levels
    raw_weights = [l_k ** (-loss_alpha) for l_k in levels]
    sum_w = sum(raw_weights)
    level_weights = [w / sum_w for w in raw_weights]

    use_amp = device.startswith("cuda")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    total_steps = num_epochs * max(1, len(dataloader))
    global_step = 0

    print(f"\n[Huấn luyện Giai đoạn 2] Jiker Next-Concept Generator")
    print(f"Thiết bị: {device} | Số epochs: {num_epochs} | Chiều dài Prefix: {generator.prefix_length}")
    print(f"Trọng số từng tầng: {[round(w, 3) for w in level_weights]}")
    print(f"Tỷ lệ corruption: {[round(r, 3) for r in corruptor.corruption_rates]}")

    def compute_loss(batch, generator, vqvae, corruptor, device):
        prefix_ids = batch["prefix_ids"].to(device)  # (B, P)
        target_ids = batch["target_ids"].to(device)  # (B, L)
        B = prefix_ids.shape[0]

        with torch.no_grad():
            # Mã hóa target_ids thành ground-truth codes cho toàn bộ K tầng
            true_codes = vqvae.encode(target_ids)  # List of (B, l_k)

            # Dựng điều kiện các tầng 1..K-1 từ mã đã làm nhiễu
            # (khối query tầng 0 do Generator tự thêm bên trong bằng learned query)
            z_hat = torch.zeros(B, generator.target_length, generator.embed_dim, device=device)
            input_blocks = []
            for k in range(len(levels) - 1):
                corrupted_code_k = corruptor.corrupt(true_codes[k], k)
                z_q_k = vqvae.vq.embeddings[k](corrupted_code_k)
                z_hat, next_in = vqvae.vq.get_next_autoregressive_input(k, z_hat, z_q_k)
                input_blocks.append(next_in)
            stacked_level_inputs = torch.cat(input_blocks, dim=1)  # (B, sum(levels[1:]), d)

        # Forward pass Generator dự đoán tất cả K tầng trong 1 lượt duy nhất
        all_logits = generator.forward_train(prefix_ids, stacked_level_inputs)

        # Cross Entropy có trọng số theo tầng
        batch_loss = torch.tensor(0.0, device=device)
        for k, (logits_k, true_k) in enumerate(zip(all_logits, true_codes)):
            ce_k = F.cross_entropy(logits_k.view(-1, logits_k.size(-1)), true_k.view(-1))
            batch_loss = batch_loss + level_weights[k] * ce_k
        return batch_loss

    best_val = float("inf")

    for epoch in range(1, num_epochs + 1):
        generator.train()
        total_loss_epoch = 0.0

        for batch in dataloader:
            lr_now = _lr_at(global_step, total_steps, warmup_steps, lr, min_lr)
            for g in optimizer.param_groups:
                g["lr"] = lr_now

            optimizer.zero_grad()

            if use_amp:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    batch_loss = compute_loss(batch, generator, vqvae, corruptor, device)
            else:
                batch_loss = compute_loss(batch, generator, vqvae, corruptor, device)

            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
            optimizer.step()

            total_loss_epoch += batch_loss.item()
            global_step += 1

        avg_loss = total_loss_epoch / max(1, len(dataloader))
        val_msg = ""
        if val_dataloader is not None:
            generator.eval()
            with torch.no_grad():
                val_loss, n = 0.0, 0
                for batch in val_dataloader:
                    if use_amp:
                        with torch.autocast(device_type="cuda", dtype=amp_dtype):
                            l = compute_loss(batch, generator, vqvae, corruptor, device)
                    else:
                        l = compute_loss(batch, generator, vqvae, corruptor, device)
                    val_loss += l.item()
                    n += 1
                val_loss /= max(1, n)
            generator.train()
            val_msg = f" | Val loss: {val_loss:.4f}"
            if val_loss < best_val:
                best_val = val_loss
                _save_checkpoint(generator, checkpoint_out)
                val_msg += " (best - đã lưu)"

        print(f"Epoch {epoch:02d}/{num_epochs:02d} | Generator NCM Loss: {avg_loss:.4f}{val_msg}")

    if val_dataloader is None or best_val == float("inf"):
        _save_checkpoint(generator, checkpoint_out)

    print(f"\n>>> Đã lưu checkpoint Generator tại: {checkpoint_out}")
    return generator


def _save_checkpoint(generator: JikerNextConceptTransformer, checkpoint_out: str):
    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_out)) or ".", exist_ok=True)
    torch.save({
        "generator_state_dict": generator.state_dict(),
        "hidden_dim": generator.hidden_dim,
        "prefix_length": generator.prefix_length,
        "levels": generator.levels,
    }, checkpoint_out)
