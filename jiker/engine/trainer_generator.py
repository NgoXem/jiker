"""
Huấn luyện Giai đoạn 2: Jiker Next-Concept Transformer Generator.
Nhiệm vụ của Thành viên B:
- Khóa (freeze) VQ-VAE đã huấn luyện từ Giai đoạn 1.
- Huấn luyện Generator sinh song song từng tầng concept dựa trên Prompt Prefix.
- Tích hợp Conditioning Corruption chống trôi lỗi khi suy luận thực tế.
"""

import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import List

from jiker.tokenizer.vqvae import MultiscaleVQVAE
from jiker.model.generator import JikerNextConceptTransformer
from .corruption import ConditioningCorruptor

def train_stage2_generator(
    generator: JikerNextConceptTransformer,
    vqvae: MultiscaleVQVAE,
    dataloader: DataLoader,
    num_epochs: int = 10,
    lr: float = 3e-4,
    device: str = "cpu",
    corruption_start: float = 0.40,
    corruption_end: float = 0.05,
    loss_alpha: float = 0.5,
    checkpoint_out: str = "jiker_generator.pt",
) -> JikerNextConceptTransformer:
    # Đóng băng hoàn toàn Tokenizer VQ-VAE trước khi train Generator
    vqvae.eval()
    for param in vqvae.parameters():
        param.requires_grad = False

    generator.to(device)
    vqvae.to(device)

    optimizer = torch.optim.AdamW(generator.parameters(), lr=lr, weight_decay=0.01)
    corruptor = ConditioningCorruptor(
        num_levels=len(generator.levels),
        codebook_size=vqvae.vq.codebook_size,
        corruption_start=corruption_start,
        corruption_end=corruption_end,
    )

    # Tính trọng số cho từng tầng theo công thức bài báo: w_k propto l_k^(-alpha)
    levels = generator.levels
    raw_weights = [l_k ** (-loss_alpha) for l_k in levels]
    sum_w = sum(raw_weights)
    level_weights = [w / sum_w for w in raw_weights]

    print(f"\n[Huấn luyện Giai đoạn 2] Jiker Next-Concept Generator")
    print(f"Thiết bị: {device} | Số epochs: {num_epochs} | Chiều dài Prefix: {generator.prefix_length}")
    print(f"Trọng số từng tầng: {[round(w, 3) for w in level_weights]}")

    step = 0
    for epoch in range(1, num_epochs + 1):
        generator.train()
        total_loss_epoch = 0.0

        for batch in dataloader:
            prefix_ids = batch["prefix_ids"].to(device) # (B, P)
            target_ids = batch["target_ids"].to(device) # (B, L)
            B = prefix_ids.shape[0]

            optimizer.zero_grad()

            with torch.no_grad():
                # Mã hóa target_ids thành ground-truth codes cho toàn bộ K tầng
                true_codes = vqvae.encode(target_ids) # List of (B, l_k)

                # Chuẩn bị stacked inputs cho Generator có áp dụng Conditioning Corruption
                z_hat = torch.zeros(B, generator.target_length, generator.embed_dim, device=device)
                input_blocks = []

                # Tầng 0 đầu vào là vector 0 (hoặc truy vấn khởi tạo)
                l_0 = levels[0]
                q_0 = torch.zeros(B, l_0, generator.embed_dim, device=device)
                input_blocks.append(q_0)

                # Các tầng tiếp theo nhận cumulative reconstruction z_hat đã làm nhiễu
                for k in range(len(levels) - 1):
                    # Làm nhiễu mã trước khi chuyển thành embedding đầu vào
                    corrupted_code_k = corruptor.corrupt(true_codes[k], k)
                    z_q_k = vqvae.vq.embeddings[k](corrupted_code_k)
                    
                    z_hat, next_in = vqvae.vq.get_next_autoregressive_input(k, z_hat, z_q_k)
                    input_blocks.append(next_in)

                stacked_level_inputs = torch.cat(input_blocks, dim=1) # (B, sum(levels), d)

            # Forward pass Generator dự đoán tất cả K tầng trong 1 forward pass duy nhất
            all_logits = generator.forward_train(prefix_ids, stacked_level_inputs)

            # Tính hàm mất mát Cross Entropy có trọng số
            batch_loss = torch.tensor(0.0, device=device)
            for k, (logits_k, true_k) in enumerate(zip(all_logits, true_codes)):
                ce_k = F.cross_entropy(logits_k.view(-1, logits_k.size(-1)), true_k.view(-1))
                batch_loss = batch_loss + level_weights[k] * ce_k

            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
            optimizer.step()

            total_loss_epoch += batch_loss.item()
            step += 1

        avg_loss = total_loss_epoch / len(dataloader)
        print(f"Epoch {epoch:02d}/{num_epochs:02d} | Step {step} | Generator NCM Loss: {avg_loss:.4f}")

    # Lưu checkpoint Generator
    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_out)) or ".", exist_ok=True)
    torch.save({
        "generator_state_dict": generator.state_dict(),
        "hidden_dim": generator.hidden_dim,
        "prefix_length": generator.prefix_length,
        "levels": generator.levels,
    }, checkpoint_out)
    print(f"\n>>> Đã lưu checkpoint Generator thành công tại: {checkpoint_out}")
    return generator
