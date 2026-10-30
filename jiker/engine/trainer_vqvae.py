"""
Huấn luyện Giai đoạn 1: Multiscale VQ-VAE Tokenizer.
Nhiệm vụ của Thành viên A:
- Huấn luyện VQ-VAE nén câu tiếng Việt & Code thành K tầng concept rời rạc.
- Nghiệm thu: Độ chính xác tái tạo (Reconstruction Accuracy) > 99.8%.
"""

import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Optional
from jiker.tokenizer.vqvae import MultiscaleVQVAE
from jiker.tokenizer.bpe import VietnameseBPETokenizer

def train_stage1_vqvae(
    model: MultiscaleVQVAE,
    tokenizer: VietnameseBPETokenizer,
    dataloader: DataLoader,
    num_epochs: int = 10,
    lr: float = 3e-4,
    device: str = "cpu",
    checkpoint_out: str = "tokenizer_vqvae.pt",
) -> MultiscaleVQVAE:
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    print(f"\n[Huấn luyện Giai đoạn 1] VQ-VAE Tokenizer")
    print(f"Thiết bị: {device} | Số epochs: {num_epochs} | Kích thước Codebook: {model.vq.codebook_size}")
    print(f"Các tầng phân cấp: {model.levels}")

    step = 0
    for epoch in range(1, num_epochs + 1):
        model.train()
        total_recon_loss = 0.0
        total_vq_loss = 0.0
        total_tokens = 0
        correct_tokens = 0

        for batch_tokens in dataloader:
            batch_tokens = batch_tokens.to(device)
            optimizer.zero_grad()

            logits, vq_loss, _ = model(batch_tokens)

            # Hàm mất mát tái tạo: Cross Entropy giữa logits và token ban đầu
            B, L, V = logits.shape
            recon_loss = F.cross_entropy(
                logits.view(-1, V),
                batch_tokens.view(-1),
                ignore_index=tokenizer.pad_token_id,
            )

            total_loss = recon_loss + vq_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # Thống kê độ chính xác
            preds = logits.argmax(dim=-1)
            mask = batch_tokens != tokenizer.pad_token_id
            correct_tokens += ((preds == batch_tokens) & mask).sum().item()
            total_tokens += mask.sum().item()

            total_recon_loss += recon_loss.item()
            total_vq_loss += vq_loss.item()
            step += 1

        accuracy = (correct_tokens / max(1, total_tokens)) * 100
        avg_recon = total_recon_loss / len(dataloader)
        avg_vq = total_vq_loss / len(dataloader)

        print(
            f"Epoch {epoch:02d}/{num_epochs:02d} | Step {step} | "
            f"Recon Loss: {avg_recon:.4f} | VQ Loss: {avg_vq:.4f} | "
            f"Độ chính xác tái tạo: {accuracy:.2f}%"
        )

        # In mẫu kiểm chứng trực quan bằng mắt người
        if epoch % max(1, num_epochs // 3) == 0:
            model.eval()
            with torch.no_grad():
                sample = batch_tokens[0:1]
                rec_logits, _, _ = model(sample)
                rec_ids = rec_logits.argmax(dim=-1)[0].tolist()
                orig_ids = sample[0].tolist()
                print(f"  [Kiểm chứng trực quan]")
                print(f"  Gốc:     {tokenizer.decode(orig_ids)[:60]}...")
                print(f"  Tái tạo: {tokenizer.decode(rec_ids)[:60]}...")

    # Lưu trọng số checkpoint
    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_out)) or ".", exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "levels": model.levels,
        "vocab_size": model.vocab_size,
        "embed_dim": model.embed_dim,
    }, checkpoint_out)
    print(f"\n>>> Đã lưu checkpoint VQ-VAE thành công tại: {checkpoint_out}")
    return model
