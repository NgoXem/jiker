"""
Huấn luyện Giai đoạn 1: Multiscale VQ-VAE Tokenizer.
Nhiệm vụ của Thành viên A:
- Huấn luyện VQ-VAE nén câu tiếng Việt & Code thành K tầng concept rời rạc.
- Nghiệm thu: Độ chính xác tái tạo (Reconstruction Accuracy) > 99.8%.

Sửa đổi so với bản gốc (rút ra từ bản NCM-vi đã kiểm chứng đạt 99.8% recon):
1. Learning rate schedule: warmup tuyến tính + cosine decay thay vì LR cố định.
2. Tự động dùng bf16 autocast khi chạy trên CUDA (nhanh ~2 lần, không đổi kết quả).
3. Thêm tập kiểm định tùy chọn (val_dataloader) - đo recon accuracy bằng đúng
   đường suy luận `model.reconstruct()` thay vì đo trên forward_train đang bật
   Nested Dropout (bản tái tạo bị cắt tầng, số liệu thấp bất thường).
4. Lưu checkpoint tốt nhất theo val accuracy (không chỉ checkpoint cuối).
5. In thêm mức sử dụng codebook (codebook utilization) để theo dõi dead codes.
"""

import math
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Optional
from jiker.tokenizer.vqvae import MultiscaleVQVAE
from jiker.tokenizer.bpe import VietnameseBPETokenizer


def _lr_at(step: int, total_steps: int, warmup: int, base_lr: float, min_lr: float) -> float:
    """Warmup tuyến tính rồi cosine decay về min_lr."""
    if total_steps <= 0:
        return base_lr
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total_steps - warmup)
    p = min(max(p, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * p))


@torch.no_grad()
def evaluate_recon_accuracy(model, tokenizer, dataloader, device) -> float:
    """Đo độ chính xác tái tạo bằng đúng đường suy luận (reconstruct)."""
    model.eval()
    correct, total = 0, 0
    for batch_tokens in dataloader:
        batch_tokens = batch_tokens.to(device)
        pad_mask = batch_tokens != tokenizer.pad_token_id
        logits = model.reconstruct(batch_tokens)
        preds = logits.argmax(dim=-1)
        correct += ((preds == batch_tokens) & pad_mask).sum().item()
        total += pad_mask.sum().item()
    model.train()
    return (correct / max(1, total)) * 100.0


def train_stage1_vqvae(
    model: MultiscaleVQVAE,
    tokenizer: VietnameseBPETokenizer,
    dataloader: DataLoader,
    num_epochs: int = 10,
    lr: float = 3e-4,
    device: str = "cpu",
    checkpoint_out: str = "tokenizer_vqvae.pt",
    val_dataloader: Optional[DataLoader] = None,
    warmup_steps: int = 100,
    min_lr: float = 3e-5,
) -> MultiscaleVQVAE:
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    use_amp = device.startswith("cuda")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    total_steps = num_epochs * max(1, len(dataloader))
    global_step = 0

    print(f"\n[Huấn luyện Giai đoạn 1] VQ-VAE Tokenizer")
    print(f"Thiết bị: {device} | Số epochs: {num_epochs} | Kích thước Codebook: {model.vq.codebook_size}")
    print(f"Các tầng phân cấp: {model.levels} | Tổng số bước: {total_steps}")

    best_val_acc = -1.0

    for epoch in range(1, num_epochs + 1):
        model.train()
        total_recon_loss = 0.0
        total_vq_loss = 0.0
        total_tokens = 0
        correct_tokens = 0

        for batch_tokens in dataloader:
            batch_tokens = batch_tokens.to(device)

            # Cosine LR schedule với warmup
            lr_now = _lr_at(global_step, total_steps, warmup_steps, lr, min_lr)
            for g in optimizer.param_groups:
                g["lr"] = lr_now

            optimizer.zero_grad()

            if use_amp:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    logits, vq_loss, _ = model(batch_tokens)
                    B, L, V = logits.shape
                    recon_loss = F.cross_entropy(
                        logits.view(-1, V), batch_tokens.view(-1),
                        ignore_index=tokenizer.pad_token_id,
                    )
                    total_loss = recon_loss + vq_loss
            else:
                logits, vq_loss, _ = model(batch_tokens)
                B, L, V = logits.shape
                recon_loss = F.cross_entropy(
                    logits.view(-1, V), batch_tokens.view(-1),
                    ignore_index=tokenizer.pad_token_id,
                )
                total_loss = recon_loss + vq_loss

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # Thống kê độ chính xác (trên đường forward_train, chỉ để theo dõi)
            preds = logits.argmax(dim=-1)
            pad_mask = batch_tokens != tokenizer.pad_token_id
            correct_tokens += ((preds == batch_tokens) & pad_mask).sum().item()
            total_tokens += pad_mask.sum().item()

            total_recon_loss += recon_loss.item()
            total_vq_loss += vq_loss.item()
            global_step += 1

        accuracy = (correct_tokens / max(1, total_tokens)) * 100
        avg_recon = total_recon_loss / len(dataloader)
        avg_vq = total_vq_loss / len(dataloader)

        val_msg = ""
        if val_dataloader is not None:
            val_acc = evaluate_recon_accuracy(model, tokenizer, val_dataloader, device)
            val_msg = f" | Recon val (đường suy luận): {val_acc:.3f}%"
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                _save_checkpoint(model, checkpoint_out)
                val_msg += " (best - đã lưu)"

        print(
            f"Epoch {epoch:02d}/{num_epochs:02d} | Recon Loss: {avg_recon:.4f} | "
            f"VQ Loss: {avg_vq:.4f} | Accuracy train: {accuracy:.2f}%{val_msg}"
        )

        # In mức sử dụng codebook để theo dõi dead codes
        if epoch % max(1, num_epochs // 3) == 0:
            util = model.vq.codebook_utilization()
            print(f"  [Codebook utilization] {[f'{u:.2f}' for u in util]}")

    # Nếu không có val set thì lưu checkpoint cuối cùng
    if val_dataloader is None or best_val_acc < 0:
        _save_checkpoint(model, checkpoint_out)

    print(f"\n>>> Đã lưu checkpoint VQ-VAE tại: {checkpoint_out}")
    return model


def _save_checkpoint(model: MultiscaleVQVAE, checkpoint_out: str):
    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_out)) or ".", exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "levels": model.levels,
        "vocab_size": model.vocab_size,
        "embed_dim": model.embed_dim,
        "codebook_size": model.vq.codebook_size,
    }, checkpoint_out)
