"""
Huấn luyện VQ-VAE Stage 1 Hoàn Toàn Mới (From Scratch) trên Modal 16-CPU:
- 100% Random weights initialization (KHÔNG nạp checkpoint cũ nào).
- Vocab size: 4096 (chuẩn từ checkpoints_v2/vocab.json).
- 8 tầng coarse-to-fine: [1, 4, 8, 16, 24, 32, 48, 64].
- Dữ liệu đa miền: Code Python + vi-alpaca + Toán + Hội thoại.
- Đánh giá tái tạo thực tế trên cả Code và Tiếng Việt.
"""

import os
import sys
import time
import math
import modal

app = modal.App("jiker-vqvae-scratch-train")
volume = modal.Volume.from_name("jiker-data-volume", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "numpy",
        "regex",
    )
    .add_local_file("checkpoints_v2/vocab.json", remote_path="/root/vocab.json")
    .add_local_file("data/processed/scratch_texts_balanced_vqvae.txt", remote_path="/root/scratch_texts.txt")
    .add_local_python_source("jiker")
)


@app.function(
    image=image,
    cpu=16,
    volumes={"/vol": volume},
    timeout=3600,
)
def train_vqvae_on_modal_cpu(num_epochs: int = 5, batch_size: int = 64, lr: float = 3e-4):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    import numpy as np

    torch.set_num_threads(16)
    print("=" * 70)
    print("KHỞI ĐỘNG HUẤN LUYỆN VQ-VAE STAGE 1 MỚI 100% TỪ SCRATCH (MODAL 16-CPU)")
    print(f"Số luồng CPU: {torch.get_num_threads()} | PyTorch: {torch.__version__}")
    print("=" * 70)

    from jiker.tokenizer.bpe import VietnameseBPETokenizer
    from jiker.tokenizer.vqvae import MultiscaleVQVAE
    from jiker.engine.trainer_vqvae import _lr_at

    tok = VietnameseBPETokenizer("/root/vocab.json")
    vocab_size = len(tok.vocab)
    print(f"Đã nạp BPE Tokenizer mới: {vocab_size} tokens.")

    # Khởi tạo VQ-VAE hoàn toàn mới từ ngẫu nhiên
    levels = [1, 4, 8, 16, 24, 32, 48, 64]
    ctx = 64
    embed_dim = 256
    codebook_size = 2048

    model = MultiscaleVQVAE(
        vocab_size=vocab_size,
        target_length=ctx,
        embed_dim=embed_dim,
        levels=levels,
        codebook_size=codebook_size,
        commitment_cost=0.25,
        ema_decay=0.99,
        nested_dropout=0.5,
        pad_id=tok.pad_token_id,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Mô hình VQ-VAE mới khởi tạo ngẫu nhiên: {n_params/1e6:.2f}M tham số | 8 tầng: {levels}")

    # Đọc dữ liệu scratch_texts.txt và mã hóa thành blocks
    print("Đang nạp và mã hóa dữ liệu huấn luyện...")
    t0 = time.time()
    lines = []
    with open("/root/scratch_texts.txt", "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            s = line.strip()
            if s:
                lines.append(s)
            if len(lines) >= 120000:
                break

    print(f"Đã đọc {len(lines)} câu đa miền. Đang mã hóa BPE...")
    all_tokens = []
    for l in lines:
        all_tokens.extend(tok.encode(l, add_eos=True))

    arr = np.array(all_tokens, dtype=np.int64)
    n_blocks = len(arr) // ctx
    blocks = arr[: n_blocks * ctx].reshape(n_blocks, ctx)
    print(f"Tổng số token: {len(arr):,} -> {n_blocks:,} blocks (CTX = {ctx}) | Mất {time.time()-t0:.1f}s")

    # Chia train / validation (95% / 5%)
    n_val = min(1000, int(n_blocks * 0.05))
    n_train = n_blocks - n_val
    train_blocks = blocks[:n_train]
    val_blocks = blocks[n_train:]

    class BlockDataset(Dataset):
        def __init__(self, data):
            self.data = data
        def __len__(self):
            return len(self.data)
        def __getitem__(self, idx):
            return torch.from_numpy(self.data[idx])

    train_loader = DataLoader(BlockDataset(train_blocks), batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(BlockDataset(val_blocks), batch_size=batch_size, shuffle=False)

    print(f"Phân chia: {len(train_loader)} batches train | {len(val_loader)} batches val (Batch size: {batch_size})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = num_epochs * len(train_loader)
    warmup_steps = 150
    min_lr = 3e-5
    global_step = 0
    best_val_loss = 1e9

    print("\n--- BẮT ĐẦU HUẤN LUYỆN VQ-VAE STAGE 1 (ZERO CHECKPOINT) ---")
    t_start = time.time()

    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_recon_loss = 0.0
        epoch_vq_loss = 0.0
        t_epoch = time.time()

        for batch_tokens in train_loader:
            lr_now = _lr_at(global_step, total_steps, warmup_steps, lr, min_lr)
            for g in optimizer.param_groups:
                g["lr"] = lr_now

            optimizer.zero_grad(set_to_none=True)
            logits, vq_loss, _ = model(batch_tokens)
            B, L, V = logits.shape
            recon_loss = F.cross_entropy(
                logits.view(-1, V), batch_tokens.view(-1),
                ignore_index=tok.pad_token_id,
            )
            total_loss = recon_loss + vq_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_recon_loss += recon_loss.item()
            epoch_vq_loss += vq_loss.item()
            global_step += 1

            if global_step % 100 == 0 or global_step == total_steps:
                dt = time.time() - t_epoch
                speed = 100 / max(0.1, dt)
                eta = (total_steps - global_step) / max(0.1, speed)
                print(f"Step {global_step:04d}/{total_steps:04d} | Epoch {epoch}/{num_epochs} | LR: {lr_now:.2e} | "
                      f"Recon Loss: {recon_loss.item():.4f} | VQ Loss: {vq_loss.item():.4f} | Tốc độ: {speed:.1f} step/s | ETA: {eta:.0f}s")
                t_epoch = time.time()

        # Đánh giá validation cuối mỗi epoch
        model.eval()
        val_recon = 0.0
        val_tokens = 0
        val_correct = 0
        with torch.no_grad():
            for val_batch in val_loader:
                logits = model.reconstruct(val_batch)
                B, L, V = logits.shape
                loss = F.cross_entropy(
                    logits.view(-1, V), val_batch.view(-1),
                    ignore_index=tok.pad_token_id,
                )
                val_recon += loss.item() * len(val_batch)
                preds = logits.argmax(dim=-1)
                mask = val_batch != tok.pad_token_id
                val_correct += ((preds == val_batch) & mask).sum().item()
                val_tokens += mask.sum().item()

        avg_val_loss = val_recon / max(1, len(val_blocks))
        recon_acc = (val_correct / max(1, val_tokens)) * 100.0
        print(f"\n--- KẾT THÚC EPOCH {epoch}/{num_epochs} | Val Loss: {avg_val_loss:.4f} | Recon Acc (Toàn 8 tầng): {recon_acc:.2f}% ---")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            ckpt_dict = {
                "model_state_dict": model.state_dict(),
                "levels": levels,
                "vocab_size": vocab_size,
                "embed_dim": embed_dim,
                "codebook_size": codebook_size,
                "recon_acc": recon_acc,
                "best_val_loss": best_val_loss,
            }
            os.makedirs("/vol/checkpoints", exist_ok=True)
            torch.save(ckpt_dict, "/vol/checkpoints/tokenizer_v2_best.pt")
            print(f"  --> [BEST] Đã lưu Checkpoint tối ưu mới tại /vol/checkpoints/tokenizer_v2_best.pt (Acc: {recon_acc:.2f}%)")

    # Kiểm tra thực tế tái tạo các mẫu Code và Tiếng Việt
    print("\n" + "=" * 70)
    print("KIỂM TRA TÁI TẠO ĐỘC LẬP BẰNG MODEL.RECONSTRUCT() CỦA VQ-VAE MỚI:")
    print("=" * 70)
    test_cases = [
        "def two_sum(nums, target): return []",
        "class Solution: def search(self, nums, target): pass",
        "x = y * 2 + 1",
        "for i in range(10): print(i)",
        "Dạ chào buổi sáng anh yêu! Anh ngủ có ngon giấc không nè?",
        "Thương anh quá à! Mau cất balo rồi đi tắm nước ấm nha anh."
    ]
    model.eval()
    with torch.no_grad():
        for tc in test_cases:
            ids = tok.encode(tc)
            pad_id = tok.pad_token_id
            padded = ids + [pad_id] * (ctx - len(ids))
            x_tc = torch.tensor([padded], dtype=torch.long)
            logits = model.reconstruct(x_tc)
            preds = logits.argmax(dim=-1)[0].tolist()
            recon_str = tok.decode(preds[:len(ids)])
            match = (tc == recon_str)
            print(f"GỐC:     {tc}")
            print(f"TÁI TẠO: {recon_str}")
            print(f"CHÍNH XÁC: {'ĐÚNG 100%' if match else 'SAI'}")
            print("-" * 50)

    volume.commit()
    with open("/vol/checkpoints/tokenizer_v2_best.pt", "rb") as f:
        ckpt_bytes = f.read()

    return best_val_loss, ckpt_bytes


@app.local_entrypoint()
def main(epochs: int = 5):
    print(f"Đang gửi job huấn luyện VQ-VAE Stage 1 ({epochs} epochs) lên Modal 16-CPU...")
    best_loss, ckpt_bytes = train_vqvae_on_modal_cpu.remote(num_epochs=epochs)

    os.makedirs("checkpoints_v2", exist_ok=True)
    local_out = "checkpoints_v2/tokenizer_best.pt"
    with open(local_out, "wb") as f:
        f.write(ckpt_bytes)
    print(f"\n>>> ĐÃ TẢI THÀNH CÔNG CHECKPOINT VQ-VAE MỚI VỀ MÁY CỤC BỘ: {local_out} <<<")
    print(f">>> Best Validation Loss: {best_loss:.4f} <<<")
