"""
Huấn luyện Master SFT Đa miền (4.287 mẫu) cho Jiker Next-Concept Transformer:
- Hỗ trợ chạy cục bộ (CPU) hoặc GPU trên Đám mây (Modal/CUDA).
- Load Tokenizer VQ-VAE đóng băng (8 tầng [1, 4, 8, 16, 24, 32, 48, 64]).
- Load Generator hiện tại từ checkpoints/sft_generator_best.pt.
- Conditioning Corruptor chuẩn Stanford NCM (Kumbong et al., 2026).
- Lập lịch Cosine Annealing LR + Gradient Clipping.
- Tracking Validation Loss và lưu checkpoint tối ưu nhất.
"""

import os
import sys
import json
import time
import math
import argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from jiker.tokenizer.bpe import VietnameseBPETokenizer
from jiker.tokenizer.vqvae import MultiscaleVQVAE
from jiker.model.generator import JikerNextConceptTransformer
from jiker.engine.corruption import ConditioningCorruptor

CTX = 64
LEVELS = [1, 4, 8, 16, 24, 32, 48, 64]
EMBED_DIM = 256
CODEBOOK = 2048
K = len(LEVELS)
PREFIX_LEN = 128


def prefix_ids_of(text, tok, length=PREFIX_LEN):
    ids = tok.encode(text, add_eos=False)[-length:]
    return [tok.pad_token_id] * (length - len(ids)) + ids


def target_ids_of(text, tok, length=CTX):
    ids = tok.encode(text, add_eos=True)[:length]
    return ids + [tok.pad_token_id] * (length - len(ids))


def get_lr(step, total_steps, warmup, lr_peak, lr_min):
    if step < warmup:
        return lr_min + (lr_peak - lr_min) * (step / max(1, warmup))
    progress = (step - warmup) / max(1, total_steps - warmup)
    return lr_min + 0.5 * (lr_peak - lr_min) * (1.0 + math.cos(math.pi * progress))


def run_training(
    dataset_path: str = "data/processed/jiker_master_dataset.jsonl",
    vocab_path: str = "checkpoints/vocab.json",
    vqvae_ckpt: str = "checkpoints/tokenizer_best.pt",
    gen_ckpt: str = "checkpoints/sft_generator_best.pt",
    out_ckpt: str = "checkpoints/sft_generator_best.pt",
    total_steps: int = 100,
    batch_size: int = 4,
    accum_steps: int = 2,
    lr_peak: float = 1.2e-4,
    lr_min: float = 2e-5,
    val_every: int = 10,
    device_str: str = "auto",
):
    if device_str == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_str

    print("=" * 65)
    print("JIKER MASTER SFT TRAINING (COARSE-TO-FINE NCM)")
    print(f"Thiết bị: {device} | Tổng số bước: {total_steps} | Batch: {batch_size * accum_steps}")
    print("=" * 65)

    # 1. Nạp Tokenizer & VQ-VAE
    tok = VietnameseBPETokenizer(vocab_path)
    vq_data = torch.load(vqvae_ckpt, map_location="cpu", weights_only=False)
    vqvae = MultiscaleVQVAE(
        vocab_size=len(tok),
        target_length=vq_data["levels"][-1],
        embed_dim=vq_data["embed_dim"],
        levels=vq_data["levels"],
        codebook_size=vq_data["codebook_size"],
    )
    vqvae.load_state_dict(vq_data["model_state_dict"])
    vqvae = vqvae.to(device).eval()
    for p in vqvae.parameters():
        p.requires_grad_(False)

    # 2. Nạp Generator
    gen_data = torch.load(gen_ckpt, map_location="cpu", weights_only=False)
    generator = JikerNextConceptTransformer(
        vqvae=vqvae,
        n_layers=gen_data["n_layers"],
        n_heads=gen_data["n_heads"],
        hidden_dim=gen_data["hidden_dim"],
        prefix_length=gen_data["prefix_length"],
    ).to(device)
    generator.load_state_dict(gen_data["generator_state_dict"])
    param_count = sum(p.numel() for p in generator.parameters()) / 1e6
    print(f"Đã nạp Generator: {param_count:.1f}M tham số.")

    # 3. Nạp Dữ liệu Master
    items = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    print(f"Nạp {len(items)} mẫu dữ liệu từ {dataset_path}.")

    rng = np.random.default_rng(2026)
    order = rng.permutation(len(items))
    val_count = min(300, max(50, len(items) // 10))
    val_set = set(order[:val_count])

    train_raw = [items[i] for i in range(len(items)) if i not in val_set]
    val_raw = [items[i] for i in val_set]
    print(f"Phân chia: {len(train_raw)} Train | {len(val_raw)} Validation")

    def encode_all(data_list):
        encoded = []
        for it in data_list:
            mood = it.get("mood", "helpful_code")
            pfx = f"[{mood}] <user> {it['user']} <jiker>"
            p_ids = prefix_ids_of(pfx, tok)
            t_ids = target_ids_of(it["jiker"], tok)
            encoded.append((p_ids, t_ids))
        return encoded

    train_data = encode_all(train_raw)
    val_data = encode_all(val_raw)

    # 4. Optimizer, Corruptor, Loss Weights
    opt = torch.optim.AdamW(generator.parameters(), lr=lr_min, weight_decay=0.01)
    corruptor = ConditioningCorruptor(
        num_levels=K,
        codebook_size=CODEBOOK,
        corruption_start=0.15,
        corruption_end=0.05,
    )
    raw_weights = [l_k ** (-0.5) for l_k in LEVELS]
    sum_w = sum(raw_weights)
    level_weights = [w / sum_w for w in raw_weights]

    def build_batch(batch_items):
        p_list = [it[0] for it in batch_items]
        t_list = [it[1] for it in batch_items]
        pfx_tensor = torch.tensor(p_list, dtype=torch.long, device=device)
        tgt_tensor = torch.tensor(t_list, dtype=torch.long, device=device)
        B = len(batch_items)

        with torch.no_grad():
            true_codes = vqvae.encode(tgt_tensor)
            z_hat = torch.zeros(B, CTX, EMBED_DIM, device=device)
            blocks = []
            for k in range(K - 1):
                c_k = corruptor.corrupt(true_codes[k], k)
                z_q_k = vqvae.vq.embeddings[k](c_k)
                z_hat, nxt = vqvae.vq.get_next_autoregressive_input(k, z_hat, z_q_k)
                blocks.append(nxt)
            stacked = torch.cat(blocks, dim=1)
        labels = torch.cat(true_codes, dim=1)
        return pfx_tensor, stacked, labels

    def compute_loss(pfx, stacked, labels):
        all_logits = generator.forward_train(pfx, stacked)
        loss = 0.0
        curr = 0
        for k, l_k in enumerate(LEVELS):
            lg = all_logits[k]
            tgt = labels[:, curr : curr + l_k]
            ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1))
            loss = loss + level_weights[k] * ce
            curr += l_k
        return loss

    @torch.no_grad()
    def evaluate_val():
        generator.eval()
        val_losses = []
        eval_batches = min(20, len(val_data) // batch_size)
        for i in range(eval_batches):
            batch = val_data[i * batch_size : (i + 1) * batch_size]
            pfx, stacked, labels = build_batch(batch)
            loss = compute_loss(pfx, stacked, labels)
            val_losses.append(loss.item())
        generator.train()
        return float(np.mean(val_losses))

    # 5. Huấn luyện
    generator.train()
    start_time = time.time()
    best_val_loss = float("inf")
    best_weights = None
    warmup_steps = max(10, total_steps // 10)

    print("\n--- Bắt đầu Huấn luyện Master SFT ---")
    opt.zero_grad()

    for step in range(total_steps):
        lr_now = get_lr(step, total_steps, warmup_steps, lr_peak, lr_min)
        for param_group in opt.param_groups:
            param_group["lr"] = lr_now

        step_loss = 0.0
        for _ in range(accum_steps):
            indices = rng.integers(0, len(train_data), size=batch_size)
            batch = [train_data[i] for i in indices]
            pfx, stacked, labels = build_batch(batch)

            loss = compute_loss(pfx, stacked, labels)
            scaled_loss = loss / accum_steps
            scaled_loss.backward()
            step_loss += scaled_loss.item()

        torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
        opt.step()
        opt.zero_grad()

        if (step + 1) % val_every == 0 or step == 0:
            val_loss = evaluate_val()
            elapsed = time.time() - start_time
            time_per_step = elapsed / (step + 1)
            eta = (total_steps - (step + 1)) * time_per_step
            print(
                f"Step {step+1:03d}/{total_steps} | LR: {lr_now:.2e} | "
                f"Train Loss: {step_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Tốc độ: {time_per_step:.2f}s/step | ETA: {eta:.0f}s"
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights = {k: v.cpu().clone() for k, v in generator.state_dict().items()}
                print(f"  --> [BEST] Checkpoint tối ưu mới: Val Loss = {best_val_loss:.4f}")

    # 6. Lưu best checkpoint
    if best_weights is None:
        best_weights = generator.state_dict()

    save_dict = {
        "generator_state_dict": best_weights,
        "hidden_dim": generator.hidden_dim,
        "prefix_length": generator.prefix_length,
        "levels": generator.levels,
        "n_layers": gen_data["n_layers"],
        "n_heads": gen_data["n_heads"],
        "sft": True,
        "master_dataset": True,
        "best_val_loss": best_val_loss,
    }
    os.makedirs(os.path.dirname(out_ckpt), exist_ok=True)
    torch.save(save_dict, out_ckpt)
    print(f"\n>>> ĐÃ LƯU CHECKPOINT TỐI ƯU TẠI: {out_ckpt} (Val Loss: {best_val_loss:.4f}) <<<")

    return best_val_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accum-steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--val-every", type=int, default=10)
    args = parser.parse_args()

    run_training(
        total_steps=args.steps,
        batch_size=args.batch_size,
        accum_steps=args.accum_steps,
        lr_peak=args.lr,
        device_str=args.device,
        val_every=args.val_every,
    )


if __name__ == "__main__":
    main()
