"""
Huấn luyện Generator Stage 2 Hoàn Toàn Mới (From Scratch) cho Jiker:
- 100% Random weights (KHÔNG load bất kỳ generator checkpoint cũ nào).
- Đóng băng Tokenizer VQ-VAE mới (checkpoints_v2/tokenizer_best.pt).
- Dữ liệu: Mega-Corpus 147.645 mẫu (Code + vi-alpaca + Math + Jiker Dialogue).
- Conditioning Corruptor (Stanford NCM) chống trôi mã (codebook drift).
- Lập lịch Cosine Annealing Learning Rate.
- Hỗ trợ kiến trúc Dense 35M hoặc MoE 535M.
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
from jiker.model.moe_generator import MoENextConceptTransformer
from jiker.engine.corruption import ConditioningCorruptor

CTX = 64
LEVELS = [1, 4, 8, 16, 24, 32, 48, 64]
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


def run_generator_training(
    dataset_path: str = "data/processed/scratch_mega_corpus.jsonl",
    vocab_path: str = "checkpoints_v2/vocab.json",
    vqvae_ckpt: str = "checkpoints_v2/tokenizer_best.pt",
    out_ckpt: str = "checkpoints_v2/generator_best.pt",
    model_type: str = "dense",
    total_steps: int = 500,
    batch_size: int = 16,
    accum_steps: int = 2,
    lr_peak: float = 1.5e-4,
    lr_min: float = 2.0e-5,
    val_every: int = 25,
    device_str: str = "cpu",
    on_best_save = None,
):
    device = device_str
    print("=" * 70)
    print(f"JIKER STAGE 2 GENERATOR TRAINING TỪ CON SỐ 0 (100% SCRATCH)")
    print(f"Kiến trúc: {model_type.upper()} | Thiết bị: {device} | Tổng số bước: {total_steps} | Batch: {batch_size * accum_steps}")
    print("=" * 70)

    # 1. Nạp Tokenizer & VQ-VAE mới
    tok = VietnameseBPETokenizer(vocab_path)
    vq_data = torch.load(vqvae_ckpt, map_location="cpu", weights_only=False)
    vqvae_state = vq_data.get("model_state_dict", vq_data)
    
    vqvae = MultiscaleVQVAE(
        vocab_size=len(tok.vocab),
        target_length=vq_data.get("levels", LEVELS)[-1],
        embed_dim=vq_data.get("embed_dim", 256),
        levels=vq_data.get("levels", LEVELS),
        codebook_size=vq_data.get("codebook_size", 2048),
        pad_id=tok.pad_token_id,
    )
    vqvae.load_state_dict(vqvae_state)
    vqvae = vqvae.to(device).eval()
    for p in vqvae.parameters():
        p.requires_grad_(False)
    print(f"Đã đóng băng VQ-VAE Tokenizer mới ({vqvae.vq.codebook_size} codes / 8 tầng).")

    # 2. Khởi tạo Generator Hoàn toàn Mới (Random weights - Zero Checkpoint)
    hidden_dim = 512 if model_type == "dense" else 1024
    n_layers = 8 if model_type == "dense" else 12
    n_heads = 8 if model_type == "dense" else 16

    if model_type == "moe":
        generator = MoENextConceptTransformer(
            vqvae=vqvae,
            n_layers=n_layers,
            n_heads=n_heads,
            hidden_dim=hidden_dim,
            prefix_length=PREFIX_LEN,
            num_experts=40,
            top_k=4,
            expert_dim=320,
        ).to(device)
    else:
        generator = JikerNextConceptTransformer(
            vqvae=vqvae,
            n_layers=n_layers,
            n_heads=n_heads,
            hidden_dim=hidden_dim,
            prefix_length=PREFIX_LEN,
        ).to(device)

    param_count = sum(p.numel() for p in generator.parameters()) / 1e6
    print(f"Đã khởi tạo {model_type.upper()} Generator mới từ Random weights: {param_count:.1f}M tham số.")

    start_step = 1
    best_val_loss = float("inf")
    if os.path.exists(out_ckpt):
        try:
            ck = torch.load(out_ckpt, map_location=device, weights_only=False)
            generator.load_state_dict(ck["generator_state_dict"])
            best_val_loss = ck.get("best_val_loss", float("inf"))
            start_step = ck.get("step", 0) + 1
            print(f"--> [RESUME] Tiếp tục huấn luyện từ checkpoint tại {out_ckpt} (Step {start_step}, Val Loss: {best_val_loss:.4f})")
        except Exception as e:
            print(f"Không thể nạp checkpoint resume: {e}")

    # 3. Nạp và chuẩn bị dữ liệu Mega Dataset
    print("Đang đọc toàn bộ dữ liệu từ các tệp Mega-Corpus...")
    items = []
    candidate_paths = [
        dataset_path,
        "/root/scratch_mega_corpus_part1.jsonl",
        "/root/scratch_mega_corpus_part2.jsonl",
        "data/processed/scratch_mega_corpus_part1.jsonl",
        "data/processed/scratch_mega_corpus_part2.jsonl"
    ]
    loaded_canonical = set()
    for p in candidate_paths:
        if os.path.exists(p):
            real_p = os.path.realpath(p)
            if real_p not in loaded_canonical:
                loaded_canonical.add(real_p)
                print(f"  + Nạp: {p}")
                with open(p, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            items.append(json.loads(line))
    print(f"Tổng số mẫu nạp vào bộ nhớ: {len(items):,} mẫu đa miền.")

    rng = np.random.default_rng(2026)
    order = rng.permutation(len(items))
    val_count = min(500, max(50, len(items) // 20))
    val_set = set(order[:val_count])

    train_raw = [items[i] for i in range(len(items)) if i not in val_set]
    val_raw = [items[i] for i in val_set]
    print(f"Phân chia: {len(train_raw):,} Train | {len(val_raw):,} Validation")

    def encode_sample(it):
        mood = it.get("mood", "helpful_code")
        pfx = f"[{mood}] <user> {it['user']} <jiker>"
        p_ids = prefix_ids_of(pfx, tok)
        t_ids = target_ids_of(it["jiker"], tok)
        return p_ids, t_ids

    print("Đang tiền mã hóa 300 mẫu tập Validation...")
    val_data = [encode_sample(x) for x in val_raw[:300]]
    print("Mã hóa Validation hoàn tất.")

    # 4. Optimizer, Corruptor, Loss Weights
    opt = torch.optim.AdamW(generator.parameters(), lr=lr_min, weight_decay=0.01)
    corruptor = ConditioningCorruptor(
        num_levels=K,
        codebook_size=vqvae.vq.codebook_size,
        corruption_start=0.25,
        corruption_end=0.05,
    )

    r_weights = [l ** (-0.5) for l in LEVELS]
    sum_w = sum(r_weights)
    level_weights = [w / sum_w for w in r_weights]

    def build_batch(batch_items, is_train=True):
        p_list = [it[0] for it in batch_items]
        t_list = [it[1] for it in batch_items]
        pfx_tensor = torch.tensor(p_list, dtype=torch.long, device=device)
        tgt_tensor = torch.tensor(t_list, dtype=torch.long, device=device)
        B = len(batch_items)

        with torch.no_grad():
            true_codes = vqvae.encode(tgt_tensor)
            z_hat = torch.zeros(B, CTX, vqvae.embed_dim, device=device)
            blocks = []
            for k in range(K - 1):
                c_k = corruptor.corrupt(true_codes[k], k) if is_train else true_codes[k]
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
    def evaluate(val_samples, max_n=300):
        generator.eval()
        sub = val_samples[:max_n]
        tot_loss = 0.0
        n_eval = 0
        for i in range(0, len(sub), batch_size):
            b = sub[i : i + batch_size]
            pfx, stacked, labels = build_batch(b, is_train=False)
            loss = compute_loss(pfx, stacked, labels)
            tot_loss += loss.item() * len(b)
            n_eval += len(b)
        generator.train()
        return tot_loss / max(1, n_eval)

    # 5. Huấn luyện
    print("\n--- BẮT ĐẦU HUẤN LUYỆN GENERATOR TỪ CON SỐ 0 ---")
    generator.train()
    warmup = min(100, int(total_steps * 0.1))
    t0 = time.time()
    n_train = len(train_raw)

    for step in range(start_step, total_steps + 1):
        lr_now = get_lr(step, total_steps, warmup, lr_peak, lr_min)
        for param_group in opt.param_groups:
            param_group["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        acc_loss = 0.0

        for _ in range(accum_steps):
            idxes = np.random.randint(0, n_train, size=batch_size)
            batch = [encode_sample(train_raw[i]) for i in idxes]
            pfx, stacked, labels = build_batch(batch, is_train=True)
            loss = compute_loss(pfx, stacked, labels)
            scaled_loss = loss / accum_steps
            scaled_loss.backward()
            acc_loss += scaled_loss.item()

        torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
        opt.step()

        if step % val_every == 0 or step == total_steps:
            dt = time.time() - t0
            speed = val_every / max(0.1, dt)
            eta = (total_steps - step) / max(0.1, speed)
            val_loss = evaluate(val_data)
            is_best = val_loss < best_val_loss
            star = "  --> [BEST] Checkpoint tối ưu mới: Val Loss = {:.4f}".format(val_loss) if is_best else ""
            print(f"Step {step:03d}/{total_steps} | LR: {lr_now:.2e} | Train Loss: {acc_loss:.4f} | Val Loss: {val_loss:.4f} | Tốc độ: {speed:.2f}s/step | ETA: {eta:.0f}s{star}", flush=True)

            if is_best:
                best_val_loss = val_loss
                os.makedirs(os.path.dirname(os.path.abspath(out_ckpt)), exist_ok=True)
                torch.save({
                    "generator_state_dict": generator.state_dict(),
                    "hidden_dim": hidden_dim,
                    "prefix_length": PREFIX_LEN,
                    "levels": LEVELS,
                    "n_layers": n_layers,
                    "n_heads": n_heads,
                    "model_type": model_type,
                    "best_val_loss": best_val_loss,
                    "step": step,
                }, out_ckpt)
                if on_best_save is not None:
                    try:
                        on_best_save()
                    except Exception:
                        pass
            t0 = time.time()

    print(f"\n>>> ĐÃ LƯU CHECKPOINT GENERATOR MỚI TẠI: {out_ckpt} (Val Loss: {best_val_loss:.4f}) <<<")
    return best_val_loss
