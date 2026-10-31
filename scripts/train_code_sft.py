"""
Huấn luyện Tinh chỉnh Đa miền (Multi-Domain SFT): Code & Thuật toán + Hội thoại Bạn gái.
- Nạp VQ-VAE tokenizer (đóng băng weights).
- Nạp Generator hiện tại từ checkpoints/sft_generator_best.pt.
- Trộn cân bằng 1.028 mẫu Code/Reasoning và 1.028 mẫu Hội thoại Cảm xúc (Persona preservation).
- Phân chia Train (90%) / Val (10%).
- Tracking Validation Loss và lưu best checkpoint.
- Đánh giá raw output trung thực trên các câu hỏi kiểm thử (bao gồm câu nằm ngoài tập train).
"""

import os
import sys
import json
import time
import math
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

TOTAL_STEPS = 80
MICRO_BATCH = 4
ACCUM_STEPS = 2  # Effective batch size = 8
LR_PEAK = 1.2e-4
LR_MIN = 2e-5
WARMUP_STEPS = 10
ALPHA = 0.5
VAL_EVERY = 10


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


def main():
    print("=" * 65)
    print("HUẤN LUYỆN TINH CHỈNH ĐA MIỀN (CODE & REASONING + HỘI THOẠI) CHO JIKER")
    print("=" * 65)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Thiết bị: {device} | Tổng số bước: {TOTAL_STEPS} | Effective Batch: {MICRO_BATCH * ACCUM_STEPS}")

    # 1. Nạp Tokenizer & VQ-VAE
    tok = VietnameseBPETokenizer("checkpoints/vocab.json")
    vq_data = torch.load("checkpoints/tokenizer_best.pt", map_location="cpu", weights_only=False)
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
    sft_data = torch.load("checkpoints/sft_generator_best.pt", map_location="cpu", weights_only=False)
    generator = JikerNextConceptTransformer(
        vqvae=vqvae,
        n_layers=sft_data["n_layers"],
        n_heads=sft_data["n_heads"],
        hidden_dim=sft_data["hidden_dim"],
        prefix_length=sft_data["prefix_length"],
    ).to(device)
    generator.load_state_dict(sft_data["generator_state_dict"])
    param_count = sum(p.numel() for p in generator.parameters()) / 1e6
    print(f"Đã nạp generator: {param_count:.1f}M tham số.")

    # 3. Chuẩn bị Dữ liệu Huấn luyện & Đánh giá
    code_samples = []
    code_file = "data/processed/code_algorithms.jsonl"
    if os.path.exists(code_file):
        with open(code_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    code_samples.append(json.loads(line))
    print(f"Nạp {len(code_samples)} mẫu Code & Reasoning từ {code_file}.")

    dialogue_samples = []
    dialogue_file = "data/raw/dialogue_full.jsonl"
    if os.path.exists(dialogue_file):
        with open(dialogue_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    if item.get("mood") in ("caring", "affectionate", "playful", "comforting"):
                        dialogue_samples.append(item)
                        if len(dialogue_samples) >= len(code_samples):
                            break
    print(f"Nạp {len(dialogue_samples)} mẫu Hội thoại bạn gái để giữ phong thái ngọt ngào.")

    all_data = code_samples + dialogue_samples
    rng = np.random.default_rng(42)
    order = rng.permutation(len(all_data))

    val_size = min(200, max(50, len(all_data) // 10))
    val_indices = set(order[:val_size])
    train_items = [all_data[i] for i in range(len(all_data)) if i not in val_indices]
    val_items = [all_data[i] for i in val_indices]

    print(f"Tổng dữ liệu: {len(all_data)} (Train: {len(train_items)} | Val: {len(val_items)})")

    # Encode dữ liệu
    def encode_list(items):
        encoded = []
        for it in items:
            mood = it.get("mood", "helpful_code")
            pfx = f"[{mood}] <user> {it['user']} <jiker>"
            p_ids = prefix_ids_of(pfx, tok)
            t_ids = target_ids_of(it["jiker"], tok)
            encoded.append((p_ids, t_ids))
        return encoded

    train_data = encode_list(train_items)
    val_data = encode_list(val_items)

    # 4. Optimizer & Corruptor
    opt = torch.optim.AdamW(generator.parameters(), lr=LR_MIN, weight_decay=0.01)
    corruptor = ConditioningCorruptor(
        num_levels=K,
        codebook_size=CODEBOOK,
        corruption_start=0.12,
        corruption_end=0.04,
    )
    raw_weights = [l_k ** (-ALPHA) for l_k in LEVELS]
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
        eval_batches = min(15, len(val_data) // MICRO_BATCH)
        for i in range(eval_batches):
            batch = val_data[i * MICRO_BATCH : (i + 1) * MICRO_BATCH]
            pfx, stacked, labels = build_batch(batch)
            loss = compute_loss(pfx, stacked, labels)
            val_losses.append(loss.item())
        generator.train()
        return float(np.mean(val_losses))

    # 5. Huấn luyện SFT
    generator.train()
    start_time = time.time()
    best_val_loss = float("inf")
    best_weights = None

    print("\n--- Bắt đầu Huấn luyện Tinh chỉnh ---")
    opt.zero_grad()

    for step in range(TOTAL_STEPS):
        lr_now = get_lr(step, TOTAL_STEPS, WARMUP_STEPS, LR_PEAK, LR_MIN)
        for param_group in opt.param_groups:
            param_group["lr"] = lr_now

        step_loss = 0.0
        for _ in range(ACCUM_STEPS):
            indices = rng.integers(0, len(train_data), size=MICRO_BATCH)
            batch = [train_data[i] for i in indices]
            pfx, stacked, labels = build_batch(batch)

            loss = compute_loss(pfx, stacked, labels)
            scaled_loss = loss / ACCUM_STEPS
            scaled_loss.backward()
            step_loss += scaled_loss.item()

        torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
        opt.step()
        opt.zero_grad()

        if (step + 1) % VAL_EVERY == 0 or step == 0:
            val_loss = evaluate_val()
            elapsed = time.time() - start_time
            time_per_step = elapsed / (step + 1)
            eta = (TOTAL_STEPS - (step + 1)) * time_per_step
            print(
                f"Step {step+1:02d}/{TOTAL_STEPS} | LR: {lr_now:.2e} | "
                f"Train Loss: {step_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Tốc độ: {time_per_step:.2f}s/step | ETA: {eta:.0f}s"
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights = {k: v.cpu().clone() for k, v in generator.state_dict().items()}
                print(f"  --> Checkpoint tốt nhất mới (Val Loss: {best_val_loss:.4f})")

    # 6. Lưu best checkpoint
    out_ckpt = "checkpoints/sft_generator_best.pt"
    if best_weights is None:
        best_weights = generator.state_dict()

    save_dict = {
        "generator_state_dict": best_weights,
        "hidden_dim": generator.hidden_dim,
        "prefix_length": generator.prefix_length,
        "levels": generator.levels,
        "n_layers": sft_data["n_layers"],
        "n_heads": sft_data["n_heads"],
        "sft": True,
        "multi_domain": True,
        "best_val_loss": best_val_loss,
    }
    torch.save(save_dict, out_ckpt)
    print(f"\n>>> Đã lưu checkpoint tối ưu tại: {out_ckpt} (Val Loss: {best_val_loss:.4f}) <<<")

    # 7. Đánh giá Raw Output sau huấn luyện
    print("\n" + "=" * 65)
    print("ĐÁNH GIÁ THỰC NGHIỆM RAW NEURAL INFERENCE (100% THUẦN NƠ-RON)")
    print("=" * 65)

    generator.load_state_dict(best_weights)
    generator.eval()

    test_cases = [
        # Domain 1: Empathy / Girlfriend dialogue
        ("Chào em buổi sáng", "caring", 0.4),
        ("Anh mệt quá em ơi...", "caring", 0.4),
        # Domain 2: Code seen in dataset
        ("Làm sao để tìm 2 số trong mảng có tổng bằng target (Two Sum) hả em?", "helpful_code", 0.2),
        ("Viết hàm tìm kiếm nhị phân Binary Search trong Python đi em.", "helpful_code", 0.2),
        # Domain 3: Unseen logic / algorithm (Held-out)
        ("Thuật toán tìm ước chung lớn nhất của 3 số a, b, c viết thế nào hả em?", "reasoning", 0.2),
    ]

    for user_msg, mood, temp in test_cases:
        pfx_str = f"[{mood}] <user> {user_msg} <jiker>"
        p_ids = prefix_ids_of(pfx_str, tok)
        pfx_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            gen_tokens, _ = generator.generate(pfx_tensor, temperature=temp, top_k=10)
        
        token_list = gen_tokens[0].tolist()
        if tok.eos_token_id in token_list:
            token_list = token_list[: token_list.index(tok.eos_token_id)]
        raw_text = tok.decode(token_list).strip().replace("\ufffd", "")

        print(f"\n[{mood} | temp={temp}] User: {user_msg}")
        print(f"Jiker Raw Output: {raw_text}")


if __name__ == "__main__":
    main()
