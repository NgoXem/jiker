"""
Huấn luyện Tinh chỉnh (Fine-tuning SFT) Năng lực Lập trình & Thuật toán cho Jiker (NCM).

- Nạp bộ trọng số: checkpoints/sft_generator_best.pt
- Huấn luyện trên kho dữ liệu thuật toán: data/processed/code_algorithms.jsonl
- Trộn kèm hội thoại tình cảm thường nhật để chống quên tri thức (Catastrophic Forgetting).
- Lưu lại checkpoint và báo cáo kết quả đánh giá thực nghiệm.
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

TOTAL_STEPS = 30
BATCH_SIZE = 4
LR = 3e-5
ALPHA = 0.5


def prefix_ids_of(text, tok, length=PREFIX_LEN):
    ids = tok.encode(text, add_eos=False)[-length:]
    return [tok.pad_token_id] * (length - len(ids)) + ids


def target_ids_of(text, tok, length=CTX):
    ids = tok.encode(text, add_eos=True)[:length]
    return ids + [tok.pad_token_id] * (length - len(ids))


def main():
    print("=== Bắt đầu Huấn luyện Tinh chỉnh Code & Thuật toán cho Jiker ===")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Thiết bị: {device} | Số bước: {TOTAL_STEPS} | Batch size: {BATCH_SIZE} | LR: {LR}")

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

    # 2. Nạp Generator hiện tại
    sft_data = torch.load("checkpoints/sft_generator_best.pt", map_location="cpu", weights_only=False)
    generator = JikerNextConceptTransformer(
        vqvae=vqvae,
        n_layers=sft_data["n_layers"],
        n_heads=sft_data["n_heads"],
        hidden_dim=sft_data["hidden_dim"],
        prefix_length=sft_data["prefix_length"],
    ).to(device)
    generator.load_state_dict(sft_data["generator_state_dict"])
    print(f"Đã nạp generator SFT hiện tại: {sum(p.numel() for p in generator.parameters())/1e6:.1f}M tham số.")

    # 3. Nạp dữ liệu huấn luyện (Code Algorithms + Hội thoại giữ persona)
    train_samples = []
    
    # Nạp 20 mẫu thuật toán chuyên sâu
    code_file = "data/processed/code_algorithms.jsonl"
    if os.path.exists(code_file):
        with open(code_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    train_samples.append(json.loads(line))
        print(f"Nạp {len(train_samples)} mẫu thuật toán từ {code_file}.")

    # Nạp kèm 40 mẫu hội thoại thường nhật để chống quên (Anti-Forgetting)
    dialogue_file = "data/raw/dialogue_full.jsonl"
    if os.path.exists(dialogue_file):
        count = 0
        with open(dialogue_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    if item.get("mood") in ("caring", "affectionate", "playful"):
                        train_samples.append(item)
                        count += 1
                        if count >= 40:
                            break
        print(f"Trộn thêm {count} mẫu hội thoại bạn gái để giữ phong thái ngọt ngào.")

    # Mã hóa dữ liệu thành Tensor
    encoded_data = []
    for item in train_samples:
        mood = item.get("mood", "helpful_code")
        pfx_str = f"[{mood}] <user> {item['user']} <jiker>"
        p_ids = prefix_ids_of(pfx_str, tok)
        t_ids = target_ids_of(item["jiker"], tok)
        encoded_data.append((p_ids, t_ids))

    # 4. Thiết lập Optimizer & Corruptor
    opt = torch.optim.AdamW(generator.parameters(), lr=LR, weight_decay=0.01)
    corruptor = ConditioningCorruptor(
        num_levels=K,
        codebook_size=CODEBOOK,
        corruption_start=0.15,
        corruption_end=0.05,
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

    # 5. Vòng lặp huấn luyện SFT
    generator.train()
    rng = np.random.default_rng(42)
    start_time = time.time()
    losses = []

    print("\n--- Bắt đầu Vòng lặp Tinh chỉnh (40 Steps) ---")
    for step in range(TOTAL_STEPS):
        indices = rng.integers(0, len(encoded_data), size=BATCH_SIZE)
        batch = [encoded_data[i] for i in indices]
        pfx, stacked, labels = build_batch(batch)

        opt.zero_grad()
        all_logits = generator.forward_train(pfx, stacked)

        loss = 0.0
        curr = 0
        for k, l_k in enumerate(LEVELS):
            lg = all_logits[k]
            tgt = labels[:, curr : curr + l_k]
            ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1))
            loss = loss + level_weights[k] * ce
            curr += l_k

        loss.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
        opt.step()

        losses.append(loss.item())
        if (step + 1) % 5 == 0 or step == 0:
            elapsed = time.time() - start_time
            print(f"Step {step+1:02d}/{TOTAL_STEPS} | Loss NCM: {loss.item():.4f} | Tốc độ: {elapsed/(step+1):.2f}s/step")

    # 6. Lưu trọng số đã cập nhật
    out_ckpt = "checkpoints/sft_generator_best.pt"
    save_dict = {
        "generator_state_dict": generator.state_dict(),
        "hidden_dim": generator.hidden_dim,
        "prefix_length": generator.prefix_length,
        "levels": generator.levels,
        "n_layers": sft_data["n_layers"],
        "n_heads": sft_data["n_heads"],
        "sft": True,
        "code_finetuned": True,
        "final_loss": losses[-1],
    }
    torch.save(save_dict, out_ckpt)
    print(f"\n>>> Đã lưu thành công checkpoint SFT đã tinh chỉnh tại: {out_ckpt} <<<")


if __name__ == "__main__":
    main()
