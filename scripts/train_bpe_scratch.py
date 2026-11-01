"""
Huấn luyện BPE Tokenizer Mới từ Scratch trên Mega Dataset (147.645 mẫu).
Từ vựng: 4.096 tokens, tối ưu hóa cho:
- Tiếng Việt (có dấu, ngữ pháp tự nhiên)
- Lập trình Python (def, return, class, import, các ký tự _, [], {}, =, +)
- Toán học & Ký tự logic
"""

import os
import sys
import time
import json
import regex as re
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from jiker.tokenizer.bpe import VietnameseBPETokenizer, _GPT2_SPLIT_PATTERN, SPECIAL_TOKENS

OUT_DIR = "checkpoints_v2"
OUT_VOCAB = os.path.join(OUT_DIR, "vocab.json")
os.makedirs(OUT_DIR, exist_ok=True)


def train_fast_bpe(texts: List[str], target_vocab_size: int = 4096) -> VietnameseBPETokenizer:
    tok = VietnameseBPETokenizer()
    tok._init_default_vocab()

    print(f"Bắt đầu tách từ trên {len(texts)} dòng dữ liệu...")
    t0 = time.time()
    word_freq: Dict[str, int] = {}
    for line in texts:
        for w in re.findall(_GPT2_SPLIT_PATTERN, line):
            word_freq[w] = word_freq.get(w, 0) + 1

    print(f"Tổng số từ độc nhất: {len(word_freq)} (mất {time.time()-t0:.2f}s)")

    # Giữ lại các từ có tần suất >= 2 để tăng tốc và tránh nhiễu
    filtered_freq = {w: c for w, c in word_freq.items() if c >= 2}
    print(f"Số từ sau khi lọc tần suất >= 2: {len(filtered_freq)}")

    # Khởi tạo danh sách byte cho mỗi từ
    words: List[List[bytes]] = [
        [bytes([b]) for b in w.encode("utf-8")]
        for w in filtered_freq
    ]
    freqs: List[int] = list(filtered_freq.values())

    next_id = len(tok.vocab)
    num_merges = max(0, target_vocab_size - next_id)
    print(f"Cần thực hiện {num_merges} merges để đạt vocab {target_vocab_size}...")

    t_start = time.time()
    for m_idx in range(num_merges):
        pair_counts: Dict[Tuple[bytes, bytes], int] = {}
        for parts, freq in zip(words, freqs):
            for a, b in zip(parts, parts[1:]):
                pair_counts[(a, b)] = pair_counts.get((a, b), 0) + freq

        if not pair_counts:
            break

        best_pair = max(sorted(pair_counts), key=lambda p: (pair_counts[p], p))
        if pair_counts[best_pair] < 2:
            break

        merged = best_pair[0] + best_pair[1]
        if merged in tok.token_to_id:
            break

        tok.merges[best_pair] = len(tok.merges)
        tok.vocab[next_id] = merged
        next_id += 1

        new_words = []
        for parts in words:
            new_parts = []
            i = 0
            while i < len(parts):
                if i < len(parts) - 1 and parts[i] == best_pair[0] and parts[i + 1] == best_pair[1]:
                    new_parts.append(merged)
                    i += 2
                else:
                    new_parts.append(parts[i])
                    i += 1
            new_words.append(new_parts)
        words = new_words

        if (m_idx + 1) % 500 == 0 or (m_idx + 1) == num_merges:
            dt = time.time() - t_start
            speed = (m_idx + 1) / dt
            eta = (num_merges - (m_idx + 1)) / max(0.1, speed)
            print(f"  Merge {m_idx + 1}/{num_merges} | Vocab: {next_id} | Tốc độ: {speed:.1f} merge/s | ETA: {eta:.0f}s")

    tok._rebuild_reverse()
    return tok


def main():
    print("=" * 60)
    print("HUẤN LUYỆN BPE TOKENIZER MỚI 100% TỪ SCRATCH")
    print("=" * 60)

    texts_file = "data/processed/scratch_texts.txt"
    if not os.path.exists(texts_file):
        print(f"Lỗi: Không tìm thấy {texts_file}!")
        return

    # Lấy mẫu cân bằng đa miền từ scratch_texts.txt
    print("Đang nạp văn bản từ", texts_file, "...")
    sampled_lines = []
    with open(texts_file, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            # Lấy mẫu đều để bao quát cả code (đầu file), vi-alpaca, và math
            if i % 10 == 0:
                s = line.strip()
                if len(s) > 5:
                    sampled_lines.append(s)
            if len(sampled_lines) >= 20000:
                break

    print(f"Đã chọn {len(sampled_lines)} dòng đại diện đa miền.")
    tokenizer = train_fast_bpe(sampled_lines, target_vocab_size=4096)
    tokenizer.save(OUT_VOCAB)
    print(f"\n>>> ĐÃ LƯU BPE TOKENIZER MỚI TẠI: {OUT_VOCAB} (Vocab size: {len(tokenizer.vocab)}) <<<")

    # Kiểm tra chất lượng mã hóa từ khóa code và tiếng Việt
    print("\n--- KIỂM TRA CHẤT LƯỢNG MÃ HÓA TOKEN CỦA BPE MỚI ---")
    test_phrases = [
        "def two_sum(nums, target): return []",
        "class Solution: pass",
        "x = y * 2 + 1",
        "Dạ chào buổi sáng anh yêu! Anh ngủ có ngon giấc không nè?",
        "Thương anh quá à! Mau cất balo rồi đi tắm nước ấm nha anh."
    ]
    for p in test_phrases:
        enc = tokenizer.encode(p)
        dec = tokenizer.decode(enc)
        print(f"Gốc:     {p}")
        print(f"Mã hóa:  {len(enc)} tokens -> {enc[:10]}...")
        print(f"Giải mã: {dec}")
        print(f"Khớp:    {p == dec}")
        print("-" * 50)


if __name__ == "__main__":
    main()
