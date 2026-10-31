"""
Cân bằng Miền dữ liệu Chinchilla (Stratified Domain Balancing):
- 3.000 mẫu Lập trình Python & Thuật toán giải thuật (Code & Algorithms).
- 3.000 mẫu Toán học & Suy luận Logic từng bước (Math & Reasoning).
- 3.000 mẫu Hội thoại Thấu cảm, Đối thoại tiếng Việt tự nhiên (Empathy & Dialogue).
Tổng: 9.000 mẫu cân bằng tuyệt đối (1:1:1), giải quyết triệt để vấn đề lệch miền (Domain Imbalance).
"""

import os
import sys
import json
import random

random.seed(2026)

def main():
    print("=== Đang xây dựng Dataset Cân bằng 1:1:1 (Code / Math / Dialogue) ===")

    code_items = []
    math_items = []
    dialogue_items = []

    # 1. Thu thập từ chinchilla_master_dataset.jsonl
    chinchilla_file = "data/processed/chinchilla_master_dataset.jsonl"
    if os.path.exists(chinchilla_file):
        with open(chinchilla_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    it = json.loads(line)
                    m = it.get("mood", "")
                    if m == "helpful_code":
                        code_items.append(it)
                    elif m == "reasoning":
                        math_items.append(it)

    # 2. Thu thập toàn bộ 1.799 mẫu hội thoại thấu cảm từ dialogue_full.jsonl
    dialogue_full_file = "data/raw/dialogue_full.jsonl"
    if os.path.exists(dialogue_full_file):
        with open(dialogue_full_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    it = json.loads(line)
                    if it.get("mood") in ("caring", "affectionate", "playful", "comforting"):
                        dialogue_items.append(it)

    print(f"Thu được ban đầu: {len(code_items)} Code | {len(math_items)} Math | {len(dialogue_items)} Dialogue")

    target_per_domain = 3000

    def balance_domain(items, target):
        random.shuffle(items)
        if len(items) >= target:
            return items[:target]
        res = list(items)
        while len(res) < target:
            needed = target - len(res)
            res += random.sample(items, min(needed, len(items)))
        return res

    final_code = balance_domain(code_items, target_per_domain)
    final_math = balance_domain(math_items, target_per_domain)
    final_dialogue = balance_domain(dialogue_items, target_per_domain)

    print(f"Sau khi cân bằng: {len(final_code)} Code | {len(final_math)} Math | {len(final_dialogue)} Dialogue")

    balanced_dataset = final_code + final_math + final_dialogue
    random.shuffle(balanced_dataset)

    out_file = "data/processed/balanced_master_dataset.jsonl"
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        for it in balanced_dataset:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    print(f"\n>>> ĐÃ LƯU THÀNH CÔNG BỘ DỮ LIỆU CÂN BẰNG TẠI: {out_file} ({len(balanced_dataset)} mẫu) <<<")

if __name__ == "__main__":
    main()
