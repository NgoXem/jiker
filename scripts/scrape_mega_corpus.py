"""
Thu thập và Xử lý Mega Dataset Đa miền (140.000+ Mẫu Thực):
Nguồn:
1. iamtarun/python_code_instructions_18k_alpaca (~18.600 mẫu code Python chuẩn)
2. bkai-foundation-models/vi-alpaca (~50.000 mẫu chỉ dẫn tiếng Việt chuẩn)
3. 5CD-AI/Vietnamese-alpaca-gpt4-gg-translated (~52.000 mẫu GPT-4 tri thức)
4. 5CD-AI/Vietnamese-395k-meta-math-MetaMathQA-gg-translated (~20.000 mẫu toán & logic)
5. data/processed/code_algorithms.jsonl (1.028 mẫu thuật toán Leetcode độc quyền)
6. data/processed/dialogue.jsonl (573 mẫu bạn gái ảo Jiker)

Đầu ra:
- data/processed/scratch_mega_corpus.jsonl (Dành cho SFT Generator)
- data/processed/scratch_texts.txt (Dành cho huấn luyện BPE Tokenizer & VQ-VAE Stage 1)
"""

import os
import sys
import json
import io
import re
import urllib.request
import pyarrow.parquet as pq

OUT_JSONL = "data/processed/scratch_mega_corpus.jsonl"
OUT_TEXTS = "data/processed/scratch_texts.txt"
os.makedirs("data/processed", exist_ok=True)


def clean_line(text: str) -> str:
    if not text:
        return ""
    text = text.strip()
    return text


def process_python_code():
    url = "https://huggingface.co/datasets/iamtarun/python_code_instructions_18k_alpaca/resolve/main/data/train-00000-of-00001-8b6e212f3e1ece96.parquet"
    print(f"[1/6] Đang tải Python Code Instructions từ {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    table = pq.read_table(io.BytesIO(data))
    pyd = table.to_pydict()
    n = table.num_rows
    print(f"  -> Đã nạp {n} mẫu Python Code.")
    samples = []
    for i in range(n):
        inst = clean_line(pyd["instruction"][i])
        inp = clean_line(pyd["input"][i])
        out = clean_line(pyd["output"][i])
        if not inst or not out:
            continue
        user = inst if not inp else f"{inst}\nInput: {inp}"
        samples.append({
            "user": user,
            "jiker": out,
            "mood": "helpful_code"
        })
    return samples


def process_vi_alpaca():
    url = "https://huggingface.co/datasets/bkai-foundation-models/vi-alpaca/resolve/main/data/train-00000-of-00001-b0855b79e84114ca.parquet"
    print(f"[2/6] Đang tải BKAI vi-alpaca từ {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    table = pq.read_table(io.BytesIO(data))
    pyd = table.to_pydict()
    n = table.num_rows
    print(f"  -> Đã nạp {n} mẫu vi-alpaca.")
    samples = []
    for i in range(n):
        inst = clean_line(pyd["instruction"][i])
        inp = clean_line(pyd["input"][i])
        out = clean_line(pyd["output"][i])
        if not inst or not out:
            continue
        user = inst if not inp else f"{inst}\n{inp}"
        samples.append({
            "user": user,
            "jiker": out,
            "mood": "reasoning"
        })
    return samples


def stream_json_array(url: str, max_items: int = 50000, desc: str = ""):
    print(f"[{desc}] Đang kết nối {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    items = []
    with urllib.request.urlopen(req, timeout=60) as resp:
        decoder = json.JSONDecoder()
        buffer = ""
        # Đọc chunk đầu bỏ dấu '['
        chunk = resp.read(2048).decode("utf-8", errors="ignore")
        s_idx = chunk.find("[")
        buffer = chunk[s_idx + 1:] if s_idx != -1 else chunk

        while len(items) < max_items:
            chunk = resp.read(65536)
            if not chunk:
                break
            buffer += chunk.decode("utf-8", errors="ignore")
            while True:
                buffer = buffer.lstrip()
                if buffer.startswith(","):
                    buffer = buffer[1:].lstrip()
                if not buffer or buffer.startswith("]"):
                    break
                try:
                    obj, idx = decoder.raw_decode(buffer)
                    items.append(obj)
                    buffer = buffer[idx:]
                    if len(items) >= max_items:
                        break
                except ValueError:
                    break
            if len(items) % 5000 == 0 and len(items) > 0:
                print(f"    -> Đã đọc {len(items)}/{max_items} mục...")
    print(f"  -> Hoàn thành đọc: {len(items)} mục.")
    return items


def process_alpaca_gpt4():
    url = "https://huggingface.co/datasets/5CD-AI/Vietnamese-alpaca-gpt4-gg-translated/resolve/main/alpaca_gpt4_data_vi.json"
    raw_list = stream_json_array(url, max_items=50000, desc="3/6 GPT-4 Vietnamese Alpaca")
    samples = []
    for item in raw_list:
        inst = clean_line(item.get("instruction_vi") or item.get("instruction", ""))
        inp = clean_line(item.get("input_vi") or item.get("input", ""))
        out = clean_line(item.get("output_vi") or item.get("output", ""))
        if not inst or not out:
            continue
        user = inst if not inp else f"{inst}\n{inp}"
        samples.append({
            "user": user,
            "jiker": out,
            "mood": "reasoning"
        })
    return samples


def process_metamath():
    url = "https://huggingface.co/datasets/5CD-AI/Vietnamese-395k-meta-math-MetaMathQA-gg-translated/resolve/main/MetaMathQA-395K_json_vi.json"
    raw_list = stream_json_array(url, max_items=25000, desc="4/6 MetaMathQA Vietnamese")
    samples = []
    for item in raw_list:
        query = clean_line(item.get("query_vi") or item.get("query", ""))
        resp = clean_line(item.get("response_vi") or item.get("response", ""))
        if not query or not resp:
            continue
        # Làm sạch bớt marker #### nếu có
        resp = re.sub(r"####\s*", "Đáp số: ", resp)
        samples.append({
            "user": query,
            "jiker": resp,
            "mood": "reasoning"
        })
    return samples


def process_local_proprietary():
    print("[5/6] Đang nạp dữ liệu thuật toán và hội thoại nội bộ Jiker...")
    samples = []
    algo_path = "data/processed/code_algorithms.jsonl"
    if os.path.exists(algo_path):
        with open(algo_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    samples.append(json.loads(line))
        print(f"  -> Nạp {len(samples)} bài thuật toán Python nội bộ.")

    dialogue_path = "data/processed/dialogue.jsonl"
    d_count = 0
    if os.path.exists(dialogue_path):
        with open(dialogue_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    samples.append(json.loads(line))
                    d_count += 1
        print(f"  -> Nạp {d_count} mẫu hội thoại bạn gái ảo Jiker.")
    return samples


def main():
    print("=" * 70)
    print("XÂY DỰNG MEGA-CORPUS 140.000+ MẪU CHO NEXT-CONCEPT MODELING")
    print("=" * 70)

    all_samples = []
    all_samples.extend(process_python_code())
    all_samples.extend(process_vi_alpaca())
    all_samples.extend(process_alpaca_gpt4())
    all_samples.extend(process_metamath())
    all_samples.extend(process_local_proprietary())

    print(f"\nTổng số mẫu thu thập được: {len(all_samples)}")

    # Ghi ra file JSONL cho SFT
    print(f"Đang ghi ra {OUT_JSONL} ...")
    with open(OUT_JSONL, "w", encoding="utf-8") as f_jsonl:
        for s in all_samples:
            f_jsonl.write(json.dumps(s, ensure_ascii=False) + "\n")

    # Ghi ra file text cho Tokenizer BPE & VQ-VAE pretraining
    print(f"Đang trích xuất văn bản huấn luyện Tokenizer ra {OUT_TEXTS} ...")
    with open(OUT_TEXTS, "w", encoding="utf-8") as f_txt:
        for s in all_samples:
            u = s.get("user", "").strip()
            j = s.get("jiker", "").strip()
            if u:
                f_txt.write(u + "\n")
            if j:
                f_txt.write(j + "\n")

    jsonl_size_mb = os.path.getsize(OUT_JSONL) / (1024 * 1024)
    texts_size_mb = os.path.getsize(OUT_TEXTS) / (1024 * 1024)
    print("=" * 70)
    print("HOÀN THÀNH XÂY DỰNG BỘ DỮ LIỆU ĐA MIỀN TỪ CON SỐ 0!")
    print(f"File SFT: {OUT_JSONL} ({len(all_samples)} mẫu, {jsonl_size_mb:.1f} MB)")
    print(f"File Text: {OUT_TEXTS} ({texts_size_mb:.1f} MB)")
    print("=" * 70)


if __name__ == "__main__":
    main()
