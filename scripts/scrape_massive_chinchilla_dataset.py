"""
Cào & Xử lý Bộ Dữ liệu Quy mô Khổng lồ (Chinchilla-Overwhelming Dataset):
Nguồn:
1. 5CD-AI/Vietnamese-alpaca-gpt4-gg-translated (Lập trình, Tri thức, Hướng dẫn GPT-4 tiếng Việt).
2. 5CD-AI/Vietnamese-395k-meta-math-MetaMathQA-gg-translated (Suy luận Toán học & Logic tiếng Việt).
3. Kho Thuật toán & Cấu trúc dữ liệu Python độc quyền của Jiker.
4. Kho Hội thoại Thấu cảm Bạn gái ảo Jiker (Anti-Forgetting).

Lọc nghiêm ngặt:
- Khử trùng lặp và rác.
- Độ dài target súc tích, cô đọng (dưới 60 tokens) để vừa vặn cấu trúc NCM (CTX = 64).
- Phân loại mood tự động: 'helpful_code', 'reasoning', 'caring', 'playful'.
"""

import os
import sys
import json
import urllib.request
import re
import random

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from jiker.tokenizer.bpe import VietnameseBPETokenizer

random.seed(2026)


def clean_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def stream_json_array(url: str, max_items: int = 10000):
    """Tải và parse danh sách JSON từ URL qua streaming buffer để không tràn RAM."""
    print(f"Đang kết nối tới: {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    
    with urllib.request.urlopen(req, timeout=60) as resp:
        decoder = json.JSONDecoder()
        buffer = ""
        items_yielded = 0
        
        # Đọc bỏ ký tự '[' mở đầu danh sách
        chunk = resp.read(1024).decode("utf-8", errors="ignore")
        start_idx = chunk.find("[")
        if start_idx != -1:
            buffer = chunk[start_idx + 1:]
        else:
            buffer = chunk

        while True:
            buffer = buffer.lstrip(" \r\n\t,")
            if not buffer:
                chunk = resp.read(8192).decode("utf-8", errors="ignore")
                if not chunk:
                    break
                buffer += chunk
                continue

            if buffer.startswith("]"):
                break

            try:
                obj, idx = decoder.raw_decode(buffer)
                yield obj
                items_yielded += 1
                if items_yielded >= max_items:
                    break
                buffer = buffer[idx:]
            except json.JSONDecodeError:
                chunk = resp.read(8192).decode("utf-8", errors="ignore")
                if not chunk:
                    break
                buffer += chunk


def main():
    print("=" * 65)
    print("BẮT ĐẦU CÀO & XỬ LÝ DATASET ÁP ĐẢO ĐỊNH LUẬT CHINCHILLA CHO JIKER")
    print("=" * 65)

    tok = VietnameseBPETokenizer("checkpoints/vocab.json")
    out_file = "data/processed/chinchilla_master_dataset.jsonl"
    os.makedirs(os.path.dirname(out_file), exist_ok=True)

    collected = []
    seen_prompts = set()

    # 1. Nạp toàn bộ dữ liệu thuật toán Python hiện có của Jiker (1.028 mẫu)
    algo_file = "data/processed/code_algorithms.jsonl"
    if os.path.exists(algo_file):
        with open(algo_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    it = json.loads(line)
                    prompt = clean_text(it["user"])
                    if prompt not in seen_prompts:
                        seen_prompts.add(prompt)
                        collected.append(it)
        print(f"[1/4] Nạp {len(collected)} mẫu thuật toán Python độc quyền.")

    # 2. Cào từ Vietnamese Alpaca GPT-4 (Lọc các mẫu Code, Logic, Tri thức)
    alpaca_url = "https://huggingface.co/datasets/5CD-AI/Vietnamese-alpaca-gpt4-gg-translated/resolve/main/alpaca_gpt4_data_vi.json"
    alpaca_count = 0
    try:
        for item in stream_json_array(alpaca_url, max_items=25000):
            q = item.get("instruction_vi", "").strip()
            inp = item.get("input_vi", "").strip()
            ans = item.get("output_vi", "").strip()

            if inp:
                q = f"{q}\n{inp}".strip()

            if not q or not ans:
                continue

            q = clean_text(q)
            ans = clean_text(ans)

            # Lọc theo độ dài token: phù hợp với NCM CTX=64
            # Nếu câu trả lời quá dài, cắt lấy câu đầu tiên hoặc tóm lược logic
            ans_tokens = tok.encode(ans, add_eos=True)
            if len(ans_tokens) > 60:
                sentences = re.split(r"(?<=[.!?])\s+", ans)
                condensed = ""
                for s in sentences:
                    test_len = len(tok.encode(condensed + " " + s, add_eos=True))
                    if test_len <= 58:
                        condensed = (condensed + " " + s).strip()
                    else:
                        break
                ans = condensed

            if len(ans) < 15 or len(tok.encode(ans, add_eos=True)) < 5:
                continue

            if q in seen_prompts:
                continue

            # Phân loại mood
            is_code = any(kw in q.lower() or kw in ans.lower() for kw in [
                "python", "hàm", "thuật toán", "code", "mảng", "chuỗi", "biến", "vòng lặp", "class", "def ", "list"
            ])
            mood = "helpful_code" if is_code else "reasoning"

            seen_prompts.add(q)
            collected.append({"user": q, "jiker": ans, "mood": mood})
            alpaca_count += 1
            if alpaca_count % 1000 == 0:
                print(f"  --> Đã cào và lọc {alpaca_count} mẫu từ Vietnamese Alpaca GPT-4...")
    except Exception as e:
        print(f"Lỗi khi cào Alpaca: {e}")

    print(f"[2/4] Đã nạp thành công {alpaca_count} mẫu từ Vietnamese Alpaca GPT-4.")

    # 3. Cào từ MetaMathQA Vietnamese (Toán học & Suy luận Logic)
    math_url = "https://huggingface.co/datasets/5CD-AI/Vietnamese-395k-meta-math-MetaMathQA-gg-translated/resolve/main/MetaMathQA-395K_json_vi.json"
    math_count = 0
    try:
        for item in stream_json_array(math_url, max_items=25000):
            q = item.get("query_vi", "") or item.get("original_question_vi", "")
            ans = item.get("response_vi", "") or item.get("original_answer_vi", "")

            if not q or not ans:
                continue

            q = clean_text(q)
            ans = clean_text(ans)

            # Rút trích bước giải cuối và đáp án súc tích
            ans_tokens = tok.encode(ans, add_eos=True)
            if len(ans_tokens) > 60:
                sentences = re.split(r"(?<=[.!?])\s+", ans)
                # Lấy các câu kết luận cuối cùng (thường chứa đáp án)
                condensed = sentences[-1] if len(sentences) >= 1 else ans[:150]
                if len(sentences) >= 2 and len(tok.encode(sentences[-2] + " " + condensed, add_eos=True)) <= 58:
                    condensed = sentences[-2] + " " + condensed
                ans = condensed.strip()

            if len(ans) < 10 or len(tok.encode(ans, add_eos=True)) < 5:
                continue

            if q in seen_prompts:
                continue

            seen_prompts.add(q)
            collected.append({"user": q, "jiker": ans, "mood": "reasoning"})
            math_count += 1
            if math_count % 1000 == 0:
                print(f"  --> Đã cào và lọc {math_count} mẫu từ Vietnamese MetaMathQA...")
    except Exception as e:
        print(f"Lỗi khi cào MetaMathQA: {e}")

    print(f"[3/4] Đã nạp thành công {math_count} mẫu từ MetaMathQA tiếng Việt.")

    # 4. Nạp hội thoại bạn gái cảm xúc (Anti-Forgetting)
    dialogue_file = "data/raw/dialogue_full.jsonl"
    dialogue_count = 0
    if os.path.exists(dialogue_file):
        with open(dialogue_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    it = json.loads(line)
                    q = clean_text(it["user"])
                    if q not in seen_prompts:
                        seen_prompts.add(q)
                        collected.append(it)
                        dialogue_count += 1
                        if dialogue_count >= 3000:
                            break
    print(f"[4/4] Nạp {dialogue_count} mẫu hội thoại thấu cảm bạn gái ảo Jiker.")

    # Trộn ngẫu nhiên toàn bộ tập dữ liệu
    random.shuffle(collected)

    with open(out_file, "w", encoding="utf-8") as f:
        for item in collected:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"\n=================================================================")
    print(f">>> ĐÃ TẠO THÀNH CÔNG BỘ DỮ LIỆU CHINCHILLA MASTER: {len(collected)} MẪU <<<")
    print(f"Đường dẫn lưu trữ vĩnh viễn: {out_file}")
    print(f"=================================================================")

    # Phân bổ
    stats = {}
    for it in collected:
        m = it.get("mood", "other")
        stats[m] = stats.get(m, 0) + 1
    for m, c in sorted(stats.items(), key=lambda x: -x[1]):
        print(f"  - {m:15s}: {c:5d} mẫu ({c/len(collected)*100:.1f}%)")


if __name__ == "__main__":
    main()
