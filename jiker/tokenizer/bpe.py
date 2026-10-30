"""
Bộ tách từ BPE (Byte-Pair Encoding) thật sự cho tiếng Việt, emoji và ký tự code.

Các sửa đổi quan trọng so với bản gốc:
- Trước đây `train_from_texts` chỉ đếm tần suất từ nguyên vẹn (word-frequency),
  không học merge nào: các từ hiếm bị bẻ thành từng byte đơn lẻ khiến chuỗi token
  dài gấp nhiều lần. Bản này triển khai BPE byte-level chuẩn:
    1. Tách văn bản thành các "từ" bằng regex kiểu GPT-2 (giữ dấu cách đầu từ,
       tách số, tách ký tự lạ, giữ nguyên ký tự Unicode tiếng Việt / emoji).
    2. Học các cặp byte liền kề có tần suất cao nhất rồi gộp dần (merge),
      mỗi merge tạo ra 1 token mới theo thứ tự ưu tiên.
    3. Khi encode, áp dụng các merge theo đúng thứ tự ưu tiên trong phạm vi
      từng "từ" - đúng chuẩn GPT-2 / NCM.
- Đảm bảo không bao giờ OOV: mọi ký tự đều fallback về byte gốc (256 byte luôn
  có mặt trong từ vựng ngay từ đầu).
- Special token (`<user>`, `<jiker>`, ...) được tách ra trước khi BPE nên
  không bao giờ bị bẻ gãy.
- Round-trip chuẩn xác tuyệt đối: decode(encode(text)) == text.
"""

import json
import os
from typing import Dict, List, Optional, Tuple

import regex as re

SPECIAL_TOKENS = {
    "<pad>": 0,
    "<eos>": 1,
    "<unk>": 2,
    "<user>": 3,
    "<jiker>": 4,
}

# Pattern tách từ kiểu GPT-2: hỗ trợ tiếng Việt có dấu (\p{L} theo Unicode),
# số, chuỗi ký tự lạ, và các cụm khoảng trắng (bao gồm dấu cách đầu từ).
_GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


class VietnameseBPETokenizer:
    """BPE byte-level tokenizer cho tiếng Việt, emoji và code."""

    def __init__(self, vocab_file: str = None):
        self.special_tokens = SPECIAL_TOKENS.copy()
        self.pad_token_id = SPECIAL_TOKENS["<pad>"]
        self.eos_token_id = SPECIAL_TOKENS["<eos>"]
        self.unk_token_id = SPECIAL_TOKENS["<unk>"]
        self.user_token_id = SPECIAL_TOKENS["<user>"]
        self.jiker_token_id = SPECIAL_TOKENS["<jiker>"]

        # id -> bytes: bảng từ vựng cuối (gồm special + 256 byte + các merge)
        self.vocab: Dict[int, bytes] = {}
        # bytes -> id: bảng tra ngược để encode
        self.token_to_id: Dict[str, int] = {}
        # (bytes_a, bytes_b) -> thứ tự ưu tiên merge (nhỏ hơn = merge trước)
        self.merges: Dict[Tuple[bytes, bytes], int] = {}

        if vocab_file and os.path.exists(vocab_file):
            self.load(vocab_file)
        else:
            self._init_default_vocab()

    # ------------------------------------------------------------------ #
    # Khởi tạo từ vựng
    # ------------------------------------------------------------------ #

    def _init_default_vocab(self):
        """Từ vựng khởi đầu: special tokens + toàn bộ 256 byte UTF-8."""
        self.vocab = {}
        for tok, idx in self.special_tokens.items():
            self.vocab[idx] = tok.encode("utf-8")
        next_id = len(self.special_tokens)
        for b in range(256):
            self.vocab[next_id] = bytes([b])
            next_id += 1
        self.merges = {}
        self._rebuild_reverse()

    def _rebuild_reverse(self):
        """Tái tạo bảng tra ngược bytes -> id."""
        self.token_to_id = {}
        for idx, b in self.vocab.items():
            # Special token có thể trùng bytes với token thường, ưu tiên id nhỏ
            if b not in self.token_to_id or idx < self.token_to_id[b]:
                self.token_to_id[b] = idx

    # ------------------------------------------------------------------ #
    # Huấn luyện BPE
    # ------------------------------------------------------------------ #

    def train_from_texts(self, texts: List[str], target_vocab_size: int = 4096):
        """
        Học BPE byte-level trên danh sách văn bản.

        Quy trình:
        1. Tách văn bản thành các "từ" (word pieces) bằng regex GPT-2.
        2. Đếm tần suất từng từ.
        3. Lặp: tìm cặp byte liền kề phổ biến nhất trong các từ đang mở,
           gộp cặp đó thành token mới, thêm vào vocab + bảng merges.
        4. Dừng khi đủ `target_vocab_size` hoặc không còn cặp nào để gộp.
        """
        self._init_default_vocab()

        # 1. Tách từ và đếm tần suất
        word_freq: Dict[str, int] = {}
        for text in texts:
            for word in re.findall(_GPT2_SPLIT_PATTERN, text):
                word_freq[word] = word_freq.get(word, 0) + 1

        # 2. Biển diễn mỗi từ dưới dạng danh sách các bytes token
        words: List[List[bytes]] = [
            [bytes([b]) for b in word.encode("utf-8")]
            for word in word_freq
        ]
        freqs: List[int] = list(word_freq.values())

        next_id = len(self.vocab)
        num_merges = max(0, target_vocab_size - next_id)

        for _ in range(num_merges):
            # Đếm tần suất từng cặp byte liền kề (có trọng số theo tần suất từ)
            pair_counts: Dict[Tuple[bytes, bytes], int] = {}
            for parts, freq in zip(words, freqs):
                for a, b in zip(parts, parts[1:]):
                    pair_counts[(a, b)] = pair_counts.get((a, b), 0) + freq

            if not pair_counts:
                break

            # Chọn cặp phổ biến nhất (thứ tự từ điển để deterministic khi hòa)
            best_pair = max(sorted(pair_counts), key=lambda p: (pair_counts[p], p))
            if pair_counts[best_pair] < 2:
                break  # Cặp chỉ xuất hiện 1 lần: merge không còn ý nghĩa thống kê

            merged = best_pair[0] + best_pair[1]
            if merged in self.token_to_id:
                break  # Token đã tồn tại, tránh trùng lặp

            # 3. Ghi nhận merge và áp dụng lên các từ
            self.merges[best_pair] = len(self.merges)
            self.vocab[next_id] = merged
            next_id += 1

            new_words = []
            for parts in words:
                new_parts = []
                i = 0
                while i < len(parts):
                    if (
                        i < len(parts) - 1
                        and parts[i] == best_pair[0]
                        and parts[i + 1] == best_pair[1]
                    ):
                        new_parts.append(merged)
                        i += 2
                    else:
                        new_parts.append(parts[i])
                        i += 1
                new_words.append(new_parts)
            words = new_words

        self._rebuild_reverse()

    # ------------------------------------------------------------------ #
    # Encode / Decode
    # ------------------------------------------------------------------ #

    def _bpe_encode_word(self, word: str) -> List[int]:
        """Áp dụng các merge theo thứ tự ưu tiên cho một từ."""
        parts = [bytes([b]) for b in word.encode("utf-8")]

        while len(parts) >= 2:
            # Tìm cặp liền kề có thứ tự ưu tiên nhỏ nhất (merge sớm nhất)
            best_rank = None
            best_pair = None
            for pair in zip(parts, parts[1:]):
                rank = self.merges.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair

            if best_pair is None:
                break  # Không còn merge nào áp dụng được

            merged = best_pair[0] + best_pair[1]
            new_parts = []
            i = 0
            while i < len(parts):
                if (
                    i < len(parts) - 1
                    and parts[i] == best_pair[0]
                    and parts[i + 1] == best_pair[1]
                ):
                    new_parts.append(merged)
                    i += 2
                else:
                    new_parts.append(parts[i])
                    i += 1
            parts = new_parts

        # Tra id từng token; fallback về unk (thực tế không xảy ra vì đã có 256 byte)
        return [self.token_to_id.get(p, self.unk_token_id) for p in parts]

    def encode(self, text: str, add_eos: bool = False) -> List[int]:
        """Chuyển chuỗi văn bản thành danh sách token IDs."""
        if not text:
            return [self.eos_token_id] if add_eos else []

        # Tách các special token ra trước để không bị BPE bẻ gãy
        special_pattern = "(" + "|".join(
            re.escape(s) for s in sorted(self.special_tokens, key=len, reverse=True)
        ) + ")"

        tokens: List[int] = []
        for chunk in re.split(special_pattern, text):
            if not chunk:
                continue
            if chunk in self.special_tokens:
                tokens.append(self.special_tokens[chunk])
            else:
                for word in re.findall(_GPT2_SPLIT_PATTERN, chunk):
                    tokens.extend(self._bpe_encode_word(word))

        if add_eos:
            tokens.append(self.eos_token_id)
        return tokens

    def decode(self, token_ids: List[int]) -> str:
        """Chuyển danh sách token IDs thành chuỗi văn bản UTF-8."""
        raw = bytearray()
        for tid in token_ids:
            if tid in (self.pad_token_id, self.eos_token_id):
                continue
            b = self.vocab.get(tid)
            if b is not None:
                raw.extend(b)
        return raw.decode("utf-8", errors="replace")

    # ------------------------------------------------------------------ #
    # Lưu / tải
    # ------------------------------------------------------------------ #

    def save(self, filepath: str):
        """Lưu từ vựng và bảng merges ra file JSON (bytes mã hóa dạng list int)."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        data = {
            "vocab": {
                str(idx): list(b) for idx, b in self.vocab.items()
            },
            "merges": [
                [list(pair[0]), list(pair[1])]
                for pair, _rank in sorted(
                    self.merges.items(), key=lambda kv: kv[1]
                )
            ],
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    def load(self, filepath: str):
        """Tải từ vựng và bảng merges từ file JSON."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Dữ liệu cũ (chỉ có bảng word -> id): rebuild từ vựng mặc định
        if "vocab" not in data:
            self._init_default_vocab()
            self.token_to_id = {k: int(v) for k, v in data.items()}
            self.vocab = {
                idx: self._id_to_bytes(tok) for tok, idx in self.token_to_id.items()
            }
            self._rebuild_reverse()
            return

        self.vocab = {int(idx): bytes(b) for idx, b in data["vocab"].items()}
        self.merges = {
            (bytes(a), bytes(b)): rank
            for rank, (a, b) in enumerate(data["merges"])
        }
        self._rebuild_reverse()

    def _id_to_bytes(self, token_str: str) -> bytes:
        """Hỗ trợ nạp từ vựng dạng cũ: token '<byte_N>' hoặc chuỗi thường."""
        if token_str.startswith("<byte_") and token_str.endswith(">"):
            return bytes([int(token_str[6:-1])])
        if token_str.startswith("<") and token_str.endswith(">"):
            return token_str.encode("utf-8")
        return token_str.encode("utf-8")

    def __len__(self):
        return len(self.vocab)
