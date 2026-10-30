"""
Bộ tách từ BPE (Byte-Pair Encoding) tối ưu cho tiếng Việt, emoji và ký tự code.
Đảm bảo không bao giờ bị lỗi OOV (Out of Vocab) bằng cơ chế fallback byte.
"""

import json
import os
from typing import List, Dict

SPECIAL_TOKENS = {
    "<pad>": 0,
    "<eos>": 1,
    "<unk>": 2,
    "<user>": 3,
    "<jiker>": 4,
}

class VietnameseBPETokenizer:
    def __init__(self, vocab_file: str = None):
        self.special_tokens = SPECIAL_TOKENS.copy()
        self.pad_token_id = SPECIAL_TOKENS["<pad>"]
        self.eos_token_id = SPECIAL_TOKENS["<eos>"]
        self.unk_token_id = SPECIAL_TOKENS["<unk>"]
        self.user_token_id = SPECIAL_TOKENS["<user>"]
        self.jiker_token_id = SPECIAL_TOKENS["<jiker>"]

        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}

        if vocab_file and os.path.exists(vocab_file):
            self.load(vocab_file)
        else:
            self._init_default_vocab()

    def _init_default_vocab(self):
        """Khởi tạo từ vựng mặc định với Special tokens + Byte UTF-8 fallback."""
        self.token_to_id = self.special_tokens.copy()
        idx = len(self.special_tokens)
        
        # Thêm 256 byte cơ bản để fallback mọi ký tự UTF-8 (tiếng Việt, emoji, code)
        for b in range(256):
            b_str = f"<byte_{b}>"
            self.token_to_id[b_str] = idx
            idx += 1
            
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}

    def train_from_texts(self, texts: List[str], target_vocab_size: int = 4096):
        """
        Huấn luyện BPE đơn giản trên danh sách văn bản tiếng Việt.
        """
        self._init_default_vocab()
        
        # Đếm tần suất các từ/cụm ký tự phổ biến
        word_freq = {}
        for text in texts:
            words = text.split()
            for w in words:
                word_freq[w] = word_freq.get(w, 0) + 1
                
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        
        current_id = len(self.token_to_id)
        for w, _ in sorted_words:
            if current_id >= target_vocab_size:
                break
            if w not in self.token_to_id:
                self.token_to_id[w] = current_id
                self.id_to_token[current_id] = w
                current_id += 1

    def encode(self, text: str, add_eos: bool = False) -> List[int]:
        """Chuyển chuỗi văn bản thành danh sách token IDs."""
        tokens = []
        words = text.split(" ")
        for i, word in enumerate(words):
            if word in self.token_to_id:
                tokens.append(self.token_to_id[word])
            else:
                # Byte fallback cho từng ký tự
                for byte_val in word.encode("utf-8"):
                    b_str = f"<byte_{byte_val}>"
                    tokens.append(self.token_to_id.get(b_str, self.unk_token_id))
            
            # Thêm khoảng trắng nếu chưa phải từ cuối
            if i < len(words) - 1:
                space_str = "<byte_32>"
                tokens.append(self.token_to_id.get(space_str, 37))
                
        if add_eos:
            tokens.append(self.eos_token_id)
        return tokens

    def decode(self, token_ids: List[int]) -> str:
        """Chuyển danh sách token IDs thành chuỗi văn bản UTF-8."""
        raw_bytes = bytearray()
        parts = []
        
        for tid in token_ids:
            if tid in (self.pad_token_id, self.eos_token_id):
                continue
            token_str = self.id_to_token.get(tid, "")
            if token_str.startswith("<byte_") and token_str.endswith(">"):
                try:
                    b_val = int(token_str[6:-1])
                    raw_bytes.append(b_val)
                except ValueError:
                    pass
            else:
                if len(raw_bytes) > 0:
                    parts.append(raw_bytes.decode("utf-8", errors="replace"))
                    raw_bytes.clear()
                parts.append(token_str)
                
        if len(raw_bytes) > 0:
            parts.append(raw_bytes.decode("utf-8", errors="replace"))
            
        return "".join(parts)

    def save(self, filepath: str):
        """Lưu bảng từ vựng ra file JSON."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.token_to_id, f, ensure_ascii=False, indent=2)

    def load(self, filepath: str):
        """Tải bảng từ vựng từ file JSON."""
        with open(filepath, "r", encoding="utf-8") as f:
            self.token_to_id = json.load(f)
        self.id_to_token = {int(v): k for k, v in self.token_to_id.items()}

    def __len__(self):
        return len(self.token_to_id)
