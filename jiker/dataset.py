"""
Xử lý dữ liệu và DataLoaders cho Jiker:
- Dữ liệu Stage 1 (VQ-VAE): Các đoạn văn bản tiếng Việt & Code tự do.
- Dữ liệu Stage 2 (Generator): Cặp hội thoại (User Prompt -> Jiker Target Response).
"""

import json
import os
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Optional
from jiker.tokenizer.bpe import VietnameseBPETokenizer

class VQVAETrainingDataset(Dataset):
    """Dataset cho huấn luyện VQ-VAE Tokenizer (chuỗi văn bản có độ dài target_length)."""
    def __init__(self, texts: List[str], tokenizer: VietnameseBPETokenizer, target_length: int = 64):
        self.texts = texts
        self.tokenizer = tokenizer
        self.target_length = target_length
        self.pad_id = tokenizer.pad_token_id
        self.eos_id = tokenizer.eos_token_id

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        tokens = self.tokenizer.encode(text, add_eos=True)
        
        # Cắt ngắn hoặc đệm (pad) về đúng độ dài target_length
        if len(tokens) > self.target_length:
            tokens = tokens[:self.target_length]
        else:
            tokens = tokens + [self.pad_id] * (self.target_length - len(tokens))

        return torch.tensor(tokens, dtype=torch.long)


class JikerDialogueDataset(Dataset):
    """
    Dataset cho huấn luyện Jiker Generator (Stage 2 SFT):
    Prefix: Prompt của người dùng kèm chỉ dẫn cảm xúc.
    Target: Câu trả lời mẫu của Jiker.
    """
    def __init__(
        self,
        jsonl_path: str,
        tokenizer: VietnameseBPETokenizer,
        prefix_length: int = 128,
        target_length: int = 64,
    ):
        self.tokenizer = tokenizer
        self.prefix_length = prefix_length
        self.target_length = target_length
        self.pad_id = tokenizer.pad_token_id
        self.eos_id = tokenizer.eos_token_id
        self.items: List[Dict[str, str]] = []

        if os.path.exists(jsonl_path):
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self.items.append(json.loads(line))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        user_msg = item.get("user", "")
        jiker_msg = item.get("jiker", "")
        mood = item.get("mood", "affectionate")

        # Định dạng Prefix: [Cảm xúc] <user> Câu hỏi <jiker>
        prompt_text = f"[{mood}] <user> {user_msg} <jiker>"
        prefix_tokens = self.tokenizer.encode(prompt_text, add_eos=False)

        # Pad hoặc cắt ngắn Prefix
        if len(prefix_tokens) > self.prefix_length:
            prefix_tokens = prefix_tokens[-self.prefix_length:]
        else:
            prefix_tokens = [self.pad_id] * (self.prefix_length - len(prefix_tokens)) + prefix_tokens

        # Target Tokens
        target_tokens = self.tokenizer.encode(jiker_msg, add_eos=True)
        if len(target_tokens) > self.target_length:
            target_tokens = target_tokens[:self.target_length]
        else:
            target_tokens = target_tokens + [self.pad_id] * (self.target_length - len(target_tokens))

        return {
            "prefix_ids": torch.tensor(prefix_tokens, dtype=torch.long),
            "target_ids": torch.tensor(target_tokens, dtype=torch.long),
            "user_text": user_msg,
            "jiker_text": jiker_msg,
        }


def get_dialogue_loader(jsonl_path: str, tokenizer: VietnameseBPETokenizer, batch_size: int = 16, **kwargs) -> DataLoader:
    ds = JikerDialogueDataset(jsonl_path, tokenizer, **kwargs)
    return DataLoader(ds, batch_size=batch_size, shuffle=True)
