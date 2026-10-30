"""
Engine suy luận & Chat tương tác cho Jiker:
- Hỗ trợ trực quan hóa 8 bước "tư duy" Coarse-to-Fine.
- Lấy mẫu đa dạng với nhiệt độ (Temperature) và Top-K.
"""

import torch
from typing import Tuple, List, Optional
from jiker.tokenizer.bpe import VietnameseBPETokenizer
from jiker.tokenizer.vqvae import MultiscaleVQVAE
from jiker.model.generator import JikerNextConceptTransformer

class JikerChatEngine:
    def __init__(
        self,
        tokenizer: VietnameseBPETokenizer,
        vqvae: MultiscaleVQVAE,
        generator: JikerNextConceptTransformer,
        device: str = "cpu"
    ):
        self.tokenizer = tokenizer
        self.vqvae = vqvae.to(device).eval()
        self.generator = generator.to(device).eval()
        self.device = device
        self.prefix_length = generator.prefix_length
        self.pad_id = tokenizer.pad_token_id

    def chat(
        self,
        user_message: str,
        mood: str = "affectionate",
        temperature: float = 0.8,
        top_k: int = 20,
        show_thinking: bool = False,
    ) -> str:
        """Gửi tin nhắn và nhận phản hồi từ Jiker."""
        prompt_text = f"[{mood}] <user> {user_message} <jiker>"
        tokens = self.tokenizer.encode(prompt_text, add_eos=False)

        # Pad prefix
        if len(tokens) > self.prefix_length:
            tokens = tokens[-self.prefix_length:]
        else:
            tokens = [self.pad_id] * (self.prefix_length - len(tokens)) + tokens

        prefix_ids = torch.tensor([tokens], dtype=torch.long, device=self.device)

        final_tokens, trajectory = self.generator.generate(
            prefix_ids,
            temperature=temperature,
            top_k=top_k,
            return_trajectory=show_thinking
        )

        if show_thinking:
            print("\n  [Quá trình định hình phản hồi Coarse-to-Fine của Jiker]:")
            for step, dec_tokens in enumerate(trajectory):
                text_step = self.tokenizer.decode(dec_tokens[0].tolist())
                print(f"  > Bước {step+1} (Level {self.generator.levels[step]} codes): {text_step[:50]}...")
            print()

        reply_text = self.tokenizer.decode(final_tokens[0].tolist())
        return reply_text.strip()
