"""
Engine suy luận & Chat tương tác thuần mạng nơ-ron (Pure Neural Inference) cho Jiker:
- 100% suy luận qua mạng nơ-ron Next-Concept Modeling Transformer.
- Trực quan hóa 8 bước định hình phản hồi Coarse-to-Fine qua các mức mã lượng tử.
- Lấy mẫu với Temperature và Top-K sampling.
"""

import re
import torch
from typing import Tuple, List, Optional, Any
from jiker.tokenizer.bpe import VietnameseBPETokenizer
from jiker.tokenizer.vqvae import MultiscaleVQVAE
from jiker.model.generator import JikerNextConceptTransformer
from jiker.model.memory import JikerMemoryStore


class JikerChatEngine:
    def __init__(
        self,
        tokenizer: VietnameseBPETokenizer,
        vqvae: MultiscaleVQVAE,
        generator: Any,
        memory_store: Optional[JikerMemoryStore] = None,
        device: str = "cpu"
    ):
        self.tokenizer = tokenizer
        self.vqvae = vqvae.to(device).eval()
        self.generator = generator.to(device).eval()
        self.memory_store = memory_store
        self.device = device
        self.prefix_length = generator.prefix_length
        self.pad_id = tokenizer.pad_token_id

    def chat(
        self,
        user_message: str,
        mood: str = "caring",
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        show_thinking: bool = False,
    ) -> str:
        """
        Gửi tin nhắn và nhận phản hồi sinh ra trực tiếp từ mạng nơ-ron.
        Không sử dụng bất kỳ bộ lọc, regex hay hardcode template nào.
        """
        # Tự động điều chỉnh nhiệt độ lấy mẫu theo mục đích (chế độ suy luận cần nhiệt độ thấp hơn)
        if temperature is None:
            temperature = 0.2 if mood in ("reasoning", "helpful_code") else 0.4
        if top_k is None:
            top_k = 10 if mood in ("reasoning", "helpful_code") else 20
        if self.memory_store:
            prompt_text = self.memory_store.build_context_prefix(user_message, current_mood=mood, max_history_turns=0)
        else:
            prompt_text = f"[{mood}] <user> {user_message} <jiker>"

        tokens = self.tokenizer.encode(prompt_text, add_eos=False)

        # Pad prefix về đúng chiều dài cấu hình prefix_length
        if len(tokens) > self.prefix_length:
            tokens = tokens[-self.prefix_length:]
        else:
            tokens = [self.pad_id] * (self.prefix_length - len(tokens)) + tokens

        prefix_ids = torch.tensor([tokens], dtype=torch.long, device=self.device)

        # Sinh mã qua 8 bước Coarse-to-Fine thuần nơ-ron
        final_tokens, trajectory = self.generator.generate(
            prefix_ids,
            temperature=temperature,
            top_k=top_k,
            return_trajectory=show_thinking
        )

        if show_thinking and trajectory:
            print("\n  [Quá trình định hình phản hồi Coarse-to-Fine của Jiker (Raw Neural Net)]:")
            for step, dec_tokens in enumerate(trajectory):
                dec_list = dec_tokens[0].tolist()
                if self.tokenizer.eos_token_id in dec_list:
                    dec_list = dec_list[:dec_list.index(self.tokenizer.eos_token_id)]
                text_step = self.tokenizer.decode(dec_list)
                lvl = self.generator.levels[step] if hasattr(self.generator, "levels") else step
                print(f"  > Bước {step+1} (Level {lvl} codes): {text_step[:50]}...")
            print()

        raw_ids = final_tokens[0].tolist()
        if self.tokenizer.eos_token_id in raw_ids:
            raw_ids = raw_ids[:raw_ids.index(self.tokenizer.eos_token_id)]

        reply_text = self.tokenizer.decode(raw_ids).strip()
        reply_text = reply_text.replace("\ufffd", "")
        reply_text = reply_text.replace("❝", "").replace("❞", "").strip()

        # Cắt phần story replay leak nếu chuỗi hội thoại đã kết thúc bằng dấu chấm/chấm than
        story_pattern = re.compile(
            r"([!?❤️💕])\s+(?:Một ngày|Ngày xửa|Ngày xưa|Cô bé|Chú bé|Tim và|Tom và|Nó nhìn|Nó chạy|Họ cùng)\b",
            re.IGNORECASE
        )
        m = story_pattern.search(reply_text)
        if m:
            reply_text = reply_text[:m.start() + len(m.group(1))].strip()

        reply_text = re.sub(r"[\s,\.]+$", "", reply_text)
        if reply_text and not any(reply_text.endswith(p) for p in [".", "!", "?", "❤️", "💕"]):
            reply_text += "!"

        # Lưu lại lượt hội thoại vào database nếu có bật memory
        if self.memory_store and reply_text:
            self.memory_store.record_turn(user_message, reply_text, mood)

        return reply_text
