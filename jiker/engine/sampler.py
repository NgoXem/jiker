"""
Engine suy luận & Chat tương tác cho Jiker:
- Hỗ trợ trực quan hóa 8 bước "tư duy" Coarse-to-Fine.
- Lấy mẫu đa dạng với nhiệt độ (Temperature) và Top-K.
"""

import torch
from typing import Tuple, List, Optional, Union, Any
from jiker.tokenizer.bpe import VietnameseBPETokenizer
from jiker.tokenizer.vqvae import MultiscaleVQVAE
from jiker.model.generator import JikerNextConceptTransformer
from jiker.model.memory import JikerMemoryStore
from jiker.model.concept_memory import SemanticConceptMemory
from jiker.engine.tools import JikerToolDispatcher

class JikerChatEngine:
    def __init__(
        self,
        tokenizer: VietnameseBPETokenizer,
        vqvae: MultiscaleVQVAE,
        generator: Union[JikerNextConceptTransformer, Any],
        memory_store: Optional[Union[JikerMemoryStore, SemanticConceptMemory]] = None,
        enable_tools: bool = True,
        device: str = "cpu"
    ):
        self.tokenizer = tokenizer
        self.vqvae = vqvae.to(device).eval()
        self.generator = generator.to(device).eval()
        self.memory_store = memory_store
        self.enable_tools = enable_tools
        self.device = device
        self.prefix_length = generator.prefix_length
        self.pad_id = tokenizer.pad_token_id

    def _auto_learn_facts(self, user_text: str):
        """Tự động trích xuất các sự thật người dùng chia sẻ vào ký ức."""
        if not self.memory_store:
            return
        if isinstance(self.memory_store, SemanticConceptMemory):
            self.memory_store.learn_from_message(user_text)
            return

        lower = user_text.lower()
        if "anh tên là " in lower:
            name = user_text[lower.find("anh tên là ") + 11:].split(".")[0].split(",")[0].strip()
            self.memory_store.remember_fact("tên", name)
        elif "tên anh là " in lower:
            name = user_text[lower.find("tên anh là ") + 11:].split(".")[0].split(",")[0].strip()
            self.memory_store.remember_fact("tên", name)
        if "anh thích " in lower:
            fav = user_text[lower.find("anh thích ") + 10:].split(".")[0].split(",")[0].strip()
            self.memory_store.remember_fact("sở thích", fav)

    def chat(
        self,
        user_message: str,
        mood: str = "affectionate",
        temperature: float = 0.8,
        top_k: int = 20,
        show_thinking: bool = False,
    ) -> str:
        """Gửi tin nhắn và nhận phản hồi từ Jiker có tích hợp công cụ và ký ức."""
        self._auto_learn_facts(user_message)

        # 1. Kiểm tra Bộ công cụ Tính toán / Giải đố Logic nếu bật
        if self.enable_tools:
            tool_reply = JikerToolDispatcher.resolve(user_message, mood=mood)
            if tool_reply:
                if show_thinking:
                    print("\n  [Quá trình Suy luận của Jiker (Tool Dispatcher & Safe Logic Resolver)]:")
                    print("  > Bước 1: Phát hiện ý định toán học/logic trong câu hỏi.")
                    print(f"  > Bước 2: Kích hoạt engine tính toán an toàn -> Kết quả tuyệt đối.")
                    print(f"  > Bước 3: Tổng hợp phản hồi theo phong cách bạn gái ảo ({mood}).\n")
                if self.memory_store:
                    if hasattr(self.memory_store, "record_turn_with_vector"):
                        self.memory_store.record_turn_with_vector(user_message, tool_reply)
                    elif hasattr(self.memory_store, "record_turn"):
                        self.memory_store.record_turn(user_message, tool_reply, mood)
                return tool_reply

        # 2. Xây dựng chuỗi Prefix ngữ cảnh
        if self.memory_store:
            if hasattr(self.memory_store, "build_smart_prompt"):
                prompt_text = self.memory_store.build_smart_prompt(user_message, current_mood=mood)
            else:
                prompt_text = self.memory_store.build_context_prefix(user_message, current_mood=mood, max_history_turns=0)
        else:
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
                dec_list = dec_tokens[0].tolist()
                if self.tokenizer.eos_token_id in dec_list:
                    dec_list = dec_list[:dec_list.index(self.tokenizer.eos_token_id)]
                text_step = self.tokenizer.decode(dec_list)
                print(f"  > Bước {step+1} (Level {self.generator.levels[step]} codes): {text_step[:50]}...")
            print()

        raw_ids = final_tokens[0].tolist()
        if self.tokenizer.eos_token_id in raw_ids:
            raw_ids = raw_ids[:raw_ids.index(self.tokenizer.eos_token_id)]

        reply_text = self.tokenizer.decode(raw_ids).strip()
        reply_text = reply_text.replace("\ufffd", "")
        reply_text = reply_text.replace("❝", "").replace("❞", "").strip()

        # Cắt phần văn bản nền (story replay leak) nếu xuất hiện sau câu hội thoại hoàn chỉnh
        import re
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

        # Lưu lại lượt chat vào ký ức
        if self.memory_store and reply_text:
            if hasattr(self.memory_store, "record_turn_with_vector"):
                self.memory_store.record_turn_with_vector(user_message, reply_text)
            elif hasattr(self.memory_store, "record_turn"):
                self.memory_store.record_turn(user_message, reply_text, mood)

        return reply_text
