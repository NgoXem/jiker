"""
Entrypoint Trò chuyện tương tác với Jiker (CLI Chat):
Cách dùng:
  python chat.py --show-thinking
"""

import argparse
import os
import torch

from jiker.tokenizer.bpe import VietnameseBPETokenizer
from jiker.tokenizer.vqvae import MultiscaleVQVAE
from jiker.model.generator import JikerNextConceptTransformer
from jiker.engine.sampler import JikerChatEngine

def parse_args():
    default_vocab = "checkpoints/vocab.json" if os.path.exists("checkpoints/vocab.json") else "data/processed/bpe_vocab.json"
    default_vqvae = "checkpoints/tokenizer_best.pt" if os.path.exists("checkpoints/tokenizer_best.pt") else "checkpoints/tokenizer_vqvae.pt"
    default_gen = "checkpoints/sft_generator_best.pt" if os.path.exists("checkpoints/sft_generator_best.pt") else "checkpoints/jiker_generator.pt"

    parser = argparse.ArgumentParser(description="Trò chuyện cùng bạn gái ảo Jiker")
    parser.add_argument("--show-thinking", action="store_true", help="Hiển thị 8 bước suy nghĩ Coarse-to-Fine")
    parser.add_argument("--mood", type=str, default="caring", choices=["affectionate", "caring", "playful", "comforting", "reasoning", "helpful_code", "teasing"])
    parser.add_argument("--temp", type=float, default=0.4, help="Nhiệt độ lấy mẫu (Temperature, 0.3 - 0.5 khuyến nghị)")
    parser.add_argument("--top-k", type=int, default=20, help="Top-K sampling")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--vocab-path", type=str, default=default_vocab)
    parser.add_argument("--vqvae-ckpt", type=str, default=default_vqvae)
    parser.add_argument("--generator-ckpt", type=str, default=default_gen)
    parser.add_argument("--prompt", type=str, default=None, help="Gửi một câu prompt duy nhất và thoát")
    parser.add_argument("--clear-history", action="store_true", help="Xóa lịch sử hội thoại cũ trong SQLite trước khi bắt đầu")
    parser.add_argument("--no-memory", action="store_true", help="Tắt tính năng nạp lịch sử ký ức SQLite")
    parser.add_argument("--legacy-memory", action="store_true", help="Sử dụng bộ nhớ regex cũ thay cho Semantic Concept Memory")
    parser.add_argument("--no-tools", action="store_true", help="Tắt bộ công cụ suy luận toán học & logic an toàn")
    parser.add_argument("--model-type", type=str, default="dense", choices=["dense", "moe"], help="Kiến trúc generator: dense hoặc moe")
    return parser.parse_args()

def main():
    args = parse_args()

    # Nạp từ vựng và thiết lập cấu hình mạng
    tokenizer = VietnameseBPETokenizer(args.vocab_path if os.path.exists(args.vocab_path) else None)

    levels = [1, 4, 8, 16, 24, 32, 48, 64]
    embed_dim = 128
    hidden_dim = 512
    prefix_length = 64
    target_length = 64
    codebook_size = 1024
    n_layers = 8
    n_heads = 8

    # Tự động đồng bộ kiến trúc nếu có checkpoint
    vqvae_state = None
    if os.path.exists(args.vqvae_ckpt):
        vq_data = torch.load(args.vqvae_ckpt, map_location=args.device, weights_only=False)
        vqvae_state = vq_data.get("model_state_dict", vq_data)
        if "embed_dim" in vq_data:
            embed_dim = vq_data["embed_dim"]
        if "levels" in vq_data:
            levels = vq_data["levels"]
            target_length = levels[-1]
        if "codebook_size" in vq_data:
            codebook_size = vq_data["codebook_size"]
        elif "vq.embeddings.0.weight" in vqvae_state:
            codebook_size = vqvae_state["vq.embeddings.0.weight"].shape[0]

    gen_state = None
    if os.path.exists(args.generator_ckpt):
        gen_data = torch.load(args.generator_ckpt, map_location=args.device, weights_only=False)
        gen_state = gen_data.get("generator_state_dict", gen_data)
        if "hidden_dim" in gen_data:
            hidden_dim = gen_data["hidden_dim"]
            n_heads = max(4, hidden_dim // 64)
        if "prefix_length" in gen_data:
            prefix_length = gen_data["prefix_length"]
        block_indices = {int(k.split(".")[1]) for k in gen_state.keys() if k.startswith("blocks.")}
        if block_indices:
            n_layers = max(block_indices) + 1

    # Khởi tạo mô hình và nạp trọng số checkpoint
    vqvae = MultiscaleVQVAE(
        vocab_size=len(tokenizer),
        target_length=target_length,
        embed_dim=embed_dim,
        levels=levels,
        codebook_size=codebook_size,
    )
    if vqvae_state is not None:
        vqvae.load_state_dict(vqvae_state, strict=False)

    if args.model_type == "moe":
        from jiker.model.moe_generator import MoENextConceptTransformer
        generator = MoENextConceptTransformer(
            vqvae=vqvae,
            n_layers=n_layers,
            n_heads=n_heads,
            hidden_dim=hidden_dim,
            prefix_length=prefix_length,
        )
    else:
        generator = JikerNextConceptTransformer(
            vqvae=vqvae,
            n_layers=n_layers,
            n_heads=n_heads,
            hidden_dim=hidden_dim,
            prefix_length=prefix_length,
        )
    if gen_state is not None:
        generator.load_state_dict(gen_state, strict=False)

    memory = None
    if not args.no_memory:
        db_path = "data/jiker_memory.db"
        if args.clear_history and os.path.exists(db_path):
            os.remove(db_path)
        if args.legacy_memory:
            from jiker.model.memory import JikerMemoryStore
            memory = JikerMemoryStore(db_path=db_path)
        else:
            from jiker.model.concept_memory import SemanticConceptMemory
            memory = SemanticConceptMemory(db_path=db_path)

    engine = JikerChatEngine(
        tokenizer,
        vqvae,
        generator,
        memory_store=memory,
        enable_tools=(not args.no_tools),
        device=args.device
    )

    mem_status = "TẮT"
    if memory:
        mem_status = "CŨ (Regex)" if args.legacy_memory else "NGỮ NGHĨA (Semantic)"

    print("Jiker - Bạn gái ảo trong tầm tay (Next-Concept Modeling)")
    print(f"Thiết bị: {args.device} | Kiến trúc: {args.model_type.upper()} | Tâm trạng: {args.mood} | Chế độ nghĩ: {'BẬT' if args.show_thinking else 'TẮT'} | Công cụ: {'BẬT' if not args.no_tools else 'TẮT'} | Ký ức: {mem_status}")

    if args.prompt:
        print(f"\nBạn: {args.prompt}")
        reply = engine.chat(
            user_message=args.prompt,
            mood=args.mood,
            temperature=args.temp,
            top_k=args.top_k,
            show_thinking=args.show_thinking,
        )
        print(f"Jiker: {reply}")
        return

    print("Nhập 'exit' hoặc 'quit' để kết thúc trò chuyện.")

    while True:
        try:
            user_input = input("\nBạn: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit"):
                print("\nJiker: Tạm biệt anh yêu nha, nhớ nhắn cho em sớm đó! Moazzz 💕")
                break

            reply = engine.chat(
                user_message=user_input,
                mood=args.mood,
                temperature=args.temp,
                top_k=args.top_k,
                show_thinking=args.show_thinking,
            )
            print(f"Jiker: {reply}")

        except KeyboardInterrupt:
            print("\nJiker: Bye bye anh!")
            break

if __name__ == "__main__":
    main()
