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
    parser = argparse.ArgumentParser(description="Trò chuyện cùng bạn gái ảo Jiker")
    parser.add_argument("--show-thinking", action="store_true", help="Hiển thị 8 bước suy nghĩ Coarse-to-Fine")
    parser.add_argument("--mood", type=str, default="affectionate", choices=["affectionate", "caring", "playful", "comforting", "reasoning"])
    parser.add_argument("--temp", type=float, default=0.8, help="Nhiệt độ lấy mẫu (Temperature)")
    parser.add_argument("--top-k", type=int, default=20, help="Top-K sampling")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--vocab-path", type=str, default="data/processed/bpe_vocab.json")
    parser.add_argument("--vqvae-ckpt", type=str, default="checkpoints/tokenizer_vqvae.pt")
    parser.add_argument("--generator-ckpt", type=str, default="checkpoints/jiker_generator.pt")
    return parser.parse_args()

def main():
    args = parse_args()

    # Nạp từ vựng và thiết lập cấu hình mạng
    tokenizer = VietnameseBPETokenizer(args.vocab_path if os.path.exists(args.vocab_path) else None)

    levels = [1, 4, 8, 16, 24, 32, 48, 64]
    embed_dim = 128
    hidden_dim = 256
    prefix_length = 64
    target_length = 64

    # Khởi tạo mô hình và tải trọng số checkpoint
    vqvae = MultiscaleVQVAE(
        vocab_size=len(tokenizer),
        target_length=target_length,
        embed_dim=embed_dim,
        levels=levels,
        codebook_size=512,
    )
    if os.path.exists(args.vqvae_ckpt):
        ckpt = torch.load(args.vqvae_ckpt, map_location=args.device)
        vqvae.load_state_dict(ckpt["model_state_dict"])

    generator = JikerNextConceptTransformer(
        vqvae=vqvae,
        n_layers=4,
        n_heads=4,
        hidden_dim=hidden_dim,
        prefix_length=prefix_length,
    )
    if os.path.exists(args.generator_ckpt):
        ckpt = torch.load(args.generator_ckpt, map_location=args.device)
        generator.load_state_dict(ckpt["generator_state_dict"])

    from jiker.model.memory import JikerMemoryStore
    memory = JikerMemoryStore(db_path="data/jiker_memory.db")

    engine = JikerChatEngine(tokenizer, vqvae, generator, memory_store=memory, device=args.device)

    print("Jiker - Bạn gái ảo trong tầm tay (Next-Concept Modeling)")
    print(f"Thiết bị: {args.device} | Tâm trạng: {args.mood} | Chế độ nghĩ: {'BẬT' if args.show_thinking else 'TẮT'} | Ký ức: BẬT")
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
