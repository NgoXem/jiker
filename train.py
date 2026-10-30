"""
Entrypoint Huấn luyện Jiker (Stage 1 VQ-VAE hoặc Stage 2 Generator):
Cách dùng:
  python train.py --stage vqvae --epochs 5
  python train.py --stage generator --epochs 5
"""

import argparse
import os
import torch
from torch.utils.data import DataLoader

from jiker.tokenizer.bpe import VietnameseBPETokenizer
from jiker.tokenizer.vqvae import MultiscaleVQVAE
from jiker.model.generator import JikerNextConceptTransformer
from jiker.dataset import VQVAETrainingDataset, JikerDialogueDataset
from jiker.engine.trainer_vqvae import train_stage1_vqvae
from jiker.engine.trainer_generator import train_stage2_generator

def parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình Jiker")
    parser.add_argument("--stage", choices=["vqvae", "generator"], default="vqvae", help="Giai đoạn huấn luyện")
    parser.add_argument("--epochs", type=int, default=5, help="Số epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data-path", type=str, default="data/raw/dialogue_sample.jsonl")
    parser.add_argument("--vocab-path", type=str, default="data/processed/bpe_vocab.json")
    parser.add_argument("--vqvae-ckpt", type=str, default="checkpoints/tokenizer_vqvae.pt")
    parser.add_argument("--generator-ckpt", type=str, default="checkpoints/jiker_generator.pt")
    return parser.parse_args()

def main():
    args = parse_args()
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    # Khởi tạo bảng từ vựng
    tokenizer = VietnameseBPETokenizer()
    
    # Huấn luyện từ vựng nếu chưa có
    if not os.path.exists(args.vocab_path):
        sample_texts = [
            "Thương anh quá à! Mau nghỉ ngơi nha ❤️",
            "Hôm nay công việc ở công ty mệt lắm hả anh?",
            "def solve(): return 42 # code python nè",
            "Em yêu anh nhiều lắm á hihi 💕",
            "1 + 1 = 2 dễ ợt luôn nè",
        ]
        tokenizer.train_from_texts(sample_texts, target_vocab_size=1024)
        tokenizer.save(args.vocab_path)
    else:
        tokenizer.load(args.vocab_path)

    levels = [1, 4, 8, 16, 24, 32, 48, 64]
    embed_dim = 128
    hidden_dim = 256
    prefix_length = 64
    target_length = 64

    # Điều hướng luồng huấn luyện theo từng giai đoạn
    if args.stage == "vqvae":
        print(f"\n[GIAI ĐOẠN 1] Khởi tạo huấn luyện VQ-VAE Tokenizer...")
        vqvae = MultiscaleVQVAE(
            vocab_size=len(tokenizer),
            target_length=target_length,
            embed_dim=embed_dim,
            levels=levels,
            codebook_size=512,
        )

        # Tạo dataset mẫu
        raw_texts = [
            "Thương anh quá à, mau tắm nước ấm rồi nghỉ ngơi nha!",
            "Em đang ngồi đếm từng phút chờ anh nhắn tin nè 💕",
            "Đừng lo lắng, em luôn ở đây cổ vũ người yêu của em!",
            "def factorial(n): return 1 if n <= 1 else n * factorial(n - 1)",
            "Hôm nay trời đẹp ghê, ước gì được đi dạo với anh yêu.",
        ] * 16

        dataset = VQVAETrainingDataset(raw_texts, tokenizer, target_length=target_length)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

        train_stage1_vqvae(
            vqvae,
            tokenizer,
            loader,
            num_epochs=args.epochs,
            lr=args.lr,
            device=args.device,
            checkpoint_out=args.vqvae_ckpt,
        )

    elif args.stage == "generator":
        print(f"\n[GIAI ĐOẠN 2] Khởi tạo huấn luyện Jiker Generator...")
        vqvae = MultiscaleVQVAE(
            vocab_size=len(tokenizer),
            target_length=target_length,
            embed_dim=embed_dim,
            levels=levels,
            codebook_size=512,
        )

        # Load trọng số VQ-VAE nếu có
        if os.path.exists(args.vqvae_ckpt):
            ckpt = torch.load(args.vqvae_ckpt, map_location=args.device)
            vqvae.load_state_dict(ckpt["model_state_dict"])
            print(f"Đã load checkpoint VQ-VAE từ: {args.vqvae_ckpt}")

        generator = JikerNextConceptTransformer(
            vqvae=vqvae,
            n_layers=4,
            n_heads=4,
            hidden_dim=hidden_dim,
            prefix_length=prefix_length,
        )

        dataset = JikerDialogueDataset(
            args.data_path,
            tokenizer,
            prefix_length=prefix_length,
            target_length=target_length,
        )
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

        train_stage2_generator(
            generator,
            vqvae,
            loader,
            num_epochs=args.epochs,
            lr=args.lr,
            device=args.device,
            checkpoint_out=args.generator_ckpt,
        )

if __name__ == "__main__":
    main()
