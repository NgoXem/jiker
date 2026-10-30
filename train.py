"""
Entrypoint Huấn luyện Jiker (Stage 1 VQ-VAE hoặc Stage 2 Generator):
Cách dùng:
  python train.py --stage vqvae --epochs 5
  python train.py --stage generator --epochs 5
  python train.py --stage vqvae --config configs/vqvae.yaml

Cập nhật: mọi tham số kiến trúc (levels, embed_dim, codebook_size, hidden_dim...)
được đọc từ file cấu hình YAML trong `configs/`, thay vì hardcode lệch nhau
giữa các entrypoint như bản gốc (train.py dùng embed_dim=128 trong khi
configs/vqvae.yaml ghi 256). Có thể ghi đè bằng flag dòng lệnh.
"""

import argparse
import os
import torch
from torch.utils.data import DataLoader

import yaml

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
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (mặc định lấy từ config)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data-path", type=str, default="data/raw/dialogue_sample.jsonl")
    parser.add_argument("--vocab-path", type=str, default="data/processed/bpe_vocab.json")
    parser.add_argument("--vqvae-ckpt", type=str, default="checkpoints/tokenizer_vqvae.pt")
    parser.add_argument("--generator-ckpt", type=str, default="checkpoints/jiker_generator.pt")
    parser.add_argument("--vqvae-config", type=str, default="configs/vqvae.yaml")
    parser.add_argument("--generator-config", type=str, default="configs/generator.yaml")
    return parser.parse_args()


def load_yaml(path: str) -> dict:
    if not os.path.exists(path):
        print(f"[Cảnh báo] Không tìm thấy {path}, dùng giá trị mặc định.")
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main():
    args = parse_args()
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    vqvae_cfg = load_yaml(args.vqvae_config).get("vqvae", {})
    gen_cfg = load_yaml(args.generator_config).get("model", {})

    # Tham số kiến trúc: config file là nguồn chân lý, CLI chỉ ghi đè huấn luyện
    levels = vqvae_cfg.get("levels", [1, 4, 8, 16, 24, 32, 48, 64])
    embed_dim = vqvae_cfg.get("embed_dim", 256)
    codebook_size = vqvae_cfg.get("codebook_size", 2048)
    target_length = vqvae_cfg.get("target_length", 64)
    hidden_dim = gen_cfg.get("hidden_dim", 512)
    prefix_length = gen_cfg.get("prefix_length", 128)
    gen_layers = gen_cfg.get("n_layers", 8)
    gen_heads = gen_cfg.get("n_heads", 8)
    corruption_start = load_yaml(args.generator_config).get("training", {}).get("corruption_start", 0.25)
    corruption_end = load_yaml(args.generator_config).get("training", {}).get("corruption_end", 0.05)

    lr = args.lr if args.lr is not None else 3e-4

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
            "Ngày xửa ngày xưa có một cậu bé rất thích chơi bóng.",
        ]
        tokenizer.train_from_texts(sample_texts, target_vocab_size=1024)
        tokenizer.save(args.vocab_path)
        print(f"[BPE] Đã huấn luyện từ vựng byte-level: {len(tokenizer)} tokens")
    else:
        tokenizer.load(args.vocab_path)
        print(f"[BPE] Đã nạp từ vựng: {len(tokenizer)} tokens")

    # Điều hướng luồng huấn luyện theo từng giai đoạn
    if args.stage == "vqvae":
        print(f"\n[GIAI ĐOẠN 1] Khởi tạo huấn luyện VQ-VAE Tokenizer...")
        print(f"  levels={levels} | embed_dim={embed_dim} | codebook={codebook_size} | L={target_length}")
        vqvae = MultiscaleVQVAE(
            vocab_size=len(tokenizer),
            target_length=target_length,
            embed_dim=embed_dim,
            levels=levels,
            codebook_size=codebook_size,
            nested_dropout=vqvae_cfg.get("nested_dropout", 0.5),
            ema_decay=vqvae_cfg.get("ema_decay", 0.99),
        )

        # Dữ liệu: dùng trường "jiker" trong dialogue jsonl cho Stage 1
        # (fallback về văn bản mẫu nếu thiếu file dữ liệu)
        if os.path.exists(args.data_path):
            import json
            with open(args.data_path, "r", encoding="utf-8") as f:
                dialogues = [json.loads(l) for l in f if l.strip()]
            raw_texts = [d["jiker"] for d in dialogues if d.get("jiker")]
            raw_texts += [d["user"] for d in dialogues if d.get("user")]
        else:
            raw_texts = [
                "Thương anh quá à, mau tắm nước ấm rồi nghỉ ngơi nha!",
                "Em đang ngồi đếm từng phút chờ anh nhắn tin nè 💕",
                "Đừng lo lắng, em luôn ở đây cổ vũ người yêu của em!",
                "def factorial(n): return 1 if n <= 1 else n * factorial(n - 1)",
                "Hôm nay trời đẹp ghê, ước gì được đi dạo với anh yêu.",
            ]

        dataset = VQVAETrainingDataset(raw_texts, tokenizer, target_length=target_length)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

        train_stage1_vqvae(
            vqvae,
            tokenizer,
            loader,
            num_epochs=args.epochs,
            lr=lr,
            device=args.device,
            checkpoint_out=args.vqvae_ckpt,
        )

    elif args.stage == "generator":
        print(f"\n[GIAI ĐOẠN 2] Khởi tạo huấn luyện Jiker Generator...")
        print(f"  levels={levels} | hidden_dim={hidden_dim} | prefix={prefix_length}")
        vqvae = MultiscaleVQVAE(
            vocab_size=len(tokenizer),
            target_length=target_length,
            embed_dim=embed_dim,
            levels=levels,
            codebook_size=codebook_size,
        )

        # Load trọng số VQ-VAE nếu có
        if os.path.exists(args.vqvae_ckpt):
            ckpt = torch.load(args.vqvae_ckpt, map_location=args.device, weights_only=False)
            vqvae.load_state_dict(ckpt["model_state_dict"])
            print(f"Đã load checkpoint VQ-VAE từ: {args.vqvae_ckpt}")
        else:
            raise SystemExit(
                f"Không tìm thấy checkpoint VQ-VAE tại {args.vqvae_ckpt} - "
                "hãy train Stage 1 trước (python train.py --stage vqvae)"
            )

        generator = JikerNextConceptTransformer(
            vqvae=vqvae,
            n_layers=gen_layers,
            n_heads=gen_heads,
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
            lr=lr,
            device=args.device,
            corruption_start=corruption_start,
            corruption_end=corruption_end,
            checkpoint_out=args.generator_ckpt,
        )


if __name__ == "__main__":
    main()
