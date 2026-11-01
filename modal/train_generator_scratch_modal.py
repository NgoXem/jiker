"""
Huấn luyện Generator Stage 2 Mới 100% (From Scratch) trên Modal 16-CPU:
- 100% Random initialization (KHÔNG load generator checkpoint cũ).
- Đóng băng VQ-VAE tokenizer mới (checkpoints_v2/tokenizer_best.pt).
- Dữ liệu: 73.800+ mẫu scratch_mega_corpus_part1.jsonl (Code + Alpaca + Math + Empathy).
- Conditioning Corruptor (Stanford NCM).
- Lưu checkpoint tại /vol/checkpoints/generator_v2_best.pt và đồng bộ về máy.
"""

import os
import sys
import time
import modal

app = modal.App("jiker-generator-scratch-train")
volume = modal.Volume.from_name("jiker-data-volume", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "numpy",
        "regex",
    )
    .add_local_python_source("jiker")
    .add_local_file("scripts/train_generator_scratch.py", remote_path="/root/train_generator_scratch.py")
    .add_local_file("checkpoints_v2/vocab.json", remote_path="/root/vocab.json")
    .add_local_file("checkpoints_v2/tokenizer_best.pt", remote_path="/root/tokenizer_best.pt")
    .add_local_file("data/processed/scratch_mega_corpus_part1.jsonl", remote_path="/root/scratch_mega_corpus_part1.jsonl")
    .add_local_file("data/processed/scratch_mega_corpus_part2.jsonl", remote_path="/root/scratch_mega_corpus_part2.jsonl")
)


@app.function(
    image=image,
    cpu=32,
    volumes={"/vol": volume},
    timeout=3600,
)
def train_generator_on_modal_cpu(steps: int = 1000, batch_size: int = 24, lr: float = 1.8e-4, model_type: str = "dense"):
    import sys
    sys.path.insert(0, "/root")
    from train_generator_scratch import run_generator_training
    import torch

    torch.set_num_threads(32)
    volume.reload()
    print("=" * 70)
    print("KHỞI ĐỘNG HUẤN LUYỆN GENERATOR STAGE 2 MỚI (FROM SCRATCH) TRÊN MODAL 32-CPU (48 CORES)")
    print(f"Số luồng CPU: {torch.get_num_threads()} | PyTorch: {torch.__version__} | Kiến trúc: {model_type.upper()}")
    print("=" * 70)

    out_ckpt = "/vol/checkpoints/generator_v2_best.pt"
    os.makedirs("/vol/checkpoints", exist_ok=True)

    vqvae_path = "/vol/checkpoints/tokenizer_v2_best.pt" if os.path.exists("/vol/checkpoints/tokenizer_v2_best.pt") else "/root/tokenizer_best.pt"
    print(f"Sử dụng VQ-VAE checkpoint: {vqvae_path}")

    best_loss = run_generator_training(
        dataset_path="/root/scratch_mega_corpus_part1.jsonl",
        vocab_path="/root/vocab.json",
        vqvae_ckpt=vqvae_path,
        out_ckpt=out_ckpt,
        model_type=model_type,
        total_steps=steps,
        batch_size=batch_size,
        accum_steps=2,
        lr_peak=lr,
        lr_min=2.0e-5,
        val_every=25,
        device_str="cpu",
        on_best_save=volume.commit,
    )

    volume.commit()
    print(f"Volume committed! Checkpoint đã lưu an toàn tại: {out_ckpt}")

    with open(out_ckpt, "rb") as f:
        ckpt_bytes = f.read()

    return best_loss, ckpt_bytes


@app.local_entrypoint()
def main(steps: int = 1000, model_type: str = "dense"):
    print(f"Đang gửi job huấn luyện Generator Stage 2 Mới ({steps} steps, {model_type}) lên Modal 32-CPU (48 Cores)...")
    best_loss, ckpt_bytes = train_generator_on_modal_cpu.remote(steps=steps, model_type=model_type)

    os.makedirs("checkpoints_v2", exist_ok=True)
    local_out = "checkpoints_v2/generator_best.pt"
    with open(local_out, "wb") as f:
        f.write(ckpt_bytes)
    print(f"\n>>> ĐÃ TẢI THÀNH CÔNG CHECKPOINT GENERATOR MỚI VỀ MÁY CỤC BỘ: {local_out} <<<")
    print(f">>> Best Validation Loss: {best_loss:.4f} <<<")
