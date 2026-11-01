"""
Huấn luyện Generator Stage 2 Tốc Độ Cao trên Modal GPU (T4 / A10G):
- Tận dụng CUDA Tensor Cores và Mixed Precision (fp16/bf16).
- Dữ liệu toàn vẹn: 147.645 mẫu (part 1 + part 2).
- Conditioning Corruptor (Stanford NCM) chống học vẹt (Anti-memorization).
- Lưu checkpoint tại /vol/checkpoints/generator_v2_best.pt.
"""

import os
import sys
import time
import modal

app = modal.App("jiker-generator-gpu-train")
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
    gpu="T4",
    volumes={"/vol": volume},
    timeout=3600,
)
def train_generator_on_modal_gpu(steps: int = 2000, batch_size: int = 32, lr: float = 2.5e-4, model_type: str = "dense"):
    import sys
    sys.path.insert(0, "/root")
    from train_generator_scratch import run_generator_training
    import torch

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    volume.reload()
    print("=" * 70)
    print("KHỞI ĐỘNG HUẤN LUYỆN GENERATOR STAGE 2 TRÊN MODAL GPU")
    print(f"Thiết bị: {gpu_name} ({device_str}) | PyTorch: {torch.__version__} | Kiến trúc: {model_type.upper()}")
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
        val_every=50,
        device_str=device_str,
        on_best_save=volume.commit,
    )

    volume.commit()
    print(f"Volume committed! Checkpoint đã lưu an toàn tại: {out_ckpt}")

    with open(out_ckpt, "rb") as f:
        ckpt_bytes = f.read()

    return best_loss, ckpt_bytes


@app.local_entrypoint()
def main(steps: int = 2000, model_type: str = "dense"):
    print(f"Đang gửi job huấn luyện Generator Stage 2 lên Modal GPU ({steps} steps, {model_type})...")
    best_loss, ckpt_bytes = train_generator_on_modal_gpu.remote(steps=steps, model_type=model_type)

    os.makedirs("checkpoints_v2", exist_ok=True)
    local_out = "checkpoints_v2/generator_best.pt"
    with open(local_out, "wb") as f:
        f.write(ckpt_bytes)
    print(f"\n>>> ĐÃ TẢI THÀNH CÔNG CHECKPOINT GENERATOR MỚI VỀ MÁY CỤC BỘ: {local_out} <<<")
    print(f">>> Best Validation Loss: {best_loss:.4f} <<<")
