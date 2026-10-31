"""
Modal GPU Runner cho Jiker Master SFT:
Chạy huấn luyện trên GPU đám mây (T4/L4), lưu checkpoint hội tụ sâu vào Modal Volume
và tải checkpoint tốt nhất về máy cục bộ.
"""

import os
import modal

app = modal.App("jiker-master-sft")
volume = modal.Volume.from_name("jiker-storage", create_if_missing=True)

# Image chứa đầy đủ dependencies và mã nguồn
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "numpy",
        "transformers",
    )
    .add_local_python_source("jiker")
    .add_local_file("scripts/train_master_sft.py", remote_path="/root/train_master_sft.py")
    .add_local_file("checkpoints/vocab.json", remote_path="/root/vocab.json")
    .add_local_file("checkpoints/tokenizer_best.pt", remote_path="/root/tokenizer_best.pt")
    .add_local_file("checkpoints/sft_generator_best.pt", remote_path="/root/sft_generator_best.pt")
    .add_local_file("data/processed/jiker_master_dataset.jsonl", remote_path="/root/jiker_master_dataset.jsonl")
)


@app.function(
    image=image,
    gpu="T4",
    timeout=1800,
    volumes={"/vol": volume},
)
def train_on_gpu(steps: int = 1200, batch_size: int = 16, lr: float = 1.5e-4):
    import sys
    sys.path.insert(0, "/root")
    from train_master_sft import run_training
    import torch

    print(f"=== KHỞI ĐỘNG HUẤN LUYỆN TRÊN MODAL GPU ===")
    print(f"CUDA: {torch.cuda.is_available()} | GPU: {torch.cuda.get_device_name(0)}")

    out_ckpt = "/vol/checkpoints/sft_generator_master_best.pt"
    os.makedirs("/vol/checkpoints", exist_ok=True)

    best_loss = run_training(
        dataset_path="/root/jiker_master_dataset.jsonl",
        vocab_path="/root/vocab.json",
        vqvae_ckpt="/root/tokenizer_best.pt",
        gen_ckpt="/root/sft_generator_best.pt",
        out_ckpt=out_ckpt,
        total_steps=steps,
        batch_size=batch_size,
        accum_steps=2,
        lr_peak=lr,
        lr_min=1e-5,
        val_every=50,
        device_str="cuda",
    )

    volume.commit()
    print(f"Volume committed! Checkpoint đã lưu an toàn tại: {out_ckpt}")

    # Đọc bytes checkpoint để trả về client cục bộ
    with open(out_ckpt, "rb") as f:
        ckpt_bytes = f.read()

    return best_loss, ckpt_bytes


@app.local_entrypoint()
def main(steps: int = 1000):
    print("Đang gửi job huấn luyện Master SFT lên Modal GPU...")
    best_loss, ckpt_bytes = train_on_gpu.remote(steps=steps)
    
    local_out = "checkpoints/sft_generator_best.pt"
    with open(local_out, "wb") as f:
        f.write(ckpt_bytes)
    print(f"\n>>> ĐÃ TẢI THÀNH CÔNG CHECKPOINT VỀ MÁY CỤC BỘ: {local_out} <<<")
    print(f">>> Best Validation Loss đạt được: {best_loss:.4f} <<<")
