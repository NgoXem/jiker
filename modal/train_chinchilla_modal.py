"""
Modal Cloud Runner (16 High-Performance CPU Cores):
Huấn luyện Master SFT Đa miền Cân bằng 1:1:1 (9.000 mẫu) trên Modal Cloud 16-CPU.
- Cân bằng hoàn hảo: 3.000 Code + 3.000 Math/Logic + 3.000 Empathy Dialogue.
- 16 luồng CPU Xeon/EPYC tốc độ cao.
- Lưu trữ checkpoint tối ưu vào Modal Volume và tải trực tiếp về máy cục bộ.
"""

import os
import modal

app = modal.App("jiker-balanced-sft")
volume = modal.Volume.from_name("jiker-storage", create_if_missing=True)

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
    .add_local_file("data/processed/balanced_master_dataset.jsonl", remote_path="/root/balanced_master_dataset.jsonl")
)


@app.function(
    image=image,
    cpu=16,
    timeout=3600,
    volumes={"/vol": volume},
)
def train_on_modal_cpu(steps: int = 250, batch_size: int = 8, lr: float = 1.0e-4):
    import sys
    sys.path.insert(0, "/root")
    from train_master_sft import run_training
    import torch

    torch.set_num_threads(16)
    print("=" * 65)
    print("KHỞI ĐỘNG HUẤN LUYỆN BALANCED SFT TRÊN MODAL 16-CPU")
    print(f"Số luồng CPU: {torch.get_num_threads()} | PyTorch: {torch.__version__}")
    print("=" * 65)

    out_ckpt = "/vol/checkpoints/sft_generator_balanced_best.pt"
    os.makedirs("/vol/checkpoints", exist_ok=True)

    best_loss = run_training(
        dataset_path="/root/balanced_master_dataset.jsonl",
        vocab_path="/root/vocab.json",
        vqvae_ckpt="/root/tokenizer_best.pt",
        gen_ckpt="/root/sft_generator_best.pt",
        out_ckpt=out_ckpt,
        total_steps=steps,
        batch_size=batch_size,
        accum_steps=2,
        lr_peak=lr,
        lr_min=1.5e-5,
        val_every=25,
        device_str="cpu",
    )

    volume.commit()
    print(f"Volume committed! Checkpoint đã lưu an toàn tại: {out_ckpt}")

    with open(out_ckpt, "rb") as f:
        ckpt_bytes = f.read()

    return best_loss, ckpt_bytes


@app.local_entrypoint()
def main(steps: int = 250):
    print(f"Đang gửi job huấn luyện Balanced Master SFT ({steps} steps) lên Modal 16-CPU...")
    best_loss, ckpt_bytes = train_on_modal_cpu.remote(steps=steps)

    local_out = "checkpoints/sft_generator_best.pt"
    with open(local_out, "wb") as f:
        f.write(ckpt_bytes)
    print(f"\n>>> ĐÃ TẢI THÀNH CÔNG CHECKPOINT VỀ MÁY CỤC BỘ: {local_out} <<<")
    print(f">>> Best Validation Loss đạt được: {best_loss:.4f} <<<")
