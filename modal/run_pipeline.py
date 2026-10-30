"""
Pipeline huấn luyện và đóng gói tự động trên hạ tầng đám mây Modal:
- Quản lý ngân sách tự động, checkpointing vào Modal Volume.
- Huấn luyện VQ-VAE (Stage 1) -> Generator (Stage 2) -> Lượng tử hóa INT8.
- Đóng dấu phát hành phiên bản: jiker-3h1-<params>-30.10.2026.
"""

import os
import json
import sys
import modal

try:
    from .common import app, volume, jiker_image
except (ImportError, ValueError):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from common import app, volume, jiker_image

DATA_DIR = "/vol/data"
CKPT_DIR = "/vol/checkpoints"
RELEASE_DIR = "/vol/releases"

@app.function(
    image=jiker_image,
    volumes={"/vol": volume},
    timeout=1800,
)
def prepare_data():
    """Tải và chuẩn hóa tập dữ liệu hội thoại tiếng Việt vào Modal Volume."""
    os.makedirs(DATA_DIR, exist_ok=True)
    out_file = os.path.join(DATA_DIR, "dialogue.jsonl")
    vocab_file = os.path.join(DATA_DIR, "bpe_vocab.json")

    print(f"[Data Preparation] Bắt đầu chuẩn bị dữ liệu tại: {out_file}")

    # Đọc dữ liệu mẫu có sẵn hoặc tải từ HuggingFace
    dialogues = []
    try:
        from datasets import load_dataset
        print("[Data Preparation] Đang tải tập dữ liệu hoanghai2110/vietnamese-dataset...")
        ds = load_dataset("hoanghai2110/vietnamese-dataset", split="train[:50000]")
        for row in ds:
            text = row.get("text", "")
            if text and len(text) > 10:
                parts = text.split("\n", 1)
                user_part = parts[0][:150]
                jiker_part = parts[1][:200] if len(parts) > 1 else "Dạ em nghe nè anh ơi!"
                dialogues.append({"user": user_part, "jiker": jiker_part, "mood": "caring"})
    except Exception as e:
        print(f"[Data Preparation] Lỗi kết nối tải dataset, sử dụng dữ liệu hội thoại mẫu: {e}")

    # Bổ sung dữ liệu hội thoại bạn gái và bài toán tư duy
    local_sample_path = "/root/data/raw/dialogue_full.jsonl" if os.path.exists("/root/data/raw/dialogue_full.jsonl") else "data/raw/dialogue_full.jsonl"
    if not os.path.exists(local_sample_path):
        local_sample_path = "/root/data/raw/dialogue_sample.jsonl" if os.path.exists("/root/data/raw/dialogue_sample.jsonl") else "data/raw/dialogue_sample.jsonl"
    if os.path.exists(local_sample_path):
        with open(local_sample_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    dialogues.append(json.loads(line))

    # Ghi dữ liệu ra Volume
    with open(out_file, "w", encoding="utf-8") as f:
        for item in dialogues:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"[Data Preparation] Đã ghi {len(dialogues)} mẫu đối thoại ra: {out_file}")

    # Huấn luyện Tokenizer BPE
    from jiker.tokenizer.bpe import VietnameseBPETokenizer
    tok = VietnameseBPETokenizer()
    corpus = [d["user"] + " " + d["jiker"] for d in dialogues[:10000]]
    tok.train_from_texts(corpus, target_vocab_size=4096)
    tok.save(vocab_file)
    print(f"[Data Preparation] Bảng từ vựng đã được lưu tại: {vocab_file}")

    volume.commit()
    return len(dialogues)


@app.function(
    image=jiker_image,
    gpu="L4",
    volumes={"/vol": volume},
    timeout=3600, # Giới hạn cứng 1 giờ ($0.80) để bảo toàn ngân sách tháng
)
def train_vqvae(epochs: int = 5, batch_size: int = 64, lr: float = 3e-4):
    """Huấn luyện Stage 1: Multiscale VQ-VAE Tokenizer trên GPU L4."""
    import torch
    from torch.utils.data import DataLoader
    from jiker.tokenizer.bpe import VietnameseBPETokenizer
    from jiker.tokenizer.vqvae import MultiscaleVQVAE
    from jiker.dataset import VQVAETrainingDataset
    from jiker.engine.trainer_vqvae import train_stage1_vqvae

    os.makedirs(CKPT_DIR, exist_ok=True)
    vocab_file = os.path.join(DATA_DIR, "bpe_vocab.json")
    data_file = os.path.join(DATA_DIR, "dialogue.jsonl")
    ckpt_out = os.path.join(CKPT_DIR, "tokenizer_vqvae.pt")

    tok = VietnameseBPETokenizer(vocab_file)
    texts = []
    with open(data_file, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            texts.append(item["jiker"])

    levels = [1, 4, 8, 16, 24, 32, 48, 64]
    embed_dim = 256
    target_len = 64

    model = MultiscaleVQVAE(
        vocab_size=len(tok),
        target_length=target_len,
        embed_dim=embed_dim,
        levels=levels,
        codebook_size=2048,
    )

    dataset = VQVAETrainingDataset(texts, tok, target_length=target_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=2)

    trained_model = train_stage1_vqvae(
        model,
        tok,
        loader,
        num_epochs=epochs,
        lr=lr,
        device="cuda",
        checkpoint_out=ckpt_out,
    )

    volume.commit()
    print(f"[Stage 1] Checkpoint VQ-VAE đã lưu vào Volume: {ckpt_out}")
    return ckpt_out


@app.function(
    image=jiker_image,
    gpu="L4",
    volumes={"/vol": volume},
    timeout=7200, # Giới hạn cứng 2 giờ ($1.60) cho mỗi lần chạy thử nghiệm
)
def train_generator(epochs: int = 8, batch_size: int = 64, lr: float = 3e-4):
    """Huấn luyện Stage 2: Jiker NextConceptTransformer Generator trên GPU L4."""
    import torch
    from torch.utils.data import DataLoader
    from jiker.tokenizer.bpe import VietnameseBPETokenizer
    from jiker.tokenizer.vqvae import MultiscaleVQVAE
    from jiker.model.generator import JikerNextConceptTransformer
    from jiker.dataset import JikerDialogueDataset
    from jiker.engine.trainer_generator import train_stage2_generator

    vocab_file = os.path.join(DATA_DIR, "bpe_vocab.json")
    data_file = os.path.join(DATA_DIR, "dialogue.jsonl")
    vqvae_ckpt = os.path.join(CKPT_DIR, "tokenizer_vqvae.pt")
    ckpt_out = os.path.join(CKPT_DIR, "jiker_generator.pt")

    tok = VietnameseBPETokenizer(vocab_file)
    levels = [1, 4, 8, 16, 24, 32, 48, 64]
    embed_dim = 256
    hidden_dim = 512
    prefix_length = 128
    target_length = 64

    # Nạp VQ-VAE từ Stage 1
    vqvae = MultiscaleVQVAE(
        vocab_size=len(tok),
        target_length=target_length,
        embed_dim=embed_dim,
        levels=levels,
        codebook_size=2048,
    )
    ckpt = torch.load(vqvae_ckpt, map_location="cuda")
    vqvae.load_state_dict(ckpt["model_state_dict"])

    # Khởi tạo Generator (6 layers, 8 heads, hidden_dim 512)
    generator = JikerNextConceptTransformer(
        vqvae=vqvae,
        n_layers=6,
        n_heads=8,
        hidden_dim=hidden_dim,
        prefix_length=prefix_length,
    )

    dataset = JikerDialogueDataset(data_file, tok, prefix_length=prefix_length, target_length=target_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=2)

    trained_gen = train_stage2_generator(
        generator,
        vqvae,
        loader,
        num_epochs=epochs,
        lr=lr,
        device="cuda",
        checkpoint_out=ckpt_out,
    )

    volume.commit()
    print(f"[Stage 2] Checkpoint Generator đã lưu vào Volume: {ckpt_out}")
    return ckpt_out


@app.function(
    image=jiker_image,
    volumes={"/vol": volume},
    timeout=600,
)
def export_and_tag_release():
    """Lượng tử hóa INT8, xuất ONNX và đánh dấu phiên bản phát hành."""
    import torch
    from jiker.tokenizer.bpe import VietnameseBPETokenizer
    from jiker.tokenizer.vqvae import MultiscaleVQVAE
    from jiker.model.generator import JikerNextConceptTransformer
    from jiker.deploy.quantize import quantize_model_weights
    from jiker.deploy.export_onnx import export_to_onnx

    os.makedirs(RELEASE_DIR, exist_ok=True)
    vocab_file = os.path.join(DATA_DIR, "bpe_vocab.json")
    vqvae_ckpt = os.path.join(CKPT_DIR, "tokenizer_vqvae.pt")
    gen_ckpt = os.path.join(CKPT_DIR, "jiker_generator.pt")

    tok = VietnameseBPETokenizer(vocab_file)
    levels = [1, 4, 8, 16, 24, 32, 48, 64]
    embed_dim = 256
    hidden_dim = 512
    prefix_length = 128
    target_length = 64

    vqvae = MultiscaleVQVAE(
        vocab_size=len(tok),
        target_length=target_length,
        embed_dim=embed_dim,
        levels=levels,
        codebook_size=2048,
    )
    if os.path.exists(vqvae_ckpt):
        ckpt = torch.load(vqvae_ckpt, map_location="cpu")
        vqvae.load_state_dict(ckpt["model_state_dict"])

    generator = JikerNextConceptTransformer(
        vqvae=vqvae,
        n_layers=6,
        n_heads=8,
        hidden_dim=hidden_dim,
        prefix_length=prefix_length,
    )
    if os.path.exists(gen_ckpt):
        ckpt = torch.load(gen_ckpt, map_location="cpu")
        generator.load_state_dict(ckpt["generator_state_dict"])

    # Tính toán chính xác tổng số tham số
    total_params = sum(p.numel() for p in generator.parameters()) + sum(p.numel() for p in vqvae.parameters())
    param_tag = f"{round(total_params / 1e6)}m"
    release_name = f"jiker-3h1-{param_tag}-30.10.2026"
    onnx_out = os.path.join(RELEASE_DIR, f"{release_name}.onnx")

    print(f"\n[Phát hành phiên bản] Tổng tham số: {total_params:,} ({param_tag})")
    print(f"[Phát hành phiên bản] Tên phiên bản: {release_name}")

    # Lượng tử hóa sang INT8
    quantize_model_weights(generator)

    # Xuất ra ONNX
    export_to_onnx(generator, vqvae, output_path=onnx_out)
    volume.commit()

    return {
        "release_tag": release_name,
        "onnx_path": onnx_out,
        "total_params": total_params,
        "file_size_mb": os.path.getsize(onnx_out) / (1024 * 1024) if os.path.exists(onnx_out) else 0,
    }


@app.local_entrypoint()
def main(stage: str = "all", epochs: int = 10):
    if stage in ("all", "data"):
        n_samples = prepare_data.remote()
        print(f"[Done Data] Chuẩn bị xong {n_samples} mẫu đối thoại.")

    if stage in ("all", "vqvae"):
        ckpt = train_vqvae.remote(epochs=epochs)
        print(f"[Done Stage 1] Checkpoint: {ckpt}")

    if stage in ("all", "generator"):
        ckpt = train_generator.remote(epochs=epochs)
        print(f"[Done Stage 2] Checkpoint: {ckpt}")

    if stage in ("all", "export"):
        res = export_and_tag_release.remote()
        print(f"[Done Release] Phiên bản sử dụng được: {res['release_tag']}")
        print(f"[Done Release] Kích thước file: {res['file_size_mb']:.2f} MB")
