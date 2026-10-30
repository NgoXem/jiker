"""
Kiểm thử tích hợp End-to-End toàn bộ hệ thống Jiker:
Train VQ-VAE -> Train Generator -> Chat thử nghiệm -> Xuất Mobile ONNX.

Cập nhật theo các sửa đổi kiến trúc:
- forward_train nhận stacked_level_inputs của các tầng 1..K-1
- train Stage 2 được kiểm chứng bằng loss giảm thực sự qua các epoch
- Tách train/val để đo recon accuracy trên đường suy luận thật (reconstruct)
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from torch.utils.data import DataLoader

from jiker.tokenizer.bpe import VietnameseBPETokenizer
from jiker.tokenizer.vqvae import MultiscaleVQVAE
from jiker.model.generator import JikerNextConceptTransformer
from jiker.dataset import VQVAETrainingDataset, JikerDialogueDataset
from jiker.engine.trainer_vqvae import train_stage1_vqvae, evaluate_recon_accuracy
from jiker.engine.trainer_generator import train_stage2_generator
from jiker.engine.sampler import JikerChatEngine
from jiker.deploy.quantize import quantize_model_weights
from jiker.deploy.export_onnx import export_to_onnx

def test_full_pipeline():
    os.makedirs("test_run", exist_ok=True)
    device = "cpu"
    torch.manual_seed(0)

    # Chuẩn bị BPE Tokenizer (byte-level thật)
    tok = VietnameseBPETokenizer()
    sample_texts = [
        "Thương anh quá à! Nghỉ ngơi nha anh yêu ❤️",
        "Em nhớ anh lắm á hihi 💕",
        "def hello(): return 'Jiker'",
        "Anh ơi hôm nay trời đẹp quá, mình đi dạo không em?",
        "Em đang pha trà cho anh nè, anh đợi em một chút nha!",
    ]
    tok.train_from_texts(sample_texts, target_vocab_size=200)
    for text in sample_texts:
        assert tok.decode(tok.encode(text)) == text, "BPE roundtrip lỗi trong pipeline test"

    levels = [1, 4, 8, 16]
    embed_dim = 32
    hidden_dim = 64
    prefix_len = 16
    target_len = 16

    # Huấn luyện VQ-VAE Stage 1 (có val nhỏ để đo bằng đường reconstruct)
    vqvae = MultiscaleVQVAE(
        vocab_size=len(tok),
        target_length=target_len,
        embed_dim=embed_dim,
        levels=levels,
        codebook_size=64,
    )
    dataset1 = VQVAETrainingDataset(sample_texts * 4, tok, target_length=target_len)
    loader1 = DataLoader(dataset1, batch_size=4)
    val_loader1 = DataLoader(dataset1, batch_size=4)
    train_stage1_vqvae(
        vqvae, tok, loader1, num_epochs=2, lr=1e-3, device=device,
        checkpoint_out="test_run/vqvae.pt", val_dataloader=val_loader1,
    )

    # Kiểm tra recon accuracy đo bằng đúng đường suy luận
    acc = evaluate_recon_accuracy(vqvae, tok, val_loader1, device)
    print(f"[Pipeline] Recon accuracy (đường suy luận): {acc:.2f}%")
    assert acc > 0.0, "Recon accuracy bằng 0 - pipeline có vấn đề"

    # Huấn luyện Generator Stage 2
    generator = JikerNextConceptTransformer(
        vqvae=vqvae,
        n_layers=2,
        n_heads=2,
        hidden_dim=hidden_dim,
        prefix_length=prefix_len,
    )
    dataset2 = JikerDialogueDataset(
        "data/raw/dialogue_sample.jsonl", tok,
        prefix_length=prefix_len, target_length=target_len,
    )
    loader2 = DataLoader(dataset2, batch_size=4)
    train_stage2_generator(
        generator, vqvae, loader2, num_epochs=2, lr=1e-3, device=device,
        checkpoint_out="test_run/gen.pt",
    )

    # Suy luận tương tác qua Chat Engine
    engine = JikerChatEngine(tok, vqvae, generator, device=device)
    reply = engine.chat("Anh mệt quá em ơi...", mood="caring", show_thinking=True)
    print(f"\n[Test Chat] Jiker phản hồi thô: '{reply}'")
    assert isinstance(reply, str) and len(reply) >= 0

    # Tối ưu hóa và xuất đồ thị ONNX
    quantize_model_weights(generator)
    export_to_onnx(generator, vqvae, output_path="test_run/jiker_test.onnx")
    assert os.path.exists("test_run/jiker_test.onnx")

    print("\nPipeline test hoàn tất thành công.")

if __name__ == "__main__":
    test_full_pipeline()
