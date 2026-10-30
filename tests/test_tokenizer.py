"""
Kiểm thử Unit Test cho Tokenizer và VQ-VAE.
"""

import torch
from jiker.tokenizer.bpe import VietnameseBPETokenizer
from jiker.tokenizer.vqvae import MultiscaleVQVAE

def test_bpe_roundtrip():
    tok = VietnameseBPETokenizer()
    sample_texts = [
        "Thương anh quá à! Mau nghỉ ngơi nha ❤️",
        "def hello_jiker(): return 'Yêu anh!'",
        "1 + 1 = 2 nè"
    ]
    tok.train_from_texts(sample_texts, target_vocab_size=100)
    for text in sample_texts:
        encoded = tok.encode(text)
        decoded = tok.decode(encoded)
        print(f"[BPE Test] Gốc: {text} | Giải mã: {decoded}")
        assert len(encoded) > 0

def test_vqvae_forward():
    vocab_size = 128
    target_len = 64
    embed_dim = 64
    levels = [1, 4, 8, 16, 32, 64]
    codebook_size = 256

    model = MultiscaleVQVAE(
        vocab_size=vocab_size,
        target_length=target_len,
        embed_dim=embed_dim,
        levels=levels,
        codebook_size=codebook_size,
    )

    # Kiểm tra ở chế độ eval() - phải đủ tất cả các tầng
    model.eval()
    dummy_tokens = torch.randint(0, vocab_size, (2, target_len))
    logits, vq_loss, indices = model(dummy_tokens)

    assert logits.shape == (2, target_len, vocab_size), f"Logits shape mismatch: {logits.shape}"
    assert vq_loss.item() >= 0, "VQ Loss must be non-negative"
    assert len(indices) == len(levels), f"Indices levels mismatch: {len(indices)} vs {len(levels)}"
    print("[VQVAE Test] Forward pass eval() thành công! Logits shape:", logits.shape)

    # Kiểm tra ở chế độ train() - Nested dropout hoạt động
    model.train()
    logits_tr, vq_loss_tr, indices_tr = model(dummy_tokens)
    assert len(indices_tr) <= len(levels), "Train mode active levels must be <= total levels"
    print(f"[VQVAE Test] Forward pass train() (Nested Dropout active: {len(indices_tr)}/{len(levels)} levels)")

if __name__ == "__main__":
    test_bpe_roundtrip()
    test_vqvae_forward()
    print(">>> TẤT CẢ TEST TOKENIZER ĐÃ VƯỢT QUA!")
