"""
Kiểm thử Unit Test cho Tokenizer và VQ-VAE.
Bổ sung các test regression cho các lỗi đã sửa:
- BPE roundtrip chuẩn xác tuyệt đối (decode(encode(x)) == x)
- Straight-through estimator: encoder THẬT SỰ nhận gradient
- Nested dropout không còn bỏ sót tầng nào khi quantize
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from jiker.tokenizer.bpe import VietnameseBPETokenizer
from jiker.tokenizer.vqvae import MultiscaleVQVAE


def test_bpe_roundtrip():
    tok = VietnameseBPETokenizer()
    sample_texts = [
        "Thương anh quá à! Mau nghỉ ngơi nha ❤️",
        "def hello_jiker(): return 'Yêu anh!'",
        "1 + 1 = 2 nè",
        "Ngày xửa ngày xưa, có một cậu bé tên Tim. Cậu bé rất thích chơi bóng.",
        "Em thích ăn kem bơ, trà sữa trân châu đó anh yêu ơi hihi 💕🎉",
    ]
    tok.train_from_texts(sample_texts, target_vocab_size=300)

    for text in sample_texts:
        encoded = tok.encode(text)
        decoded = tok.decode(encoded)
        # BPE byte-level chuẩn phải roundtrip chuẩn xác tuyệt đối
        assert decoded == text, f"Roundtrip lỗi:\n  Gốc:     {text!r}\n  Giải mã: {decoded!r}"
        assert len(encoded) > 0

    # Với corpus nhỏ, chuỗi ngắn có thể không nén được (không đủ merge học được);
    # kiểm tra nén tổng thể trên các câu dài
    long_total = sum(len(tok.encode(t)) for t in sample_texts if len(t.encode("utf-8")) > 40)
    long_bytes = sum(len(t.encode("utf-8")) for t in sample_texts if len(t.encode("utf-8")) > 40)
    assert long_total < long_bytes, (
        f"Token hóa kém hiệu quả: {long_total} tokens cho {long_bytes} bytes"
    )

    # Special token phải được giữ nguyên vẹn (không bị BPE bẻ gãy)
    ids = tok.encode("[caring] <user> anh ơi em ơi <jiker>")
    assert tok.user_token_id in ids, "Thiếu special token <user>"
    assert tok.jiker_token_id in ids, "Thiếu special token <jiker>"

    # Train phải học được ít nhất một merge (vocab > specials + 256 bytes)
    assert len(tok) > len(tok.special_tokens) + 256, (
        f"BPE không học merge nào: vocab={len(tok)}"
    )

    # Save/load phải roundtrip chuẩn xác (regression cho bug unpack tuple trong save)
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = f.name
    tok.save(path)
    tok2 = VietnameseBPETokenizer(path)
    assert len(tok2) == len(tok), "Sai số lượng token sau khi load"
    for text in sample_texts:
        assert tok2.encode(text) == tok.encode(text), f"Encode lệch sau load: {text!r}"
        assert tok2.decode(tok2.encode(text)) == text
    print("[BPE Test] Save/load roundtrip: OK")
    print("[BPE Test] Roundtrip + special tokens + merges: OK")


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

    # Kiểm tra ở chế độ train() - Nested Dropout giờ chỉ cắt BẢN TÁI TẠO,
    # việc quantize vẫn chạy đủ K tầng (EMA codebook cập nhật đầy đủ mỗi bước)
    model.train()
    logits_tr, vq_loss_tr, indices_tr = model(dummy_tokens)
    assert len(indices_tr) == len(levels), (
        f"Train mode phải quantize đủ {len(levels)} tầng (nested dropout chỉ cắt "
        f"reconstruction), nhận được {len(indices_tr)}"
    )
    print(f"[VQVAE Test] Forward train() quantize đủ {len(indices_tr)}/{len(levels)} tầng (nested dropout đúng chuẩn)")


def test_encoder_receives_gradient():
    """
    REGRESSION TEST cho lỗi nghiêm trọng nhất:
    Bản gốc thiếu straight-through estimator nên gradient từ cross-entropy
    KHÔNG BAO GIỜ chảy về encoder (wte/wpe) - encoder không học được gì.
    """
    torch.manual_seed(0)
    vocab_size = 64
    target_len = 16
    model = MultiscaleVQVAE(
        vocab_size=vocab_size,
        target_length=target_len,
        embed_dim=32,
        levels=[1, 4, 8, 16],
        codebook_size=64,
    )
    model.train()

    tokens = torch.randint(0, vocab_size, (2, target_len))
    logits, vq_loss, _ = model(tokens)
    loss = torch.nn.functional.cross_entropy(
        logits.view(-1, vocab_size), tokens.view(-1)
    ) + vq_loss
    loss.backward()

    assert model.wte.weight.grad is not None, "Encoder wte không có gradient!"
    assert model.wte.weight.grad.abs().sum().item() > 0, (
        "Gradient về encoder toàn số 0 - straight-through estimator bị thiếu!"
    )
    assert model.wpe.weight.grad is not None, "Encoder wpe không có gradient!"
    print("[STE Test] Gradient chảy về encoder (wte, wpe): OK")


def test_reconstruct_consistency():
    """Đường reconstruct() (đo val) phải cho kết quả xác định và đúng shape."""
    torch.manual_seed(0)
    vocab_size = 64
    target_len = 16
    model = MultiscaleVQVAE(
        vocab_size=vocab_size,
        target_length=target_len,
        embed_dim=32,
        levels=[1, 4, 8, 16],
        codebook_size=64,
    )
    tokens = torch.randint(0, vocab_size, (2, target_len))

    logits_a = model.reconstruct(tokens)
    logits_b = model.reconstruct(tokens)
    assert logits_a.shape == (2, target_len, vocab_size)
    assert torch.equal(logits_a, logits_b), "reconstruct() phải deterministic (argmin)"
    print("[Reconstruct Test] Đường tái tạo suy luận deterministic: OK")


if __name__ == "__main__":
    test_bpe_roundtrip()
    test_vqvae_forward()
    test_encoder_receives_gradient()
    test_reconstruct_consistency()
    print(">>> TẤT CẢ TEST TOKENIZER ĐÃ VƯỢT QUA!")
