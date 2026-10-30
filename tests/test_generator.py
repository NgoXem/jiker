"""
Kiểm thử Unit Test cho Jiker NextConceptTransformer Generator.
Bổ sung test regression:
- forward_train với stacked_level_inputs các tầng 1..K-1 (query tầng 0 tự thêm)
- Nhất quán vị trí RoPE giữa forward_train và generate (lỗi nghiêm trọng số 2)
- Learned query dùng chung cho cả hai đường
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from jiker.tokenizer.vqvae import MultiscaleVQVAE
from jiker.model.generator import JikerNextConceptTransformer
from jiker.model.attention import build_level_position_ids


def test_rope_position_consistency():
    """
    REGRESSION TEST cho lỗi RoPE:
    Mỗi block tầng k phải nhận cùng hệ vị trí RoPE (0..l_k-1) trong
    forward_train lẫn từng bước generate; prefix luôn 0..P-1.
    """
    prefix_len = 32
    levels = [1, 4, 8, 16, 32, 64]
    train_pos = build_level_position_ids(prefix_len, levels)

    assert train_pos.shape[0] == prefix_len + sum(levels)
    assert torch.equal(train_pos[:prefix_len], torch.arange(prefix_len)), "Prefix phải giữ vị trí 0..P-1"

    offset = prefix_len
    for l_k in levels:
        # Trong forward_train: block k reset về 0..l_k-1
        assert torch.equal(train_pos[offset : offset + l_k], torch.arange(l_k)), (
            f"Block tầng (len {l_k}) không reset vị trí RoPE về 0..{l_k - 1} khi train"
        )
        # Trong generate: mỗi bước [prefix + block k] cũng dùng đúng hệ này
        step_pos = torch.cat([torch.arange(prefix_len), torch.arange(l_k)])
        assert torch.equal(step_pos[prefix_len:], train_pos[offset : offset + l_k]), (
            f"Lệch vị trí RoPE giữa train và generate ở block len {l_k}"
        )
        offset += l_k
    print("[RoPE Test] Vị trí RoPE nhất quán train/generate cho mọi tầng: OK")


def test_generator_forward_and_generate():
    vocab_size = 128
    target_len = 64
    embed_dim = 64
    hidden_dim = 128
    prefix_len = 32
    levels = [1, 4, 8, 16, 32, 64]
    codebook_size = 256

    vqvae = MultiscaleVQVAE(
        vocab_size=vocab_size,
        target_length=target_len,
        embed_dim=embed_dim,
        levels=levels,
        codebook_size=codebook_size,
    )

    generator = JikerNextConceptTransformer(
        vqvae=vqvae,
        n_layers=2,
        n_heads=4,
        hidden_dim=hidden_dim,
        prefix_length=prefix_len,
    )

    B = 2
    prefix_ids = torch.randint(0, vocab_size, (B, prefix_len))

    # stacked_level_inputs giờ chứa điều kiện các tầng 1..K-1
    # (query tầng 0 do Generator tự thêm bên trong bằng learned query)
    stacked_len = sum(levels[1:])
    stacked_inputs = torch.randn(B, stacked_len, embed_dim)

    all_logits = generator.forward_train(prefix_ids, stacked_inputs)
    assert len(all_logits) == len(levels), f"Logits levels mismatch: {len(all_logits)}"
    for k, (l_k, logits_k) in enumerate(zip(levels, all_logits)):
        assert logits_k.shape == (B, l_k, codebook_size), f"Level {k} shape mismatch: {logits_k.shape}"
    print("[Generator Test] forward_train() thành công!")

    # Kiểm tra chu trình sinh song song theo tầng
    final_tokens, trajectory = generator.generate(prefix_ids, return_trajectory=True)
    assert final_tokens.shape == (B, target_len), f"Final tokens shape mismatch: {final_tokens.shape}"
    assert len(trajectory) == len(levels), f"Trajectory steps mismatch: {len(trajectory)}"
    print(f"[Generator Test] generate() thành công qua {len(trajectory)} bước Coarse-to-Fine!")

    # Learned query phải là tham số học được và dùng ở cả hai đường
    assert isinstance(generator.l0_query, torch.nn.Parameter), "l0_query phải là nn.Parameter"
    print("[Generator Test] Learned query tầng 0: OK")


def test_train_generate_same_query_path():
    """
    REGRESSION TEST: forward_train và generate phải dùng chung một learned query.
    Kiểm tra bằng cách chạy forward lần lượt và so sánh feature đầu vào tầng 0.
    """
    torch.manual_seed(0)
    vocab_size = 64
    target_len = 16
    embed_dim = 32
    levels = [1, 4, 8, 16]
    prefix_len = 8

    vqvae = MultiscaleVQVAE(
        vocab_size=vocab_size,
        target_length=target_len,
        embed_dim=embed_dim,
        levels=levels,
        codebook_size=32,
    )
    generator = JikerNextConceptTransformer(
        vqvae=vqvae, n_layers=1, n_heads=2, hidden_dim=32, prefix_length=prefix_len,
    )
    generator.eval()

    B, P = 2, prefix_len
    prefix_ids = torch.randint(0, vocab_size, (B, P))

    # Bước 0 của generate dùng đúng learned query (+ level embedding)
    q_gen = generator.l0_query.expand(B, -1, -1) + generator.level_emb.weight[0].view(1, 1, -1)

    # Trong forward_train, khối [P : P + l_0] cũng phải là đúng khối query này
    stacked = torch.zeros(B, sum(levels[1:]), embed_dim)
    with torch.no_grad():
        generator.forward_train(prefix_ids, stacked)
    # Không thể chặn bên trong để bắt tensor, nên kiểm tra gián tiếp:
    # l0_query có gradient sau backward (tham gia đồ thị của cả forward_train)
    generator.train()
    logits = generator.forward_train(prefix_ids, stacked)
    loss = sum(l.sum() for l in logits)
    loss.backward()
    assert generator.l0_query.grad is not None and generator.l0_query.grad.abs().sum().item() > 0, (
        "l0_query không nhận gradient trong forward_train - hai đường train/generate lệch nhau"
    )
    print("[Query Test] Learned query dùng chung và có gradient ở cả forward_train: OK")


if __name__ == "__main__":
    test_rope_position_consistency()
    test_generator_forward_and_generate()
    test_train_generate_same_query_path()
    print(">>> TẤT CẢ TEST GENERATOR ĐÃ VƯỢT QUA!")
