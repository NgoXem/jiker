"""
Kiểm thử Unit Test cho Jiker NextConceptTransformer Generator.
"""

import torch
from jiker.tokenizer.vqvae import MultiscaleVQVAE
from jiker.model.generator import JikerNextConceptTransformer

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
    stacked_inputs = torch.zeros(B, sum(levels), embed_dim)

    # Kiểm tra đồ thị tính toán của forward_train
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

if __name__ == "__main__":
    test_generator_forward_and_generate()
    print(">>> TẤT CẢ TEST GENERATOR ĐÃ VƯỢT QUA!")
