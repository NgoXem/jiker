"""
Unit test kiểm thử kiến trúc MoE Next-Concept Transformer (jiker/model/moe_generator.py).
"""

import unittest
import torch
from jiker.tokenizer.vqvae import MultiscaleVQVAE
from jiker.model.moe_generator import MoENextConceptTransformer


class TestMoEGenerator(unittest.TestCase):
    def setUp(self):
        self.vocab_size = 100
        self.levels = [1, 4, 8, 16]
        self.embed_dim = 32
        self.codebook_size = 64
        self.hidden_dim = 64
        self.prefix_length = 8
        self.n_layers = 2
        self.n_heads = 4
        self.num_experts = 4
        self.top_k = 2
        self.expert_dim = 32

        self.vqvae = MultiscaleVQVAE(
            vocab_size=self.vocab_size,
            target_length=self.levels[-1],
            embed_dim=self.embed_dim,
            levels=self.levels,
            codebook_size=self.codebook_size,
        )
        self.vqvae.eval()

        self.moe_gen = MoENextConceptTransformer(
            vqvae=self.vqvae,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            hidden_dim=self.hidden_dim,
            prefix_length=self.prefix_length,
            num_experts=self.num_experts,
            top_k=self.top_k,
            expert_dim=self.expert_dim,
        )

    def test_moe_forward_train(self):
        B = 2
        prefix_ids = torch.randint(0, self.vocab_size, (B, self.prefix_length))
        total_non_l0 = sum(self.levels[1:])
        stacked_inputs = torch.randn(B, total_non_l0, self.embed_dim)

        self.moe_gen.train()
        all_logits = self.moe_gen.forward_train(prefix_ids, stacked_inputs)
        self.assertEqual(len(all_logits), len(self.levels))
        for k, l_k in enumerate(self.levels):
            self.assertEqual(all_logits[k].shape, (B, l_k, self.codebook_size))

        aux_loss = self.moe_gen.get_aux_loss()
        self.assertFalse(torch.isnan(aux_loss))
        self.assertGreater(aux_loss.item(), 0.0)

    def test_moe_generate(self):
        B = 1
        prefix_ids = torch.randint(0, self.vocab_size, (B, self.prefix_length))

        self.moe_gen.eval()
        final_tokens, trajectory = self.moe_gen.generate(
            prefix_ids,
            temperature=0.5,
            top_k=5,
            return_trajectory=True
        )

        self.assertEqual(final_tokens.shape, (B, self.levels[-1]))
        self.assertEqual(len(trajectory), len(self.levels))
        for dec in trajectory:
            self.assertEqual(dec.shape, (B, self.levels[-1]))


if __name__ == "__main__":
    unittest.main()
