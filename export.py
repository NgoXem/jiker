"""
Entrypoint Xuất mô hình Jiker sang thiết bị di động (ONNX & INT8 Quantization):
Cách dùng:
  python export.py --quant int8 --output jiker_mobile_int8.onnx
"""

import argparse
import os
import torch

from jiker.tokenizer.bpe import VietnameseBPETokenizer
from jiker.tokenizer.vqvae import MultiscaleVQVAE
from jiker.model.generator import JikerNextConceptTransformer
from jiker.deploy.quantize import quantize_model_weights
from jiker.deploy.export_onnx import export_to_onnx, JikerMobileWrapper
from jiker.deploy.export_executorch import export_to_executorch

def parse_args():
    parser = argparse.ArgumentParser(description="Đóng gói Jiker lên thiết bị di động")
    parser.add_argument("--format", choices=["onnx", "executorch"], default="onnx", help="Định dạng xuất")
    parser.add_argument("--quant", choices=["none", "int8"], default="int8", help="Lượng tử hóa")
    parser.add_argument("--output", type=str, default="", help="Đường dẫn file xuất")
    parser.add_argument("--vocab-path", type=str, default="data/processed/bpe_vocab.json")
    parser.add_argument("--vqvae-ckpt", type=str, default="checkpoints/tokenizer_vqvae.pt")
    parser.add_argument("--generator-ckpt", type=str, default="checkpoints/jiker_generator.pt")
    return parser.parse_args()

def main():
    args = parse_args()
    tokenizer = VietnameseBPETokenizer(args.vocab_path if os.path.exists(args.vocab_path) else None)

    levels = [1, 4, 8, 16, 24, 32, 48, 64]
    embed_dim = 128
    hidden_dim = 512
    prefix_length = 64
    target_length = 64
    codebook_size = 1024
    n_layers = 8
    n_heads = 8

    # Tự động đồng bộ cấu hình mạng từ checkpoint
    vqvae_state = None
    if os.path.exists(args.vqvae_ckpt):
        vq_data = torch.load(args.vqvae_ckpt, map_location="cpu")
        vqvae_state = vq_data.get("model_state_dict", vq_data)
        if "embed_dim" in vq_data:
            embed_dim = vq_data["embed_dim"]
        if "levels" in vq_data:
            levels = vq_data["levels"]
        if "vq.embeddings.0.weight" in vqvae_state:
            codebook_size = vqvae_state["vq.embeddings.0.weight"].shape[0]

    gen_state = None
    if os.path.exists(args.generator_ckpt):
        gen_data = torch.load(args.generator_ckpt, map_location="cpu")
        gen_state = gen_data.get("generator_state_dict", gen_data)
        if "hidden_dim" in gen_data:
            hidden_dim = gen_data["hidden_dim"]
            n_heads = max(4, hidden_dim // 64)
        if "prefix_length" in gen_data:
            prefix_length = gen_data["prefix_length"]
        block_indices = {int(k.split(".")[1]) for k in gen_state.keys() if k.startswith("blocks.")}
        if block_indices:
            n_layers = max(block_indices) + 1

    vqvae = MultiscaleVQVAE(
        vocab_size=len(tokenizer),
        target_length=target_length,
        embed_dim=embed_dim,
        levels=levels,
        codebook_size=codebook_size,
    )
    if vqvae_state is not None:
        vqvae.load_state_dict(vqvae_state)

    generator = JikerNextConceptTransformer(
        vqvae=vqvae,
        n_layers=n_layers,
        n_heads=n_heads,
        hidden_dim=hidden_dim,
        prefix_length=prefix_length,
    )
    if gen_state is not None:
        generator.load_state_dict(gen_state)

    # Lượng tử hóa INT8 nếu được yêu cầu
    if args.quant == "int8":
        print("[Lượng tử hóa] Đang nén trọng số Jiker sang INT8...")
        generator = quantize_model_weights(generator)

    out_file = args.output
    if not out_file:
        out_file = f"jiker_mobile_int8.{ 'onnx' if args.format == 'onnx' else 'pte' }"

    if args.format == "onnx":
        export_to_onnx(generator, vqvae, output_path=out_file)
        print(f"\nHoàn tất! File ONNX đã xuất tại '{out_file}', sẵn sàng nạp vào ONNX Runtime Mobile.")
    else:
        wrapper = JikerMobileWrapper(generator, vqvae).eval()
        dummy_p = torch.zeros((1, prefix_length), dtype=torch.long)
        dummy_s = torch.zeros((1, generator.total_target_codes, embed_dim))
        res_file = export_to_executorch(wrapper, dummy_p, dummy_s, output_path=out_file)
        print(f"\nHoàn tất! Đồ thị ExecuTorch đã xuất tại '{res_file}'.")

if __name__ == "__main__":
    main()
