"""
Xuất mô hình Jiker sang định dạng ONNX cho thiết bị di động (Android / iOS):
ONNX Runtime Mobile hỗ trợ tăng tốc NPU/GPU qua NNAPI (Android) và CoreML EP (iOS).

Lưu ý (cập nhật theo kiến trúc mới): `forward_train` nhận stacked_level_inputs
của các tầng 1..K-1 (khối query tầng 0 do Generator tự thêm bên trong).
Trên mobile, mỗi bước generate sẽ:
1. Dựng stacked inputs từ các mã đã lấy mẫu của tầng trước (quantize + upsample).
2. Gọi đồ thị ONNX này để lấy logits của tầng hiện tại.
3. Lấy mẫu mã, lặp lại cho đủ K tầng, cuối cùng decode bằng VQ-VAE decoder.
"""

import os
import torch
import torch.nn as nn
from jiker.model.generator import JikerNextConceptTransformer
from jiker.tokenizer.vqvae import MultiscaleVQVAE

class JikerMobileWrapper(nn.Module):
    """Lớp bọc hợp nhất Generator và Decoder để xuất 1 file ONNX duy nhất."""
    def __init__(self, generator: JikerNextConceptTransformer, vqvae: MultiscaleVQVAE):
        super().__init__()
        self.generator = generator
        self.vqvae = vqvae

    def forward(self, prefix_ids: torch.Tensor, stacked_inputs: torch.Tensor) -> torch.Tensor:
        all_logits = self.generator.forward_train(prefix_ids, stacked_inputs)
        # Nối logits của các tầng
        return torch.cat(all_logits, dim=1)

def export_to_onnx(
    generator: JikerNextConceptTransformer,
    vqvae: MultiscaleVQVAE,
    output_path: str = "jiker_mobile.onnx",
    opset_version: int = 18,
):
    wrapper = JikerMobileWrapper(generator, vqvae).eval()
    device = next(generator.parameters()).device

    # stacked_inputs: điều kiện các tầng 1..K-1 (query tầng 0 ở bên trong)
    stacked_len = generator.total_target_codes - generator.levels[0]
    dummy_prefix = torch.zeros((1, generator.prefix_length), dtype=torch.long, device=device)
    dummy_stacked = torch.zeros((1, stacked_len, generator.embed_dim), device=device)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)

    print(f"[Export ONNX] Đang xuất mô hình ra: {output_path}...")
    torch.onnx.export(
        wrapper,
        (dummy_prefix, dummy_stacked),
        output_path,
        input_names=["prefix_ids", "stacked_level_inputs"],
        output_names=["all_level_logits"],
        dynamic_axes={
            "prefix_ids": {0: "batch_size"},
            "stacked_level_inputs": {0: "batch_size"},
            "all_level_logits": {0: "batch_size"}
        },
        opset_version=opset_version,
    )
    print(f"[Export ONNX] Thành công! Kích thước file: {os.path.getsize(output_path) / (1024*1024):.2f} MB")
