"""
Đóng gói mô hình Jiker sang ExecuTorch (.pte / .pt2):
ExecuTorch là runtime chuyên dụng của Meta để chạy PyTorch native trên vi xử lý di động (NPU / CPU XNNPACK / Apple ANE).
"""

import os
import torch
import torch.nn as nn
from typing import Optional

def export_to_executorch(
    model: nn.Module,
    example_prefix_ids: torch.Tensor,
    example_stacked_inputs: torch.Tensor,
    output_path: str = "jiker_mobile.pte",
) -> str:
    """
    Xuất mô hình bằng chuỗi công cụ torch.export sang đồ thị ExecuTorch.
    Nếu môi trường chưa cài đặt thư viện executorch, tự động lưu file export graph (.pt2).
    """
    model.eval()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)

    print(f"[ExecuTorch Export] Đang trích xuất đồ thị tính toán qua torch.export...")
    exported_program = torch.export.export(
        model,
        args=(example_prefix_ids, example_stacked_inputs),
    )

    try:
        from executorch.exir import to_edge
        print("[ExecuTorch Export] Đang hạ đồ thị sang ExecuTorch Edge dialect...")
        edge_program = to_edge(exported_program)
        executorch_program = edge_program.to_executorch()

        with open(output_path, "wb") as f:
            f.write(executorch_program.buffer)
        print(f"[ExecuTorch Export] Thành công! File runtime sẵn sàng: {output_path}")
        return output_path

    except ImportError:
        # Fallback lưu đồ thị AOT export (.pt2) tương thích trực tiếp với ExecuTorch SDK
        fallback_path = output_path.replace(".pte", ".pt2")
        torch.export.save(exported_program, fallback_path)
        print(f"[ExecuTorch Export] Đã xuất đồ thị AOT Graph chuẩn tại: {fallback_path}")
        print("[ExecuTorch Export] Có thể chuyển đổi sang .pte trên máy build có cài thư viện executorch.")
        return fallback_path
