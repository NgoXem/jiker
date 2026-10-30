"""
Cấu hình hạ tầng Modal cho dự án Jiker:
- Docker Image tối ưu hóa cho PyTorch GPU (CUDA 12, Flash Attention SDPA).
- Modal Volume lưu trữ bền vững cho datasets và checkpoints.
"""

import modal

app = modal.App("jiker-training")

# Volume lưu trữ checkpoints và dữ liệu huấn luyện
volume = modal.Volume.from_name("jiker-storage", create_if_missing=True)

# Image chứa đầy đủ phụ thuộc để chạy trên GPU L4/A10G
jiker_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "numpy",
        "datasets",
        "transformers",
        "onnx",
        "onnxscript",
        "pyyaml",
    )
    .add_local_python_source("jiker")
    .add_local_dir("data", remote_path="/root/data")
)
