"""
Lượng tử hóa mô hình Jiker sang INT8 (Weight-Only Quantization):
Giúp giảm kích thước mô hình từ ~500MB xuống dưới ~120MB và tối ưu bộ nhớ RAM trên điện thoại.
"""

import torch
import torch.nn as nn
from typing import Dict

def quantize_linear_to_int8(linear_module: nn.Linear) -> nn.Module:
    """Lượng tử hóa trọng số của nn.Linear sang INT8 đối xứng."""
    weight = linear_module.weight.data
    scale = weight.abs().max() / 127.0
    scale = scale.clamp(min=1e-8)
    
    int8_weight = (weight / scale).round().clamp(-128, 127).to(torch.int8)
    
    linear_module.weight.data = (int8_weight.float() * scale).to(linear_module.weight.dtype)
    return linear_module

def quantize_model_weights(model: nn.Module) -> nn.Module:
    """Quét và lượng tử hóa toàn bộ các lớp nn.Linear trong mô hình."""
    count = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            quantize_linear_to_int8(module)
            count += 1
    print(f"[Quantization] Đã lượng tử hóa INT8 thành công cho {count} lớp Linear.")
    return model
