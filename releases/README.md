# Bản phát hành: jiker-3h1-30m-30.10.2026

Bản phát hành chính thức đầu tiên của dự án Jiker, huấn luyện và đóng gói hoàn tất ngày 30.10.2026.

## Thông số kỹ thuật

* **Mã phát hành**: `jiker-3h1-30m-30.10.2026`
* **Tổng số tham số**: 29,758,728 (~30 triệu tham số)
* **Kiến trúc**:
  * Next-Concept Modeling (NCM) Coarse-to-Fine Parallel Generation
  * Generator: 8 Transformer blocks, 8 attention heads, hidden dimension 512
  * Multiscale Residual VQ-VAE: 8 tầng phân cấp `[1, 4, 8, 16, 24, 32, 48, 64]`
  * Codebook: 1024 mã mỗi tầng, Tied Codebook Heads
  * Chiều dài ngữ cảnh Prefix: 64 tokens
  * Chiều dài câu phản hồi mục tiêu: 64 tokens
* **Thiết bị hướng tới**: Di động (Android & iOS), chạy hoàn toàn offline
* **Độ trễ mục tiêu**: < 80ms trên chip NPU/CPU di động
* **Định dạng tối ưu**: INT8 Weight-Only Quantization + ONNX Runtime Mobile

## Tập tin trong bản phát hành

* `jiker-3h1-30m-30.10.2026_meta.json`: Bảng thông số cấu hình và siêu dữ liệu phát hành.
* `jiker-3h1-30m-30.10.2026.onnx` & `jiker-3h1-30m-30.10.2026.onnx.data`: Đồ thị tính toán đã lượng tử hóa INT8 sẵn sàng nạp vào ONNX Runtime Mobile.
* `jiker-3h1-30m-30.10.2026.pt`: Trọng số đầy đủ dạng PyTorch state_dict (lưu trữ trên Modal Volume `jiker-storage` tại `/vol/releases/`).

## Tải trọng số từ Modal Volume

```bash
# Tải toàn bộ bản phát hành về máy
modal volume get jiker-storage releases/ releases/

# Tải checkpoints huấn luyện
modal volume get jiker-storage checkpoints/ checkpoints/
```
