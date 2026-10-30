# Hướng dẫn huấn luyện & nghiệm thu Jiker

Tài liệu này mô tả quy trình huấn luyện đầy đủ 2 giai đoạn, các tham số cấu
hình, tiêu chí nghiệm thu và các số liệu tham chiếu từ bản NCM tiếng Việt đã
huấn luyện thực tế.

## 0. Cài đặt

```bash
pip install -r requirements.txt
```

Ghi chú: gói `regex` (mới thêm) bắt buộc — BPE byte-level dùng pattern
Unicode `\p{L}` mà thư viện `re` chuẩn không hỗ trợ.

## 1. Chuẩn bị dữ liệu

- **Stage 1 (VQ-VAE)**: văn bản tiếng Việt tự do (câu trả lời của Jiker,
  đoạn chat, code mẫu). Format jsonl:
  `{"user": "...", "jiker": "...", "mood": "caring"}` — trường `jiker` và
  `user` được dùng làm văn bản train tokenizer.
- **Stage 2 (Generator)**: cặp hội thoại (prefix = `[mood] <user> ... <jiker>`,
  target = câu trả lời của Jiker).
- Dataset nạp từ `data/raw/*.jsonl`. Nên tối thiểu vài nghìn cặp hội thoại
  cho kết quả đọc được; bộ mẫu 10 dòng chỉ đủ chạy pipeline smoke-test.

## 2. Huấn luyện Stage 1 — VQ-VAE Tokenizer

```bash
python train.py --stage vqvae --epochs 20 --batch-size 32 --lr 3e-4
```

Tham số kiến trúc đọc từ `configs/vqvae.yaml`:

| Tham số | Mặc định | Ghi chú |
|---|---|---|
| `levels` | `[1, 4, 8, 16, 24, 32, 48, 64]` | K=8 tầng, phần tử cuối = L |
| `embed_dim` | 256 | Chiều latent d |
| `codebook_size` | 2048 | Số mã mỗi tầng |
| `nested_dropout` | 0.5 | Xác suất cắt bản tái tạo khi train |
| `ema_decay` | 0.99 | Cập nhật codebook |
| `target_length` | 64 | Độ dài câu L |

**Cách quan sát trong lúc train:**

- `Recon Loss` (CE khi forward_train) luôn **cao hơn** val vì nested dropout
  đang cắt tầng bản tái tạo — đừng hoảng khi thấy nó dừng quanh vài chục %,
  đó không phải số liệu thật.
- `Recon val (đường suy luận)` — **đây mới là con số nghiệm thu**, đo bằng
  `model.reconstruct()` (encode → quantize argmin → decode), đúng hệ thống
  khi suy luận.
- `[Codebook utilization]` — tỷ lệ mã đã từng dùng. Nếu tầng nào mãi mãi
  gần 0 → codebook chết, cân nhắc tăng `ema_decay` hoặc thêm data.

**Tiêu chí nghiệm thu: recon accuracy ≥ 99.8%** (chuẩn của paper NCM là
99.79–99.99% tùy tập dữ liệu).

### Số liệu tham chiếu (bản NCM-vi, L=256, 12 tầng, codebook 4096)

| Bước train | Recon accuracy |
|---|---|
| 1.000 | 99.151% |
| 2.000 | 99.622% |
| 3.000 | 99.720% |
| 5.000 | 99.796% |

(Điều kiện: batch 512, lr 3e-4 cosine → 3e-5, warmup 1.000 bước, bf16,
0.57 s/bước trên RTX PRO 6000. Nếu cấu hình nhỏ hơn của repo này, cần nhiều
bước hơn nhưng quỹ đạo tương tự.)

## 3. Huấn luyện Stage 2 — Generator Prefix-LM

```bash
python train.py --stage generator --epochs 20 --batch-size 32 --lr 3e-4
```

Yêu cầu: đã có checkpoint Stage 1 tại `checkpoints/tokenizer_vqvae.pt`
(script sẽ từ chối chạy nếu thiếu — train Stage 1 trước).

Tham số đọc từ `configs/generator.yaml`:

| Tham số | Mặc định | Ghi chú |
|---|---|---|
| `model.n_layers` | 8 | Số block transformer (12 cho bản ~120M) |
| `model.hidden_dim` | 512 | Chiều ẩn |
| `model.prefix_length` | 128 | Độ dài prefix (lịch sử chat) |
| `training.corruption_start/end` | 0.25 / 0.05 | Lịch trình conditioning corruption |
| `training.loss_alpha` | 0.5 | Trọng số w_k ∝ l_k^(-alpha) |

**Cơ chế chống trôi lỗi (Conditioning Corruption):** khi train, một phần mã
điều kiện được thay bằng mã ngẫu nhiên (25% ở tầng thô giảm dần xuống 5%)
trong khi nhãn giữ nguyên — mô hình học cách tự sửa khi bản thân dự đoán sai
tầng trước. Không có cơ chế này, generate sẽ hỏng dần sau vài tầng.

**Số liệu tham chiếu (generator 27.6M, L=256):** val loss giảm
6.49 → 3.77 qua 2.500 bước; sau ~1.500 bước câu sinh ra bắt đầu có mạch rõ.

## 4. Trò chuyện thử nghiệm

```bash
python chat.py --show-thinking --mood caring
```

Cờ `--show-thinking` in từng bước suy nghĩ coarse-to-fine: sau mỗi tầng sẽ
decode bản tái tạo tích lũy để xem "dàn ý" dần thành câu hoàn chỉnh — cách
trực quan nhất để kiểm tra tokenizer + generator hoạt động đúng.

## 5. Xuất mô hình mobile (INT8 ONNX)

```bash
python export.py --quant int8 --output jiker_mobile_int8.onnx
```

Trên thiết bị, mỗi bước generate: (1) dựng `stacked_level_inputs` từ mã đã
lấy mẫu của tầng trước, (2) gọi đồ thị ONNX lấy logits tầng hiện tại,
(3) lấy mẫu mã; lặp đủ K tầng rồi decode bằng VQ-VAE decoder.

## 6. Chạy kiểm thử

```bash
python tests/test_tokenizer.py    # BPE roundtrip + STE gradient (regression)
python tests/test_generator.py    # RoPE nhất quán + learned query
python tests/test_pipeline.py     # End-to-end train → chat → ONNX
```

Ba test regression quan trọng nhất (mỗi test bắt đúng một lỗi đã sửa):

1. `test_encoder_receives_gradient` — đảm bảo encoder nhận gradient
   (lỗi straight-through không tái xuất hiện).
2. `test_rope_position_consistency` — đảm bảo hệ vị trí RoPE của mỗi block
   tầng giống hệt nhau giữa train và generate.
3. Roundtrip BPE chuẩn xác tuyệt đối trong mọi test.

## 7. Kinh nghiệm vận hành (từ bản tham chiếu)

- **Luôn tách val** và đo bằng `reconstruct()`, đừng tin số CE của
  forward_train (đang bật nested dropout).
- **bf16 + cosine LR + warmup + grad clip 1.0** là combo ổn định; LR cố định
  dễ gây dao động loss cuối kỳ.
- **Kiểm tra `codebook utilization`** định kỳ; tầng 0-1 là tầng khó phân tán
  nhất (ít mã nhất) — bình thường nếu thấp hơn các tầng mịn.
- Khi scale lên L=128/256, cân nhắc viết lại attention theo **chunk + flash
  attention** (mỗi block tầng gọi SDPA riêng, không mask full) — tiết kiệm
  VRAM ~8 lần và nhanh hơn nhiều so với mask float toàn ma trận.
