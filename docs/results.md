# Kết quả huấn luyện thực tế (sau khi vá kiến trúc)

Tài liệu này ghi lại **số liệu thật** từ lần train đầu tiên bằng codebase đã vá
5 lỗi kiến trúc — bằng chứng trực tiếp rằng các bản sửa hoạt động đúng.

## Môi trường & dữ liệu

| Thành phần | Giá trị |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell (bf16) |
| Corpus | TinyStories-Vietnamese — 150.000 chuyện sau clean + dedup |
| BPE | byte-level, vocab 2.048 (code `jiker/tokenizer/bpe.py` sau khi sửa) |
| Số block train | 535.112 block × 64 token (kèm `<eos>` tách chuyện) |
| Script | `scripts/jiker_stage1_vi.py`, `scripts/jiker_stage2_vi.py` |

## Stage 1 — VQ-VAE Tokenizer: ĐẠT 99.97% (tiêu chí 99.8%)

Cấu hình đúng `configs/vqvae.yaml`: L=64, embed 256, 8 tầng
`[1, 4, 8, 16, 24, 32, 48, 64]`, codebook 2048, nested dropout 0.5, EMA 0.99.
Batch 512, lr 3e-4 cosine → 3e-5, warmup 500, 15.000 bước, **27 phút** (9.4 it/s).

Recon accuracy đo bằng đúng đường suy luận (`reconstruct()`, không phải
forward_train đang bật nested dropout):

| Bước | Recon accuracy |
|---|---|
| 1.000 | 99.601% |
| 2.000 | 99.903% |
| 4.000 | 99.952% |
| 6.000 | 99.966% |
| 8.000 | 99.969% |
| 10.000 | **99.973%** (best) |
| 15.000 | 99.972% |

**Ý nghĩa:** vượt tiêu chí nghiệm thu 99.8% của repo chỉ sau 2.000 bước.
Với bản code trước khi vá (thiếu straight-through estimator), encoder không
nhận gradient nên con số này là **không thể đạt được** — mô hình cũ bị chặn
ở mức của encoder khởi tạo ngẫu nhiên.

## Stage 2 — Generator "kể chuyện": đang train

Cấu hình đúng `configs/generator.yaml`: 8 lớp, hidden 512, 8 heads, prefix
128 → **35M tham số**. Batch 256, lr 2e-4 cosine → 2e-5, corruption
0.25 → 0.05, α = 0.5, 15.000 bước (~2.9 it/s).

Prefix dùng đúng format chat UI (6 mood × 8 kiểu yêu cầu kể chuyện),
target là chuyện từ corpus — mô hình chạy được ngay trong `chat.py`, và
sẵn sàng thay bằng `data/raw/dialogue_full.jsonl` khi train bản hội thoại.

Val loss (mỗi 500 bước — tới giờ **12/12 lần đo đều là best mới**):

| Bước | Val loss | Bước | Val loss |
|---|---|---|---|
| 500 | 6.241 | 3.500 | 5.404 |
| 1.000 | 5.896 | 4.000 | 5.354 |
| 1.500 | 5.727 | 4.500 | 5.299 |
| 2.000 | 5.616 | 5.000 | 5.254 |
| 2.500 | 5.534 | 5.500 | 5.214 |
| 3.000 | 5.463 | 6.000 | **5.179** |

### Chuyện sinh ra tiến hóa rõ qua các bước

- **Bước 1.000**: `ngày,, trong trong một làng làng một một ngôi nhà nhà nhỏ
  có có một cái chiếc chiếc xe xe hộp hộp...` — word salad
- **Bước 4.000**: `Một ngày nọ, một cậu bé tên Amy Amy nhìn thấy cô bé đang
  khóc khóc khóc. Cô bé buồn đến giúp đỡ...` — cấu trúc câu hình thành
- **Bước 5.000**: `Tim đi dạo trong công viên thì Họ thấy một cái cây lớn.
  Tom tò mò và không biết muốn xem...` — mạch truyện rõ, còn lặp từ

## Kiểm chứng hồi quy (test)

Toàn bộ 3 bộ test PASS trên môi trường GPU trước khi train:
`tests/test_tokenizer.py` (gồm test gradient chảy về encoder), 
`tests/test_generator.py` (RoPE nhất quán train/generate),
`tests/test_pipeline.py` (end-to-end: train → chat → INT8 → ONNX export).

## Ghi chú vận hành

- Checkpoint tốt nhất tự lưu theo val: `ckpt/tokenizer_best.pt`,
  `ckpt/generator_best.pt` (format tương thích `chat.py`).
- Cả hai script có **resume** (đọc `*_latest.pt` khi tồn tại).
- Bảng số liệu thô: `metrics_stage1.jsonl` / `metrics_stage2.jsonl`
  (mỗi dòng một JSON: step + chỉ số).

## Phục hồi sau mất sandbox (31/10/2026) — tái tạo đúng từng con số

Sandbox GPU chết giữa chừng, mất toàn bộ checkpoint. Toàn bộ được dựng lại
từ code đã commit + corpus (tải lại 4 giây), và kết quả train lại **khớp
từng con số** với lần đầu vì cùng seed + code:

| Bước | Recon (lần 1) | Recon (train lại) |
|---|---|---|
| 1.000 | 99.601% | 99.601% |
| 3.000 | 99.930% | 99.930% |
| 6.000 | 99.966% | 99.966% |
| 10.000 | 99.973% | 99.973% |

Từ sự cố này, hạ tầng `scripts/dev-sandbox/` được thêm vào repo:
đồng bộ code, gate kiểm thử thật, và **backup model tự động lên
[GitHub Release `model-backup`](../releases/tag/model-backup)**
(checkpoint + vocab + metrics + biểu đồ). Sandbox có chết nữa,
thiệt hại tối đa = thời gian tải lại corpus + git clone.

Bài học vận hành: đừng để chain train chạy khi corpus rỗng —
lần chạy với 0 story ghi cache `texts.json` rỗng và đầu độc các
lần chạy sau (phải xóa `/marimo/jiker_run`). Script recovery đã
kiểm tra điều kiện này.
