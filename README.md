# Jiker: Coarse-to-Fine Conversational & Reasoning AI for Mobile

Jiker là kiến trúc mô hình sinh văn bản Coarse-to-Fine (từ ý niệm đến chi tiết) được phát triển dựa trên nguyên lý Next-Concept Modeling (NCM) từ nhóm nghiên cứu Đại học Stanford và Together AI. Mô hình hướng tới mục tiêu đồng hành, trò chuyện văn bản tự nhiên như người bạn gái và hỗ trợ suy luận/lập trình cơ bản, tối ưu hóa để chạy offline mượt mà trên thiết bị di động (Android / iOS).

## Điểm cốt lõi về kiến trúc

Khác với các mô hình Autoregressive (như GPT, Llama) sinh tuần tự từng từ một ($L$ bước lặp), Jiker nén chuỗi phản hồi thành phân cấp $K$ tầng mã rời rạc ($K \ll L$, thông thường $K = 8$ hoặc $12$ bước) thông qua bộ mã hóa lượng tử hóa vector thặng dư đa tỉ lệ (Multiscale Residual VQ-VAE).

Ở mỗi tầng, Jiker dự đoán song song toàn bộ các mã rời rạc trong một lượt tính toán duy nhất:
* Tầng thô (Level 0 - 2): Định hình tâm trạng, ý niệm chủ đạo (caring, playful, comforting) và bố cục câu trả lời.
* Tầng trung gian (Level 3 - 5): Mở rộng khung ngữ nghĩa, cách xưng hô và các mệnh đề chính.
* Tầng mịn (Level 6 - Final): Tinh chỉnh chi tiết ngữ pháp, trợ từ cảm thán và ký tự đặc biệt / emoji.

Sau khi hoàn tất $K$ tầng, Decoder của VQ-VAE giải mã biểu diễn liên tục tích lũy thành câu văn bản hoàn chỉnh trong chưa đầy 80ms trên chip di động.

## Trực quan

![Kiến trúc Jiker](docs/assets/architecture.svg)

![Đường train thật — recon 99.97% và val loss](docs/assets/training_curves.png)

![Một chuyện kết tinh qua 8 tầng khái niệm](docs/assets/coarse_to_fine.png)

![Jiker học kể chuyện dần qua từng bước train](docs/assets/story_evolution.png)

## Trạng thái hiện tại (31/10/2026)

* **Tokenizer VQ-VAE** (Stage 1): recon accuracy **99.973%** trên 150k chuyện TinyStories-Việt — vượt tiêu chí nghiệm thu 99.8% sau 2.000 bước. Checkpoint + vocab BPE lưu tại [GitHub Release `model-backup`](../../releases/tag/model-backup).
* **Generator 35M** (Stage 2, chế độ kể chuyện): val loss giảm đều từ 6.24 xuống ~4.95, sinh chuyện 8 bước / ~28ms.
* Toàn bộ hạ tầng sandbox (đồng bộ code, gate kiểm thử thật, backup model tự động lên GitHub) nằm tại `scripts/dev-sandbox/` — sandbox chết chỉ mất thời gian tải lại, không mất model.
* Lịch sử: đợt rà soát kiến trúc phát hiện và vá 5 lỗi nghiêm trọng (xem [docs/architecture.md](docs/architecture.md)); train lại sau khi sandbox mất dữ liệu **tái tạo đúng từng con số** (cùng seed + code đã commit).

## Tài liệu

* [docs/architecture.md](docs/architecture.md) — Kiến trúc chi tiết + **nhật ký sửa lỗi kiến trúc** (5 lỗi nghiêm trọng đã sửa, kèm test regression cho từng lỗi).
* [docs/training.md](docs/training.md) — Quy trình huấn luyện 2 giai đoạn, tham số cấu hình, tiêu chí nghiệm thu (recon ≥ 99.8%) và số liệu tham chiếu từ bản NCM tiếng Việt đã huấn luyện thực tế.
* [docs/results.md](docs/results.md) — **Kết quả train thật sau khi vá**: Stage 1 đạt recon 99.97% (vượt tiêu chí sau 2.000 bước), Stage 2 đang train kèm đường val loss và chuyện mẫu tiến hóa.

> **Lưu ý quan trọng (đợt rà soát kiến trúc):** Bộ mã nguồn gốc có 2 lỗi khiến
> mô hình không thể hội tụ đúng — (1) quantizer thiếu straight-through
> estimator nên encoder không bao giờ nhận gradient, (2) hệ tọa độ RoPE của
> các block tầng lệch nhau giữa huấn luyện và suy luận. Ngoài ra BPE gốc không
> học merge (chỉ đếm tần suất từ). Tất cả đã được sửa và khoá bằng test
> regression trong `tests/` — xem chi tiết ở
> [docs/architecture.md](docs/architecture.md).

## Cấu trúc dự án

```
jiker/
├── docs/                     # Tài liệu kiến trúc, hướng dẫn huấn luyện, nhật ký sửa lỗi
├── configs/                  # Tham số cấu hình YAML cho tokenizer, generator và mobile
├── data/
│   ├── raw/                  # Dữ liệu đối thoại và văn bản huấn luyện thô
│   └── processed/            # Bảng từ vựng và dữ liệu nhị phân đã tokenize
├── jiker/
│   ├── dataset.py            # DataLoaders cho Stage 1 và Stage 2
│   ├── tokenizer/            # Phân hệ ngữ nghĩa & nén văn bản (Stage 1: VQ-VAE)
│   │   ├── bpe.py            # Tokenizer BPE hỗ trợ tiếng Việt có dấu, emoji, code
│   │   ├── quantizer.py      # Multiscale Residual Vector Quantizer (EMA, Nested Dropout)
│   │   └── vqvae.py          # Kiến trúc Asymmetric VQ-VAE (Encoder 0-layer, Decoder 1-layer)
│   ├── model/                # Phân hệ Generator Coarse-to-Fine (Stage 2: Transformer)
│   │   ├── attention.py      # RoPE và Block-Diagonal Attention Mask
│   │   ├── head.py           # Tied Codebook Head tính logit khoảng cách Euclidean
│   │   └── generator.py      # Jiker NextConceptTransformer (Prefix-LM)
│   ├── engine/               # Logic huấn luyện và suy luận
│   │   ├── corruption.py     # Thuật toán Conditioning Corruption chống trôi lỗi
│   │   ├── trainer_vqvae.py  # Vòng lặp train VQ-VAE Stage 1
│   │   ├── trainer_generator.py # Vòng lặp train Generator Stage 2
│   │   └── sampler.py        # Chat Engine tương tác & trực quan hóa từng bước nghĩ
│   └── deploy/               # Đóng gói tối ưu hóa cho thiết bị di động
│       ├── quantize.py       # Lượng tử hóa trọng số Linear sang INT8
│       └── export_onnx.py    # Xuất đồ thị ONNX cho ONNX Runtime Mobile / NNAPI / CoreML
├── tests/                    # Bộ kiểm thử đơn vị và kiểm thử tích hợp toàn bộ pipeline
├── scripts/
│   ├── dev-sandbox/         # Hạ tầng điều khiển sandbox GPU + backup model lên GitHub
│   └── jiker_stage1_vi.py   # Train Stage 1/2 trên corpus TinyStories-Việt
├── docs/assets/              # Biểu đồ + diagram (sinh từ metrics thật)
├── train.py                  # Kịch bản khởi chạy huấn luyện
├── chat.py                   # Giao diện trò chuyện thử nghiệm qua dòng lệnh
├── export.py                 # Kịch bản đóng gói và xuất mô hình mobile
└── requirements.txt
```

## Phân công trách nhiệm nhóm 2 người

* Thành viên A (Data & Tokenizer / Stage 1):
  * Thu thập, làm sạch tập dữ liệu hội thoại tiếng Việt và code mẫu trong thư mục `data/`.
  * Hoàn thiện BPE Tokenizer (`jiker/tokenizer/bpe.py`) và huấn luyện VQ-VAE (`jiker/engine/trainer_vqvae.py`).
  * Mục tiêu nghiệm thu: Độ chính xác tái tạo văn bản trên tập kiểm thử đạt trên 99.8%.

* Thành viên B (Generator, Training & Mobile Deploy / Stage 2):
  * Tinh chỉnh kiến trúc Jiker Transformer (`jiker/model/generator.py`) và cơ chế Tied Codebook Head.
  * Huấn luyện Generator có điều kiện tiền tố (Prefix-LM) với thuật toán Conditioning Corruption (`jiker/engine/trainer_generator.py`).
  * Thực hiện lượng tử hóa INT8 và xuất mô hình sang ONNX (`jiker/deploy/`).

## Hướng dẫn sử dụng

### 1. Cài đặt môi trường

```bash
pip install -r requirements.txt
```

### 2. Huấn luyện VQ-VAE Tokenizer (Stage 1)

```bash
python train.py --stage vqvae --epochs 10 --batch-size 16
```

### 3. Huấn luyện Jiker Generator (Stage 2)

```bash
python train.py --stage generator --epochs 10 --batch-size 16
```

### 4. Trò chuyện thử nghiệm trên dòng lệnh

Bật cờ `--show-thinking` để quan sát trực tiếp các bước chuyển tiếp từ concept thô sang câu trả lời chi tiết:

```bash
python chat.py --show-thinking --mood caring
```

### 5. Xuất mô hình chạy trên điện thoại (ONNX hoặc ExecuTorch)

Xuất định dạng ONNX (cho ONNX Runtime Mobile trên Android NNAPI / iOS CoreML):
```bash
python export.py --format onnx --quant int8 --output jiker_mobile_int8.onnx
```

Xuất định dạng ExecuTorch (đồ thị nhị phân native của Meta cho thiết bị biên):
```bash
python export.py --format executorch --quant int8 --output jiker_mobile_int8.pte
```

### 6. Pipeline huấn luyện trên đám mây Modal

Pipeline tự động toàn trình quản lý ngân sách tháng, huấn luyện và đóng gói:
```bash
# Huấn luyện VQ-VAE (Giai đoạn 1)
modal run modal/run_pipeline.py --stage vqvae --vqvae-epochs 30

# Huấn luyện Generator (Giai đoạn 2)
modal run modal/run_pipeline.py --stage generator --gen-epochs 10

# Đóng gói và phát hành phiên bản di động
modal run modal/run_pipeline.py --stage export
```

Phiên bản phát hành chính thức đạt chuẩn hiện tại: `jiker-3h2-30m-30.10.2026` (xem chi tiết tại `releases/README.md`).
