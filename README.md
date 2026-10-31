# Jiker: Coarse-to-Fine Conversational & Reasoning AI for Mobile

Jiker là kiến trúc mô hình sinh văn bản Coarse-to-Fine (từ ý niệm đến chi tiết) được phát triển dựa trên nguyên lý Next-Concept Modeling (NCM) từ nhóm nghiên cứu Đại học Stanford và Together AI. Mô hình hướng tới mục tiêu đồng hành, trò chuyện văn bản tự nhiên như người bạn gái và hỗ trợ suy luận/lập trình cơ bản, tối ưu hóa để chạy offline mượt mà trên thiết bị di động (Android / iOS).

## Điểm cốt lõi về kiến trúc

Khác với các mô hình Autoregressive (như GPT, Llama) sinh tuần tự từng từ một ($L$ bước lặp), Jiker nén chuỗi phản hồi thành phân cấp $K$ tầng mã rời rạc ($K \ll L$, thông thường $K = 8$ hoặc $12$ bước) thông qua bộ mã hóa lượng tử hóa vector thặng dư đa tỉ lệ (Multiscale Residual VQ-VAE).

Ở mỗi tầng, Jiker dự đoán song song toàn bộ các mã rời rạc trong một lượt tính toán duy nhất:
* Tầng thô (Level 0 - 2): Định hình tâm trạng, ý niệm chủ đạo (caring, playful, comforting) và bố cục câu trả lời.
* Tầng trung gian (Level 3 - 5): Mở rộng khung ngữ nghĩa, cách xưng hô và các mệnh đề chính.
* Tầng mịn (Level 6 - Final): Tinh chỉnh chi tiết ngữ pháp, trợ từ cảm thán và ký tự đặc biệt / emoji.

Sau khi hoàn tất $K$ tầng, Decoder của VQ-VAE giải mã biểu diễn liên tục tích lũy thành câu văn bản hoàn chỉnh trong chưa đầy 80ms trên chip di động.

## MoE-NCM: Mixture of Experts (đóng góp mới)

Jiker mở rộng NCM với **MoE-NCM** — kết hợp Mixture of Experts với coarse-to-fine:

* **40 experts** (top-4 routing) thay cho MLP duy nhất trong mỗi transformer block
* **Level-Aware Routing**: Router nhận thêm level embedding → mỗi tầng (thô/mịn) route tới experts khác nhau
* **Layer sâu** (0-2): dùng 38-40/40 experts (xử lý chung) → **Layer ngoài** (3-11): chuyên hóa chỉ 10-19/40 experts
* **5 NaN safeguards**: router z-loss (ST-MoE), expert clamp ±10, epsilon load balance, fp32 weighted sum, gradient clip

| | Dense 35M | MoE 535M |
|---|---|---|
| Total params | 35M | **535M** |
| Active/token | 35M (100%) | **102M (19%)** |
| INT8 size | 35 MB | **535 MB** |
| Val loss (10k steps) | 4.950 | **5.368** |
| Tokens thấy | 480k (B=32) | **80k (B=8)** |
| Val / tokens thấy | ~10.3/M | **~67.1/M** (hiệu quả 6.5×) |

Scale tiếp: 1B (16 layers, expert_dim 512) → 1.08B total, 173M active/token (16%).

## Trực quan

![Kiến trúc Jiker](docs/assets/architecture.svg)

![Pipeline 5 giai đoạn](docs/assets/pipeline_progress.png)

![Đường train — recon 99.97% và val loss](docs/assets/training_curves.png)

![Coarse-to-fine](docs/assets/coarse_to_fine.png)

![Jiker học kể chuyện dần](docs/assets/story_evolution.png)

![SFT chat + multi-task val](docs/assets/sft_dialogue.png)

![INT8 optimization](docs/assets/int8_optimization.png)

## Trạng thái hiện tại (31/10/2026)

* **Tokenizer VQ-VAE** (Stage 1): recon accuracy **99.973%** trên 150k chuyện TinyStories-Việt — vượt tiêu chí nghiệm thu 99.8%.
* **Dense 35M** (Stage 2, kể chuyện): val loss **4.946** — sinh chuyện 8 bước / ~28ms.
* **SFT Chat** (Stage 3, hội thoại người yêu): dialogue val **0.741** — model trả lời đúng chất "anh/em", cách xưng hô, từ cảm thán.
* **Multi-task SFT** (Stage 4, hội thoại + toán + code): dialogue **0.741**. Toán học không hoạt động (giới hạn kiến trúc NCM).
* **INT8 + ONNX** (Stage 5, deploy): 35MB INT8 (giảm 80%), val loss chỉ tăng 0.5%.
* **MoE-NCM 535M** (Stage 6, kiến trúc mới): val loss **5.368** (10k bước, 50 phút, 0 NaN, 0 dead experts). Expert specialization: layer sâu dùng 38-40/40, layer ngoài chuyên hóa 10-19/40.
* Toàn bộ hạ tầng sandbox tại `scripts/dev-sandbox/` — đồng bộ code, gate kiểm thử thật, backup tự động.
* **Scale path**: 535M (hoàn thành) → 1B (sẵn sàng config `configs/moe_1b.yaml`) → 3.6B (cần data + multi-GPU).

## Giới hạn kiến trúc NCM

**NCM không hợp cho arithmetic chính xác** (cộng, trừ, nhân, chia):

1. **VQ-VAE nén số thành mã rời rạc** — "42" thành 1 code trong codebook, mất từng chữ số riêng biệt. Model không "nhìn" 4 và 2 tách biệt.
2. **Coarse-to-fine tối ưu cho ngôn ngữ tự nhiên** — tầng thô nắm khung câu, tầng mịn đi chi tiết. Tốt cho *"Thương anh quá!"*, tệ cho *"7×8=56"* cần chính xác từng token.
3. **35M params** không đủ capacity cho symbolic reasoning.

**Giải pháp thực tế**: intent classification ("đây là câu hỏi toán") → route sang calculator → NCM sinh câu trả lời có cảm xúc từ kết quả (ví dụ: nhận "56" → *"7 nhân 8 bằng 56 nè anh, dễ ợt mà!"*). Cách này chính xác 100% + giữ tính cách.

## Tài liệu

* [docs/architecture.md](docs/architecture.md) — Kiến trúc chi tiết + **nhật ký sửa lỗi kiến trúc** (5 lỗi nghiêm trọng đã sửa, kèm test regression cho từng lỗi).
* [docs/training.md](docs/training.md) — Quy trình huấn luyện 2 giai đoạn, tham số cấu hình, tiêu chí nghiệm thu (recon ≥ 99.8%) và số liệu tham chiếu từ bản NCM tiếng Việt đã huấn luyện thực tế.
* [docs/results.md](docs/results.md) — **Kết quả train thật đầy đủ**: Stage 1 (99.97%), Stage 2 (4.946), SFT chat (0.741), multi-task, INT8/ONNX, và phân tích giới hạn toán học.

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
│   │   ├── generator.py      # Jiker NextConceptTransformer (Prefix-LM)
│   │   ├── moe.py             # MoE Layer: 40 experts, top-4, level-aware, NaN safeguards
│   │   └── moe_generator.py   # MoE-NCM Generator (535M-1B, sparse inference)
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
│   ├── jiker_stage1_vi.py   # Train Stage 1 (tokenizer)
│   ├── jiker_stage2_vi.py   # Train Stage 2 (generator story-mode)
│   ├── jiker_sft_vi.py      # SFT hội thoại "người yêu ảo"
│   ├── jiker_moe_train.py   # Train MoE-NCM (535M, sparse, level-aware)
│   ├── test_moe_500m.py     # Test MoE: build + NaN + speed + expert balance
│   ├── moe_smoke.py          # Smoke test MoE: sinh chuyện từ checkpoint
│   ├── gen_multitask_data.py # Generate data toán/logic/code tiếng Việt
│   └── post_training_opt.py # INT8 quantization + ONNX export + benchmark
├── configs/
│   ├── vqvae.yaml            # Stage 1 config
│   ├── generator.yaml         # Stage 2 config (dense)
│   ├── moe_1b.yaml           # MoE-NCM 1B config (scale path)
│   └── mobile.yaml           # Mobile deploy config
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

Tải bộ checkpoint SFT bạn gái đã huấn luyện sẵn:
```bash
gh release download model-backup --dir checkpoints/ -p "*.pt" -p "vocab.json"
```

Bật cờ `--show-thinking` để quan sát trực tiếp các bước chuyển tiếp từ concept thô sang câu trả lời chi tiết:

```bash
# Trò chuyện tương tác trực tiếp
python chat.py --show-thinking --mood caring

# Thử nhanh một câu prompt
python chat.py --prompt "Hôm nay em ăn gì chưa?" --mood caring --show-thinking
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
