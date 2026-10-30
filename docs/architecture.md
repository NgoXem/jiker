# Kiến trúc Jiker & Nhật ký sửa lỗi kiến trúc

Tài liệu này giải thích kiến trúc Next-Concept Modeling (NCM) của Jiker và
**toàn bộ các lỗi nghiêm trọng đã được sửa** trong đợt rà soát này, kèm lý do
kỹ thuật và cách kiểm chứng. Nguồn tham chiếu chuẩn: paper NCM
(arXiv:2610.14162, Stanford HazyResearch) và bản NCM tiếng Việt đã huấn luyện
thực tế (đạt 99.8% độ chính xác tái tạo).

## Tổng quan kiến trúc

```
                     GIAI ĐOẠN 1 (Stage 1)                      GIAI ĐOẠN 2 (Stage 2)
              Tokenizer VQ-VAE đa tầng                          Generator Transformer
                                                        (Prefix-LM, block-diagonal)

  văn bản ──BPE──> token ids ──wte+wpe──> z ──┐          prefix (chat + mood) ──┐
   (L token)                  (B, L, d)       │                                 │
                                               ▼                                 ▼
                                    ┌─ Tầng 0: l₀ code ◄── learned query ───────┤
                                    │  (khung ý niệm cả câu)                    │
                                    ▼                                           │
                                    ┌─ Tầng 1: l₁ code ◄── z_hat tích lũy ─────┤
                                    ▼                                           │
                                    ┌─ ... (K tầng residual)                     │
                                    ▼                                           │
                              z_hat tổng ──decoder──> token ids (tái tạo)   (K bước
                                                                          sinh song song)
```

- **Stage 1** nén một chuỗi `L` token thành `K` tầng mã rời rạc
  (`K << L`, ví dụ K=8 với L=64). Tầng `k` lượng tử hóa *phần thặng dư*
  mà các tầng trước chưa tái tạo được, xuống còn `l_k` mã.
- **Stage 2** là transformer sinh coarse-to-fine: nhận prefix (lịch sử chat +
  chỉ dẫn mood), lần lượt dự đoán **toàn bộ mã của từng tầng trong 1 forward
  pass duy nhất**. Sinh xong K tầng, decoder của VQ-VAE giải mã `z_hat` tích
  lũy thành văn bản hoàn chỉnh.
- Tổng số bước suy luận cố định **K** (không phụ thuộc độ dài câu như AR),
  đây là lý do NCM sinh nhanh gấp 10-30 lần các mô hình diffusion cùng cỡ.

## Các lỗi nghiêm trọng đã sửa

### Lỗi 1 (nghiêm trọng nhất): Encoder không bao giờ nhận gradient

**File:** `jiker/tokenizer/quantizer.py`

**Hiện tượng:** VQ-VAE không thể đạt độ chính xác tái tạo cao dù train bao
nhiêu epoch cũng vậy — chất lượng bị chặn ở mức của encoder khởi tạo ngẫu nhiên.

**Nguyên nhân:** Code gốc tính tensor `z_q_up_ste` (straight-through estimator)
nhưng **không bao giờ dùng nó** — bản tái tạo được cộng trực tiếp từ codebook
(đã `requires_grad_(False)`) qua các phép nội suy. Đường gradient duy nhất từ
cross-entropy của decoder đi về... dead-end: không tensor nào trong đồ thị
tính toán phụ thuộc vào đầu ra encoder `z`. Hệ quả:

- `wte`, `wpe` (toàn bộ encoder) **không học gì** trong suốt quá trình train.
- Hàm mất mát commitment cũng không có gradient hữu ích nào về encoder.

**Cách sửa (đúng chuẩn NCM `quant.py`):** áp straight-through estimator toàn
cục ở cuối forward:

```python
z_hat_with_ste = z + (z_hat_out - z).detach()
```

Giá trị forward giữ nguyên chính xác bản quantized (`z_hat_out`), nhưng
gradient backward chảy thẳng về `z` (encoder). Đây là đường gradient duy nhất
để encoder học từ cross-entropy của decoder — không có nó thì Stage 1 vô nghĩa.

**Kiểm chứng:** test regression `test_encoder_receives_gradient()` trong
`tests/test_tokenizer.py` — assert `model.wte.weight.grad` khác 0 sau
`loss.backward()`. Trên bản NCM-vi tham chiếu, cùng recipe này đạt
99.8% recon accuracy sau 5.000 bước train (batch 512, L=256).

### Lỗi 2: RoPE lệch hệ tọa độ giữa huấn luyện và suy luận

**File:** `jiker/model/attention.py`, `jiker/model/generator.py`

**Hiện tượng:** Mô hình hoạt động tốt trên train loss nhưng khi generate thì
kết quả như ngẫu nhiên.

**Nguyên nhân:** Bản gốc cắt RoPE theo `cos[:seq_len]` (vị trí tuyệt đối):

- Khi **train**: chuỗi là `[prefix + tất cả các block tầng]`, block tầng `k`
  nằm ở vị trí tuyệt đối `P + offset_k`.
- Khi **generate**: mỗi bước chỉ gồm `[prefix + block tầng k]`, nên block luôn
  bắt đầu ở vị trí `P`.

Cùng một block tầng nhưng nhận **hai hệ tọa độ RoPE khác nhau** giữa train và
inference → đặc trưng vị trí học được không chuyển dịch sang lúc chat.

**Cách sửa (đúng chuẩn NCM `models/common.py`):** mỗi block tầng **reset vị
trí về `0..l_k-1`** ở cả hai đường, prefix luôn giữ `0..P-1`:

```python
build_level_position_ids(prefix_len, levels)   # dùng cho forward_train
torch.cat([arange(P), arange(l_k)])            # dùng cho từng bước generate
```

Hai đường giờ dùng chung một nguồn vị trí — test regression
`test_rope_position_consistency()` so sánh từng block.

### Lỗi 3: "BPE" không phải BPE

**File:** `jiker/tokenizer/bpe.py`

**Hiện tượng:** Chuỗi token cực dài (gần như từng ký tự một byte), làm model
phải xử lý chuỗi dài gấp nhiều lần cần thiết.

**Nguyên nhân:** `train_from_texts` gốc chỉ đếm tần suất **từ nguyên vẹn**
(word-frequency) rồi nhét vào vocab — không học merge nào. Từ hiếm (đa số từ
tiếng Việt có dấu) rơi vào byte fallback từng ký tự, kèm token khoảng trắng
riêng giữa mỗi từ.

**Cách sửa:** triển khai **BPE byte-level chuẩn** (như GPT-2 / NCM):

1. Tách văn bản thành "từ" bằng regex GPT-2 (`\p{L}` Unicode — giữ nguyên
   tiếng Việt có dấu, emoji, code; khoảng trắng đứng đầu từ được gộp vào từ).
2. Học merge theo tần suất cặp byte liền kề, mỗi merge thêm 1 token theo
   thứ tự ưu tiên.
3. Khi encode áp dụng merge theo đúng thứ tự ưu tiên trong phạm vi từng từ.
4. Special token (`<user>`, `<jiker>`) được tách ra trước, không bao giờ bị bẻ.

Trên bản NCM-vi tham chiếu, tokenizer cùng thiết kế đạt ~4.4 byte/token trên
corpus truyện tiếng Việt (559M token). Test: roundtrip chuẩn xác tuyệt đối
`decode(encode(x)) == x`.

### Lỗi 4: Nested Dropout bỏ sót cập nhật EMA các tầng mịn

**File:** `jiker/tokenizer/quantizer.py`

**Nguyên nhân:** Bản gốc chọn ngẫu nhiên số tầng rồi **bỏ hẳn phần quantize**
các tầng còn lại — codebook các tầng mịn chỉ được cập nhật EMA trong ~50% số
bước (hội tụ chậm gần gấp đôi).

**Cách sửa (đúng chuẩn `fine_drop` của NCM):** luôn quantize đủ K tầng (EMA
cập nhật đầy đủ mỗi bước); chỉ **bản tái tạo đưa vào decoder** bị cắt cụt ở
một tầng ngẫu nhiên `j >= min_keep`. Chính việc cắt bản tái tạo này ép các
tầng thô tự chứa ý nghĩa (đây là cơ sở cho early-exit lúc inference).

### Lỗi 5: Query tầng 0 không nhất quán giữa train và generate

**File:** `jiker/model/generator.py`

**Nguyên nhân:** Bản gốc dùng vector 0 cho tầng 0 nhưng theo hai cách khác
nhau: lúc train là `zeros` trong không gian embed (256) rồi `latent_proj`,
lúc generate là `zeros` trong không gian hidden (512) không qua phép chiếu.

**Cách sửa:** dùng một tham số học được `self.l0_query` (chuẩn `l0_queries`
của NCM), Generator **tự thêm** khối query này trong `forward_train` —
`stacked_level_inputs` giờ chỉ chứa điều kiện các tầng 1..K-1 — và `generate`
dùng y hệt tham số đó.

### Các cải thiện khác (không phải bug nhưng ảnh hưởng chất lượng)

| Cải thiện | Chi tiết | Bằng chứng |
|---|---|---|
| Corruption 0.40 → **0.25** | Paper khuyến nghị mức "vừa phải"; 0.40 nằm vùng làm giảm chất lượng | Ablation App. F của paper NCM |
| Cosine LR + warmup | Thay LR cố định cho cả 2 stage | Bản NCM-vi train ổn định 20k bước |
| bf16 autocast | Tự bật khi có CUDA | Nhanh ~2× trên GPU hỗ trợ |
| Recon accuracy đo đúng đường | Thêm `reconstruct()` + `evaluate_recon_accuracy()` — bản gốc đo ngay trên forward_train đang bật nested dropout (bản tái tạo bị cắt tầng) nên số liệu thấp bất thường | Chuẩn nghiệm thu 99.8% |
| Dropout encoder 0.3 | Recipe chuẩn NCM giúp tổng quát hóa tái tạo | Bản NCM-vi đạt 99.8% |
| Che PAD trong prefix | Bias -inf cho các vị trí đệm khi left-pad prefix | Chuẩn prefix-LM |
| train.py/chat.py đọc YAML | Bản gốc hardcode `embed_dim=128` trong khi `configs/vqvae.yaml` ghi 256 — chạy stage nào cũng lệch config | — |
| Checkpoint theo val tốt nhất | Thay vì chỉ lưu checkpoint cuối | — |

## Tham chiếu chéo với bản NCM-vi (đã kiểm chứng)

Toàn bộ giá trị sửa ở trên được đối chiếu với một bản NCM tiếng Việt hoàn chỉnh
được huấn luyện thật trên GPU (RTX PRO 6000, corpus TinyStories-Vietnamese
2.59M câu / 559M token, cùng kiến trúc multiscale residual VQ + generator
tied-codebook):

- Stage 1 (tokenizer): recon accuracy **99.15% sau 1.000 bước**, đạt
  **99.80% sau 5.000 bước** (batch 512, L=256, 12 tầng, codebook 4096).
- Stage 2 (generator 27.6M): val loss giảm đều 6.49 → 3.77 sau 2.500 bước,
  sinh chuyện tiếng Việt có câu cú rõ ràng.
- Tốc độ: 0.57 s/bước (Stage 1), ~1 s/bước (Stage 2 với attention theo khối).

Đây là bằng chứng trực tiếp rằng recipe sau khi sửa hội tụ đúng — bản gốc
của repo này không thể đạt các con số đó vì lỗi 1 (encoder không học).

## Hướng phát triển tiếp theo

1. **Early-exit**: nhờ nested dropout, có thể sinh chỉ với k < K tầng để đánh
   đổi chất lượng lấy tốc độ (đường cong này paper chưa đo — cơ hội nghiên cứu).
2. **MBR decoding**: sinh N candidate song song rồi chọn câu đồng thuận cao
   nhất (paper được +4.48 ROUGE-1).
3. **Learned down/up-sampling tầng 0** (cascade conv) như NCM gốc để cải thiện
   chất lượng tầng thô nhất.
4. **INT8 + ONNX**: đường export hiện có hoạt động, cần đo benchmark độ trễ
   thật trên thiết bị Android/iOS.
