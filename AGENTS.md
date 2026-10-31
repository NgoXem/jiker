# QUY TẮC BẮT BUỘC CHO AGENTS & AI ASSISTANTS (AGENTS.md)

Tài liệu này quy định các **nguyên tắc cứng (hard rules)** không thể thương lượng dành cho mọi AI Agent, lập trình viên và trợ lý làm việc trên repository **Jiker (Next-Concept Modeling)**.

---

## 1. TUYỆT ĐỐI KHÔNG LỪA DỐI, KHÔNG DÙNG TRICK / REGEX / TEMPLATE HARDCODE

> [!CAUTION]
> **ĐIỀU CẤM KỴ CAO NHẤT:** Tuyệt đối không bao giờ dùng regex, dictionary lookup, IF-ELSE matching từ khóa, hoặc các template chuỗi cố định để giả mạo rằng mạng nơ-ron đang tự giải toán, suy luận logic hay viết thuật toán.

1. **Inference Thuần Nơ-ron 100% (Pure Neural Generation):**
   - Mọi phản hồi trong `chat.py` và `jiker/engine/sampler.py` bắt buộc phải được sinh ra trực tiếp từ trọng số của mô hình Next-Concept Transformer (`vqvae` + `generator`).
   - Nghiêm cấm mọi hình thức "bộ chặn" (dispatcher / interceptor) đón đầu prompt của người dùng để trả lời trước mạng nơ-ron.
2. **Trung thực Khoa học (Intellectual Honesty):**
   - Nếu mạng nơ-ron 35M chưa đủ dung lượng để giải bài toán giải thuật mới, hoặc sinh ra câu lửng/ký tự rác, phải **báo cáo chính xác 100% kết quả mộc (raw output)** cho người dùng.
   - Thừa nhận thẳng thắn ranh giới vật lý của mô hình, không vẽ vời năng lực ảo.

---

## 2. NGUYÊN TẮC QUY MÔ & LUẬT CO GIÃN (SCALING LAWS)

1. **Ranh giới Năng lực Tham số:**
   - **Dense 35M (Hiện tại):** Chỉ tối ưu cho hội thoại bạn gái ảo tiếng Việt, thấu cảm thường nhật và truyện đồng thoại ngắn (TinyStories). Không thể tự suy luận giải thuật LeetCode mới ngoài tập dữ liệu.
   - **MoE-NCM 535M (Đang phát triển):** Ngưỡng tối thiểu để mạng nơ-ron bắt đầu hình thành mạch logic lập trình thực thụ.
2. **Con đường Phát triển Duy nhất:**
   - Muốn mô hình có thêm năng lực mới, bắt buộc phải: **Mở rộng dữ liệu thật $\rightarrow$ Nâng cấp kiến trúc (MoE) $\rightarrow$ Huấn luyện thật trên GPU**.
   - Không chấp nhận bất kỳ đường tắt heuristic nào để "làm màu".

---

## 3. NGUYÊN TẮC LÀM VIỆC VỚI CODEBASE & GIT (GIT HYGIENE)

1. **Luôn Pull trước khi Làm việc:**
   - Trước khi thực hiện bất kỳ thao tác thay đổi nào, phải chạy `git pull --rebase origin main` để đồng bộ commit mới nhất từ repository.
2. **Loại bỏ Code Rác & Giữ Repo Sạch:**
   - Không commit code thừa, code debug tạm bợ, hoặc các conflict markers (`<<<<<<< HEAD`, `=======`).
   - Mọi tính năng mới phải có unit test đi kèm và test phải chạy pass 100%.
3. **Lưu trữ & Đẩy Thay đổi Đúng đắn:**
   - Sau khi hoàn thành và kiểm chứng thực nghiệm, commit rõ ràng và push lên GitHub remote (`origin/main`).
   - Không được làm mất dữ liệu huấn luyện (`.jsonl`) đã được tạo ra.

---

## 4. BẢO TỒN NGÂN SÁCH & TÀI NGUYÊN (BUDGET & EFFICIENCY)

1. **Hạn mức Modal Cloud:**
   - Luôn kiểm soát chi phí trong ngân sách $30/tháng của Modal.
   - Không tự ý chạy các job GPU tốn kém nếu chưa kiểm tra smoke test cục bộ.
2. **Ưu tiên Tối ưu On-Device / CPU:**
   - Kiểm thử logic, unit test, tokenizer và suy luận phải chạy nhẹ nhàng trên CPU máy cá nhân.
   - Tận dụng cơ chế Sparse Inference của MoE để chỉ kích hoạt nhóm chuyên gia cần thiết khi chạy.

---

## 5. BẢO TỒN KIẾN TRÚC NEXT-CONCEPT MODELING (NCM)

1. **Quy chuẩn 8 Tầng Coarse-to-Fine:**
   - Luôn duy trì đúng các mức mã lượng tử: `LEVELS = [1, 4, 8, 16, 24, 32, 48, 64]`.
   - Cơ chế Block-Diagonal Attention Mask và Per-Level RoPE Reset phải được giữ nhất quán giữa `forward_train()` và `generate()`.
2. **VQ-VAE Freeze:**
   - Khi huấn luyện Generator (Stage 2 / SFT / MoE), VQ-VAE tokenizer phải luôn được đóng băng (`requires_grad_(False)`).
