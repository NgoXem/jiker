# dev-sandbox — hạ tầng chạy lệnh trên sandbox GPU từ máy local

Bộ script này điều khiển sandbox GPU (nơi có torch + checkpoints thật) từ
máy dev, cho gate kiểm thử thật và backup model lên GitHub.

## Biến môi trường bắt buộc

| Biến | Ý nghĩa |
|---|---|
| `JK_URL` | URL notebook marimo trên sandbox (vd `https://sb-xxxx.sb.molab.run/`) |
| `JK_TOKEN` | token auth của notebook (lấy từ lệnh tạo sandbox) |
| `GH_TOKEN` | (chỉ backup_to_github.py) GitHub token có quyền ghi repo |

**Không commit token vào repo** — token sống trong môi trường máy bạn.

## Các script

- `sandbox_cmd.sh <file.py>` — chạy 1 file python trên sandbox, cwd là
  bản sao repo tại `<workspace>/jiker/`. Exit code của file được truyền
  nguyên về (0 = thành công) — dùng làm gate kiểm thử.
- `sync_to_sandbox.sh` — tar repo `jiker/` (trừ .git/checkpoints) rồi
  giải nén đè lên bản sao trên sandbox. Không đụng `/marimo/jiker_run`
  (checkpoints + metrics).
- `run_tests.py` — chạy đủ 4 bộ test, exit 0 khi tất cả PASS (chạy qua
  `sandbox_cmd.sh`).
- `recovery_chain.py` — chạy TRÊN sandbox: Stage 1 xong tự nối Stage 2.
- `backup_to_github.py` — chạy TRÊN sandbox: upload checkpoints +
  metrics lên GitHub Release qua API (cần `GH_TOKEN`, `GH_REPO`).

## Quy ước đường dẫn

Các script `.sh` tính workspace là **thư mục cha của repo `jiker/`**
(script nằm tại `jiker/scripts/dev-sandbox/`, đi lên 3 tầng). Trên
sandbox, bản sao repo nằm tại `/marimo/jiker_dev/jiker` và dữ liệu
train tại `/marimo/jiker_run`.

## Luồng chuẩn (sau khi relaunch sandbox mất dữ liệu)

1. Tải lại corpus: `snapshot_download("nampdn-ai/tinystories-vietnamese")` về `/marimo/ncm_vi/raw`.
2. Đừng để chain chạy khi corpus rỗng (cache texts.json rỗng sẽ độc hại — xóa `/marimo/jiker_run` nếu nghi ngờ).
3. `recovery_chain.py` → Stage 1 (~30 phút) → Stage 2 (~85 phút).
4. `backup_to_github.py` — model lên GitHub ngay khi train xong để
   sandbox chết nữa không mất gì.
