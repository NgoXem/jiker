"""
Jiker Stage 1 - Huấn luyện VQ-VAE Tokenizer trên corpus tiếng Việt thật.

Nguồn dữ liệu: TinyStories-Vietnamese (2.59 triệu chuyện, đã tải sẵn trên
sandbox tại /marimo/ncm_vi/raw). Dùng lại toàn bộ code ĐÃ SỬA của jiker
(/marimo/jiker_dev/jiker) - đây chính là lần train thật đầu tiên xác nhận
architecture sau khi vá 5 lỗi.

Sản phẩm:
  /marimo/jiker_run/bpe/vocab.json          - từ vựng BPE (format jiker)
  /marimo/jiker_run/ckpt/tokenizer_best.pt - checkpoint tốt nhất theo val
  /marimo/jiker_run/metrics_stage1.jsonl   - log chỉ số
"""

import json
import math
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/marimo/jiker_dev/jiker")
from jiker.tokenizer.bpe import VietnameseBPETokenizer
from jiker.tokenizer.vqvae import MultiscaleVQVAE
from jiker.engine.trainer_vqvae import evaluate_recon_accuracy

# ------------------------------------------------------------------ #
# Cấu hình
# ------------------------------------------------------------------ #
RAW_DIR = "/marimo/ncm_vi/raw"
OUT = "/marimo/jiker_run"
CTX = 64                       # L: độ dài block (theo configs/vqvae.yaml)
LEVELS = [1, 4, 8, 16, 24, 32, 48, 64]
EMBED_DIM = 256
CODEBOOK = 2048
NESTED_DROPOUT = 0.5
EMA_DECAY = 0.99

BPE_STORIES = 20_000           # số chuyện dùng để học BPE
TRAIN_STORIES = 150_000
VAL_STORIES = 2_000
BATCH = 512
TOTAL_STEPS = 15_000
WARMUP = 500
LR, LR_MIN = 3e-4, 3e-5
VAL_EVERY = 1_000
CKPT_EVERY = 1_000

for d in (f"{OUT}/ckpt", f"{OUT}/bpe", f"{OUT}/logs"):
    os.makedirs(d, exist_ok=True)

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

torch.manual_seed(1337)
np.random.seed(1337)
torch.backends.cuda.matmul.allow_tf32 = True
dev = "cuda"

# ------------------------------------------------------------------ #
# 1. Đọc corpus
# ------------------------------------------------------------------ #
if os.path.exists(f"{OUT}/texts.json"):
    texts = json.load(open(f"{OUT}/texts.json", encoding="utf-8"))
    log(f"loaded cached texts: {len(texts)}")
else:
    stories = []
    for f in sorted(os.listdir(RAW_DIR)):
        if not f.endswith(".parquet"):
            continue
        pf = pq.ParquetFile(os.path.join(RAW_DIR, f))
        for batch in pf.iter_batches(batch_size=65_536, columns=["vi"]):
            stories.extend(v.as_py() for v in batch.column(0))
        if len(stories) >= TRAIN_STORIES + VAL_STORIES + 20_000:
            break
    log(f"read {len(stories)} raw stories")

    seen, texts = set(), []
    for s in stories:
        if not isinstance(s, str):
            continue
        s = " ".join(s.split())
        if len(s) < 30:
            continue
        h = hash(s)
        if h in seen:
            continue
        seen.add(h)
        texts.append(s)
        if len(texts) >= TRAIN_STORIES + VAL_STORIES:
            break
    json.dump(texts, open(f"{OUT}/texts.json", "w", encoding="utf-8"))
    log(f"clean+dedup: {len(texts)} stories")

train_texts = texts[:-VAL_STORIES]
val_texts = texts[-VAL_STORIES:]
log(f"train {len(train_texts)}, val {len(val_texts)}")

# ------------------------------------------------------------------ #
# 2. BPE byte-level (code jiker đã sửa)
# ------------------------------------------------------------------ #
vocab_path = f"{OUT}/bpe/vocab.json"
if os.path.exists(vocab_path):
    tok = VietnameseBPETokenizer(vocab_path)
    log(f"BPE loaded: {len(tok)} tokens")
else:
    tok = VietnameseBPETokenizer()
    log("training BPE merges (co the mat vai phut)...")
    tok.train_from_texts(train_texts[:BPE_STORIES], target_vocab_size=2048)
    tok.save(vocab_path)
    log(f"BPE trained: {len(tok)} tokens -> {vocab_path}")

# Mã hóa hàng loạt với cache theo từ (từ vựng truyện lặp lại nhiều)
_word_cache = {}
def encode_fast(text):
    import regex as _re
    from jiker.tokenizer.bpe import _GPT2_SPLIT_PATTERN
    ids = []
    for word in _re.findall(_GPT2_SPLIT_PATTERN, text):
        got = _word_cache.get(word)
        if got is None:
            got = tok._bpe_encode_word(word)
            _word_cache[word] = got
        ids.extend(got)
    ids.append(tok.eos_token_id)
    return ids

def stream_of(texts):
    out = []
    for t in texts:
        out.extend(encode_fast(t))
    return out

if os.path.exists(f"{OUT}/train_stream.npy"):
    train_stream = np.load(f"{OUT}/train_stream.npy")
    val_stream = np.load(f"{OUT}/val_stream.npy")
    log(f"streams loaded: train {len(train_stream)/1e6:.1f}M, val {len(val_stream)/1e6:.2f}M tokens")
else:
    log("bulk-encoding (memoized)...")
    train_stream = np.array(stream_of(train_texts), dtype=np.uint16)
    val_stream = np.array(stream_of(val_texts), dtype=np.uint16)
    np.save(f"{OUT}/train_stream.npy", train_stream)
    np.save(f"{OUT}/val_stream.npy", val_stream)
    log(f"streams: train {len(train_stream)/1e6:.1f}M, val {len(val_stream)/1e6:.2f}M tokens")

n_train_blocks = len(train_stream) // CTX
n_val_blocks = min(len(val_stream) // CTX, 4096)
log(f"blocks: train {n_train_blocks}, val {n_val_blocks}")

train_blocks = train_stream[: n_train_blocks * CTX].reshape(n_train_blocks, CTX)
val_blocks = val_stream[: n_val_blocks * CTX].reshape(n_val_blocks, CTX)

class BlockDataset(Dataset):
    def __init__(self, arr):
        self.arr = arr
    def __len__(self):
        return len(self.arr)
    def __getitem__(self, i):
        return torch.from_numpy(self.arr[i].astype(np.int64))

train_loader = DataLoader(BlockDataset(train_blocks), batch_size=BATCH, shuffle=True,
                           num_workers=2, drop_last=True, pin_memory=True)
val_loader = DataLoader(BlockDataset(val_blocks), batch_size=BATCH, pin_memory=True)

# ------------------------------------------------------------------ #
# 3. VQ-VAE (code jiker đã sửa - có straight-through estimator)
# ------------------------------------------------------------------ #
model = MultiscaleVQVAE(
    vocab_size=len(tok),
    target_length=CTX,
    embed_dim=EMBED_DIM,
    levels=LEVELS,
    codebook_size=CODEBOOK,
    nested_dropout=NESTED_DROPOUT,
    ema_decay=EMA_DECAY,
).to(dev)
n_params = sum(p.numel() for p in model.parameters())
log(f"VQ-VAE params: {n_params/1e6:.2f}M | levels {LEVELS}")

opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

def lr_at(step):
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    p = (step - WARMUP) / max(1, TOTAL_STEPS - WARMUP)
    return LR_MIN + 0.5 * (LR - LR_MIN) * (1 + math.cos(math.pi * min(p, 1.0)))

start_step, best_acc = 0, -1.0
if os.path.exists(f"{OUT}/ckpt/stage1_latest.pt"):
    st = torch.load(f"{OUT}/ckpt/stage1_latest.pt", map_location=dev, weights_only=False)
    model.load_state_dict(st["model"])
    opt.load_state_dict(st["opt"])
    start_step, best_acc = st["step"], st.get("best_acc", -1.0)
    log(f"resumed from step {start_step}")

metrics = open(f"{OUT}/metrics_stage1.jsonl", "a")

def save_best():
    torch.save({
        "model_state_dict": model.state_dict(),
        "levels": model.levels,
        "vocab_size": model.vocab_size,
        "embed_dim": model.embed_dim,
        "codebook_size": model.vq.codebook_size,
    }, f"{OUT}/ckpt/tokenizer_best.pt")

# ------------------------------------------------------------------ #
# 4. Vòng huấn luyện
# ------------------------------------------------------------------ #
model.train()
run_ce = run_vq = 0.0
t_last = time.time()
step = start_step
done = False
while not done:
    for batch in train_loader:
        ids = batch.to(dev, non_blocking=True)
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, vq_loss, _ = model(ids)
            ce = F.cross_entropy(logits.view(-1, model.vocab_size), ids.view(-1))
            loss = ce + vq_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run_ce += ce.item()
        run_vq += vq_loss.item()
        step += 1

        if step % 100 == 0:
            dt = time.time() - t_last
            eta = dt / 100 * (TOTAL_STEPS - step) / 60
            log(f"step {step:6d}/{TOTAL_STEPS} ce {run_ce/100:.4f} vq {run_vq/100:.4f} "
                f"lr {lr:.2e} {100/dt:.2f} it/s eta {eta:.0f}m")
            metrics.write(json.dumps({"step": step, "ce": run_ce/100, "vq": run_vq/100}) + "\n")
            metrics.flush()
            run_ce = run_vq = 0.0
            t_last = time.time()

        if step % VAL_EVERY == 0 or step >= TOTAL_STEPS:
            acc = evaluate_recon_accuracy(model, tok, val_loader, dev)
            star = " ** best" if acc > best_acc else ""
            log(f"  VAL step {step}: recon acc {acc:.3f}%{star}")
            metrics.write(json.dumps({"step": step, "val_acc": acc}) + "\n")
            metrics.flush()
            if acc > best_acc:
                best_acc = acc
                save_best()

        if step % CKPT_EVERY == 0 or step >= TOTAL_STEPS:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "step": step, "best_acc": best_acc},
                       f"{OUT}/ckpt/stage1_latest.pt")

        if step >= TOTAL_STEPS:
            done = True
            break

log(f"STAGE 1 DONE. best val recon acc: {best_acc:.3f}%")
print(f"checkpoints: {OUT}/ckpt/tokenizer_best.pt | vocab: {vocab_path}")
