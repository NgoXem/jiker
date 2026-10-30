"""
Jiker Stage 2 - Generator Prefix-LM, che do "Jiker ke chuyen".

Vi du lieu hoi that chua co (chi 10 mau), Stage 2 nay dung prefix-format
GAN DUNG chat UI de bao mai: moi mau = (mot mood bat ky + yeu cau ke
chuyen) -> target la mot doan chuyen tu corpus 150k.

Ket qua: mo cell jk_chat trong notebook, chon mood bat ky, go
"ke em mot cau chuyen nha" -> Jiker ke chuyen tieng Viet.
Khi co du lieu hoi that, chi can thay dataset va train lai.

San pham:
  /marimo/jiker_run/ckpt/generator_best.pt  (format jiker chat.py)
  /marimo/jiker_run/metrics_stage2.jsonl
"""

import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/marimo/jiker_dev/jiker")
from jiker.tokenizer.bpe import VietnameseBPETokenizer
from jiker.tokenizer.vqvae import MultiscaleVQVAE
from jiker.model.generator import JikerNextConceptTransformer
from jiker.engine.corruption import ConditioningCorruptor

OUT = "/marimo/jiker_run"
CTX = 64
LEVELS = [1, 4, 8, 16, 24, 32, 48, 64]
EMBED_DIM = 256
CODEBOOK = 2048

N_LAYERS, N_HEADS, HIDDEN = 8, 8, 512
PREFIX_LEN = 128

B = 256
TOTAL_STEPS = 15_000
WARMUP = 500
LR, LR_MIN = 2e-4, 2e-5
ALPHA = 0.5
CORRUPT_HI, CORRUPT_LO = 0.25, 0.05
VAL_EVERY = 500
SAMPLE_EVERY = 1_000
CKPT_EVERY = 1_000

MOODS = ["affectionate", "caring", "playful", "comforting", "reasoning", "teasing"]

REQUESTS = [
    "K\u1ec3 em nghe m\u1ed9t c\u00e2u chuy\u1ec7n nha",
    "K\u1ec3 cho em m\u1ed9t c\u00e2u chuy\u1ec7n \u0111i",
    "\u0110\u1ecdc truy\u1ec7n cho em nghe \u0111i anh",
    "Em mu\u1ed1n nghe chuy\u1ec7n l\u1eafm r\u1ed3i",
    "K\u1ec3 chuy\u1ec7n b\u00f9ng l\u1ef1a \u0111i anh y\u00eau",
    "N\u00f3i chuy\u1ec7n g\u00ec cho vui \u0111i em",
    "K\u1ec3 em m\u1ed9t c\u00e2u chuy\u1ec7n c\u1ed5 t\u00edch n\u00e0o",
    "Gi\u1ea3i tr\u00ed cho em m\u1ed9t ch\u00fat \u0111i",
]


def build_prompt(rng):
    mood = MOODS[rng.integers(0, len(MOODS))]
    req = REQUESTS[rng.integers(0, len(REQUESTS))]
    return f"[{mood}] <user> {req} <jiker>"


def prefix_ids_of(text, tok, length=PREFIX_LEN):
    ids = tok.encode(text, add_eos=False)
    ids = ids[-length:]
    return [tok.pad_token_id] * (length - len(ids)) + ids


t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

torch.manual_seed(7331)
np.random.seed(7331)
torch.backends.cuda.matmul.allow_tf32 = True
dev = "cuda"

# ------------------------------------------------------------------ #
# 1. Tokenizer (Stage 1 da xong) + du lieu
# ------------------------------------------------------------------ #
tok = VietnameseBPETokenizer(f"{OUT}/bpe/vocab.json")
ck = torch.load(f"{OUT}/ckpt/tokenizer_best.pt", map_location="cpu", weights_only=False)
vqvae = MultiscaleVQVAE(
    vocab_size=ck["vocab_size"], target_length=ck["levels"][-1],
    embed_dim=ck["embed_dim"], levels=ck["levels"],
    codebook_size=ck["codebook_size"],
)
vqvae.load_state_dict(ck["model_state_dict"])
vqvae = vqvae.to(dev).eval()
for p in vqvae.parameters():
    p.requires_grad_(False)
log(f"tokenizer loaded: recon 99.973% | vocab {len(tok)}")

train_stream = np.load(f"{OUT}/train_stream.npy")
val_stream = np.load(f"{OUT}/val_stream.npy")
n_blocks = len(train_stream) // CTX
train_blocks = train_stream[: n_blocks * CTX].reshape(n_blocks, CTX)
n_val_blocks = min(len(val_stream) // CTX, 2048)
val_blocks = val_stream[: n_val_blocks * CTX].reshape(n_val_blocks, CTX)
log(f"blocks: train {n_blocks}, val {n_val_blocks}")

# Prefix mau hoa san (khai bao fixed cho val)
rng_val = np.random.default_rng(42)
val_prefixes = torch.tensor(
    [prefix_ids_of(build_prompt(rng_val), tok) for _ in range(n_val_blocks)],
    dtype=torch.long, device=dev,
)

# ------------------------------------------------------------------ #
# 2. Generator
# ------------------------------------------------------------------ #
net = JikerNextConceptTransformer(
    vqvae=vqvae, n_layers=N_LAYERS, n_heads=N_HEADS,
    hidden_dim=HIDDEN, prefix_length=PREFIX_LEN,
).to(dev)
log(f"generator params: {sum(p.numel() for p in net.parameters())/1e6:.1f}M")

opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
corruptor = ConditioningCorruptor(
    num_levels=len(LEVELS), codebook_size=CODEBOOK,
    corruption_start=CORRUPT_HI, corruption_end=CORRUPT_LO,
)

raw_weights = [l_k ** (-ALPHA) for l_k in LEVELS]
sum_w = sum(raw_weights)
level_weights = [w / sum_w for w in raw_weights]

def lr_at(step):
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    p = (step - WARMUP) / max(1, TOTAL_STEPS - WARMUP)
    return LR_MIN + 0.5 * (LR - LR_MIN) * (1 + math.cos(math.pi * min(p, 1.0)))

def build_input(target_ids, prefix, gen=None):
    """Dung codes that (da corruption) lam dieu kien cac tang 1..K-1."""
    Bq = target_ids.shape[0]
    with torch.no_grad():
        true_codes = vqvae.encode(target_ids)
        z_hat = torch.zeros(Bq, CTX, EMBED_DIM, device=dev)
        blocks = []
        for k in range(len(LEVELS) - 1):
            codes_k = corruptor.corrupt(true_codes[k], k)
            z_q_k = vqvae.vq.embeddings[k](codes_k)
            z_hat, nxt = vqvae.vq.get_next_autoregressive_input(k, z_hat, z_q_k)
            blocks.append(nxt)
        stacked = torch.cat(blocks, dim=1)
    labels = torch.cat(true_codes, dim=1)
    return prefix, stacked, labels

def compute_loss(prefix, stacked, labels):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        all_logits = net.forward_train(prefix, stacked)
        loss = 0.0
        curr = 0
        for k, l_k in enumerate(LEVELS):
            lg = all_logits[k]
            tgt = labels[:, curr : curr + l_k]
            ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1))
            loss = loss + level_weights[k] * ce
            curr += l_k
    return loss

@torch.no_grad()
def validate():
    net.eval()
    losses = []
    for i in range(0, n_val_blocks, 256):
        vb = torch.from_numpy(val_blocks[i : i + 256].astype(np.int64)).to(dev)
        pfx, stacked, labels = build_input(vb, val_prefixes[i : i + 256])
        losses.append(compute_loss(pfx, stacked, labels).item())
    net.train()
    return float(np.mean(losses))

def save_best():
    torch.save({
        "generator_state_dict": net.state_dict(),
        "hidden_dim": HIDDEN,
        "prefix_length": PREFIX_LEN,
        "levels": LEVELS,
        "n_layers": N_LAYERS,
        "n_heads": N_HEADS,
    }, f"{OUT}/ckpt/generator_best.pt")

@torch.no_grad()
def sample_story(n=2, temperature=0.9, top_k=40):
    net.eval()
    prompt = f"[affectionate] <user> {REQUESTS[0]} <jiker>"
    pfx = torch.tensor([prefix_ids_of(prompt, tok)], dtype=torch.long, device=dev)
    tokens, traj = net.generate(pfx, temperature=temperature, top_k=top_k)
    net.train()
    return tok.decode(tokens[0].tolist())

start_step, best_val = 0, float("inf")
if os.path.exists(f"{OUT}/ckpt/stage2_latest.pt"):
    st = torch.load(f"{OUT}/ckpt/stage2_latest.pt", map_location=dev, weights_only=False)
    net.load_state_dict(st["model"])
    opt.load_state_dict(st["opt"])
    start_step, best_val = st["step"], st.get("best_val", float("inf"))
    log(f"resumed from step {start_step}")

metrics = open(f"{OUT}/metrics_stage2.jsonl", "a")

# ------------------------------------------------------------------ #
# 3. Vong huan luyen
# ------------------------------------------------------------------ #
net.train()
rng = np.random.default_rng(7331)
run_loss = 0.0
t_last = time.time()
step = start_step
done = False
while not done:
    rows = rng.integers(0, n_blocks, size=B)
    target = torch.from_numpy(train_blocks[rows].astype(np.int64)).to(dev)
    prompts = [build_prompt(rng) for _ in range(B)]
    prefix = torch.tensor([prefix_ids_of(p, tok) for p in prompts],
                          dtype=torch.long, device=dev)

    lr = lr_at(step)
    for g in opt.param_groups:
        g["lr"] = lr
    opt.zero_grad(set_to_none=True)

    pfx, stacked, labels = build_input(target, prefix)
    loss = compute_loss(pfx, stacked, labels)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    run_loss += loss.item()
    step += 1

    if step % 100 == 0:
        dt = time.time() - t_last
        eta = dt / 100 * (TOTAL_STEPS - step) / 60
        log(f"step {step:6d}/{TOTAL_STEPS} loss {run_loss/100:.4f} lr {lr:.2e} "
            f"{100/dt:.2f} it/s eta {eta:.0f}m")
        metrics.write(json.dumps({"step": step, "train_loss": run_loss / 100}) + "\n")
        metrics.flush()
        run_loss = 0.0
        t_last = time.time()

    if step % VAL_EVERY == 0 or step >= TOTAL_STEPS:
        vl = validate()
        star = " ** best" if vl < best_val else ""
        log(f"  VAL step {step}: loss {vl:.4f}{star}")
        metrics.write(json.dumps({"step": step, "val_loss": vl}) + "\n")
        metrics.flush()
        if vl < best_val:
            best_val = vl
            save_best()

    if step % SAMPLE_EVERY == 0 or step >= TOTAL_STEPS:
        try:
            log(f"  STORY: {sample_story()[:280]}")
        except Exception as e:
            log(f"  sample error (ignored): {e}")

    if step % CKPT_EVERY == 0 or step >= TOTAL_STEPS:
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(),
                    "step": step, "best_val": best_val},
                   f"{OUT}/ckpt/stage2_latest.pt")

    if step >= TOTAL_STEPS:
        done = True

log(f"STAGE 2 DONE. best val loss: {best_val:.4f}")
print(f"checkpoint: {OUT}/ckpt/generator_best.pt")
