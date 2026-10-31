"""
Train MoE-NCM 500M: Stage 2 story-mode (pretrain trên TinyStories-Việt).

Dùng MoENextConceptTransformer (40 experts, top-4, level-aware routing).
Tokenizer VQ-VAE đóng băng từ Stage 1 (99.97%).
"""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/marimo/jiker_dev/jiker")
from jiker.tokenizer.bpe import VietnameseBPETokenizer
from jiker.tokenizer.vqvae import MultiscaleVQVAE
from jiker.model.moe_generator import MoENextConceptTransformer
from jiker.engine.corruption import ConditioningCorruptor

OUT = "/marimo/jiker_run"
CTX, PL = 64, 128
LEVELS = [1, 4, 8, 16, 24, 32, 48, 64]
ED, CB, K = 256, 2048, len(LEVELS)

# 500M config
N_LAYERS, N_HEADS, HIDDEN = 12, 16, 1024
N_EXPERTS, TOP_K, EXPERT_DIM = 40, 4, 320

B = 8  # Reduced from 32 to fit in available VRAM (kernel holds ~82GB)
TOTAL_STEPS = 10000
WARMUP = 200
LR, LR_MIN = 2e-4, 2e-5
ALPHA = 0.5
CORRUPT_HI, CORRUPT_LO = 0.25, 0.05
VAL_EVERY = 500
SAMPLE_EVERY = 1000
CKPT_EVERY = 500

STORY_REQS = ["K\u1ec3 em nghe m\u1ed9t c\u00e2u chuy\u1ec7n nha",
              "\u0110\u1ecdc truy\u1ec7n cho em nghe \u0111i anh"]

def pids(text, tok, length=PL):
    ids = tok.encode(text, add_eos=False)[-length:]
    return [tok.pad_token_id] * (length - len(ids)) + ids

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

torch.manual_seed(5001)
np.random.seed(5001)
torch.backends.cuda.matmul.allow_tf32 = True
dev = "cuda"

# Model
tok = VietnameseBPETokenizer(f"{OUT}/bpe/vocab.json")
ck = torch.load(f"{OUT}/ckpt/tokenizer_best.pt", map_location="cpu", weights_only=False)
vqvae = MultiscaleVQVAE(vocab_size=ck["vocab_size"], target_length=ck["levels"][-1],
                        embed_dim=ck["embed_dim"], levels=ck["levels"],
                        codebook_size=ck["codebook_size"])
vqvae.load_state_dict(ck["model_state_dict"])
vqvae = vqvae.to(dev).eval()
for p in vqvae.parameters():
    p.requires_grad_(False)

net = MoENextConceptTransformer(
    vqvae=vqvae, n_layers=N_LAYERS, n_heads=N_HEADS, hidden_dim=HIDDEN,
    prefix_length=PL, dropout=0.1,
    num_experts=N_EXPERTS, top_k=TOP_K, expert_dim=EXPERT_DIM,
).to(dev)
n_params = sum(p.numel() for p in net.parameters())
log(f"MoE-NCM: {n_params/1e6:.0f}M total, "
    f"{N_EXPERTS} experts top-{TOP_K}, level-aware")

# Data
train_stream = np.load(f"{OUT}/train_stream.npy")
nsb = len(train_stream) // CTX
story_blocks = train_stream[:nsb * CTX].reshape(nsb, CTX)
val_stream = np.load(f"{OUT}/val_stream.npy")
nsv = min(len(val_stream) // CTX, 1024)
story_val = val_stream[:nsv * CTX].reshape(nsv, CTX)
log(f"blocks: train {nsb}, val {nsv}")

rng_v = np.random.default_rng(7)
val_prefixes = torch.tensor(
    [pids(f"[caring] <user> {STORY_REQS[0]} <jiker>", tok) for _ in range(nsv)],
    dtype=torch.long, device=dev)

# Training
opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
corr = ConditioningCorruptor(num_levels=K, codebook_size=CB,
                               corruption_start=CORRUPT_HI, corruption_end=CORRUPT_LO)
rwt = [l ** (-ALPHA) for l in LEVELS]
sw = sum(rwt)
lwt = [w / sw for w in rwt]

def lr_at(s):
    if s < WARMUP:
        return LR * (s + 1) / WARMUP
    p = (s - WARMUP) / max(1, TOTAL_STEPS - WARMUP)
    return LR_MIN + 0.5 * (LR - LR_MIN) * (1 + math.cos(math.pi * min(p, 1)))

def build(tgt, pfx):
    Bq = tgt.shape[0]
    with torch.no_grad():
        codes = vqvae.encode(tgt)
        zh = torch.zeros(Bq, CTX, ED, device=dev)
        blocks_in = []
        for k in range(K - 1):
            ck_k = corr.corrupt(codes[k], k)
            zq = vqvae.vq.embeddings[k](ck_k)
            zh, nx = vqvae.vq.get_next_autoregressive_input(k, zh, zq)
            blocks_in.append(nx)
        return pfx, torch.cat(blocks_in, 1), torch.cat(codes, 1)

def loss_fn(pfx, st, lb):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = net.forward_train(pfx, st)
        loss = 0.0
        curr = 0
        for k, lk in enumerate(LEVELS):
            ce = F.cross_entropy(logits[k].reshape(-1, logits[k].size(-1)),
                                  lb[:, curr:curr + lk].reshape(-1))
            loss = loss + lwt[k] * ce
            curr += lk
        aux = net.get_aux_loss()
    return loss + aux

@torch.no_grad()
def validate():
    net.eval()
    losses = []
    for i in range(0, nsv, 32):
        vb = torch.from_numpy(story_val[i:i + 32].astype(np.int64)).to(dev)
        p, s, l = build(vb, val_prefixes[i:i + 32])
        losses.append(loss_fn(p, s, l).item())
    net.train()
    return float(np.mean(losses))

def save_best():
    torch.save({"generator_state_dict": net.state_dict(),
                "hidden_dim": HIDDEN, "prefix_length": PL,
                "levels": LEVELS, "n_layers": N_LAYERS, "n_heads": N_HEADS,
                "num_experts": N_EXPERTS, "top_k": TOP_K,
                "expert_dim": EXPERT_DIM, "moe": True},
               f"{OUT}/ckpt/moe_generator_best.pt")

@torch.no_grad()
def sample():
    net.eval()
    prompt = f"[affectionate] <user> {STORY_REQS[0]} <jiker>"
    pfx = torch.tensor([pids(prompt, tok)], dtype=torch.long, device=dev)
    tokens, _ = net.generate(pfx, temperature=0.9, top_k=40)
    net.train()
    return tok.decode(tokens[0].tolist())

# Resume
start_step, best_val = 0, float("inf")
if os.path.exists(f"{OUT}/ckpt/moe_latest.pt"):
    st = torch.load(f"{OUT}/ckpt/moe_latest.pt", map_location=dev, weights_only=False)
    net.load_state_dict(st["model"])
    opt.load_state_dict(st["opt"])
    start_step, best_val = st["step"], st.get("best_val", float("inf"))
    log(f"resumed from step {start_step}")

metrics = open(f"{OUT}/metrics_moe.jsonl", "a")
net.train()
rng = np.random.default_rng(5001)
rl, aux_sum = 0.0, 0.0
tl = time.time()
step = start_step
while step < TOTAL_STEPS:
    rows = rng.integers(0, nsb, size=B)
    tgt = torch.from_numpy(story_blocks[rows].astype(np.int64)).to(dev)
    pfx = torch.tensor([pids(f"[caring] <user> {STORY_REQS[int(rng.integers(0, 2))]} <jiker>", tok)
                        for _ in range(B)], dtype=torch.long, device=dev)

    lr = lr_at(step)
    for g in opt.param_groups:
        g["lr"] = lr
    opt.zero_grad(set_to_none=True)
    p, s, l = build(tgt, pfx)
    loss = loss_fn(p, s, l)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    rl += loss.item()
    step += 1

    if step % 50 == 0:
        dt = time.time() - tl
        eta = dt / 50 * (TOTAL_STEPS - step) / 60
        usage = net.blocks[0].moe.expert_usage
        dead = (usage < 0.001).sum().item()
        log(f"step {step:5d}/{TOTAL_STEPS} loss {rl/50:.4f} lr {lr:.2e} "
            f"{50/dt:.1f} it/s eta {eta:.0f}m dead={dead}/{N_EXPERTS}")
        metrics.write(json.dumps({"step": step, "train_loss": rl / 50,
                                   "dead_experts": dead}) + "\n")
        metrics.flush()
        rl = 0.0
        tl = time.time()

    if step % VAL_EVERY == 0 or step >= TOTAL_STEPS:
        vl = validate()
        star = " **best" if vl < best_val else ""
        log(f"  VAL step {step}: loss {vl:.4f}{star}")
        metrics.write(json.dumps({"step": step, "val_loss": vl}) + "\n")
        metrics.flush()
        if vl < best_val:
            best_val = vl
            save_best()

    if step % SAMPLE_EVERY == 0 or step >= TOTAL_STEPS:
        try:
            log(f"  STORY: {sample()[:250]}")
        except Exception as e:
            log(f"  sample error (ignored): {e}")

    if step % CKPT_EVERY == 0 or step >= TOTAL_STEPS:
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(),
                    "step": step, "best_val": best_val},
                   f"{OUT}/ckpt/moe_latest.pt")

log(f"MoE TRAIN DONE. best val: {best_val:.4f}")
