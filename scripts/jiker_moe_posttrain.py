"""Multi-domain Post-training SFT cho MoE-NCM 535M: dialogue + math + chem + psych + story."""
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

# MoE 535M config (same as training)
N_LAYERS, N_HEADS, HIDDEN = 12, 16, 1024
N_EXPERTS, TOP_K, EXPERT_DIM = 40, 4, 320

B = 16  # Batch (mixed domains)
TOTAL_STEPS = 5000
WARMUP = 100
LR, LR_MIN = 5e-5, 5e-6  # Lower LR for post-training
ALPHA = 0.5
CORRUPT_HI, CORRUPT_LO = 0.15, 0.05  # Lower corruption (already trained)
VAL_EVERY = 250
SAMPLE_EVERY = 500

STORY_REQS = ["K\u1ec3 em nghe m\u1ed9t c\u00e2u chuy\u1ec7n nha"]
TEST_PROMPTS = [
    ("Anh m\u1ec7t qu\u00e1 r\u1ed3i em \u01a1i...", "caring"),
    ("2+2 b\u1eb1ng m\u1ea5y em?", "reasoning"),
    ("N\u01b0\u1edbc c\u00f3 c\u00f4ng th\u1ee9c g\u00ec em?", "helpful_code"),
    ("H\u00f4m nay t\u00f4i c\u1ea3m th\u1ea5y bu\u1ed3n...", "comforting"),
    ("L\u00e0m sao \u0111\u1ec3 vui h\u01a1n?", "playful"),
    ("H\u00f4m nay tr\u1eddi \u0111\u1eb9p kh\u00f4ng em?", "playful"),
]

def pids(text, tok, length=PL):
    ids = tok.encode(text, add_eos=False)[-length:]
    return [tok.pad_token_id] * (length - len(ids)) + ids

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

torch.manual_seed(777)
np.random.seed(777)
dev = "cuda"

# Model: load MoE 535M
tok = VietnameseBPETokenizer(f"{OUT}/bpe/vocab.json")
ck = torch.load(f"{OUT}/ckpt/tokenizer_best.pt", map_location="cpu", weights_only=False)
vqvae = MultiscaleVQVAE(vocab_size=ck["vocab_size"], target_length=ck["levels"][-1],
                        embed_dim=ck["embed_dim"], levels=ck["levels"],
                        codebook_size=ck["codebook_size"])
vqvae.load_state_dict(ck["model_state_dict"])
vqvae = vqvae.to(dev).eval()
for p in vqvae.parameters(): p.requires_grad_(False)

mck = torch.load(f"{OUT}/ckpt/moe_generator_best.pt", map_location="cpu", weights_only=False)
net = MoENextConceptTransformer(
    vqvae=vqvae, n_layers=mck["n_layers"], n_heads=mck["n_heads"],
    hidden_dim=mck["hidden_dim"], prefix_length=mck["prefix_length"],
    num_experts=mck["num_experts"], top_k=mck["top_k"],
    expert_dim=mck["expert_dim"],
).to(dev)
net.load_state_dict(mck["generator_state_dict"])
log(f"MoE loaded: {sum(p.numel() for p in net.parameters())/1e6:.0f}M")

# Load ALL data sources
def load_jsonl(p):
    try:
        return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    except FileNotFoundError:
        print(f"  WARNING: {p} not found, skipping")
        return []

dialog = load_jsonl("/marimo/jiker_dev/jiker/data/raw/dialogue_full.jsonl")
math_d = load_jsonl(f"{OUT}/data/math_logic_code.jsonl")
chem_psych = load_jsonl(f"{OUT}/data/chem_psych.jsonl")
log(f"Data: {len(dialog)} dialog + {len(math_d)} math + {len(chem_psych)} chem/psych")

# Encode all dialogue pairs
def encode_pairs(items, tok):
    out = []
    for it in items:
        p = f"[{it.get('mood', 'affectionate')}] <user> {it['user']} <jiker>"
        t = tok.encode(it["jiker"], add_eos=True)[:CTX]
        t = t + [tok.pad_token_id] * (CTX - len(t))
        out.append((pids(p, tok), t))
    return out

# Split: 90% train, 10% val
rng = np.random.default_rng(777)
all_data = dialog + math_d + chem_psych
order = rng.permutation(len(all_data))
vids = set(order[:max(200, len(all_data) // 10)].tolist())
tr_items = [it for i, it in enumerate(all_data) if i not in vids]
va_items = [it for i, it in enumerate(all_data) if i in vids]
d_train = encode_pairs(tr_items, tok)
d_val = encode_pairs(va_items, tok)
log(f"Train: {len(d_train)} | Val: {len(d_val)}")

# Story replay
train_stream = np.load(f"{OUT}/train_stream.npy")
nsb = len(train_stream) // CTX
s_blocks = train_stream[:nsb * CTX].reshape(nsb, CTX)
log(f"Story replay: {nsb} blocks")

# Training setup
opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
corr = ConditioningCorruptor(num_levels=K, codebook_size=CB,
                               corruption_start=CORRUPT_HI, corruption_end=CORRUPT_LO)
rwt = [l ** (-ALPHA) for l in LEVELS]
sw = sum(rwt)
lwt = [w / sw for w in rwt]

def lr_at(s):
    if s < WARMUP: return LR * (s + 1) / WARMUP
    p = (s - WARMUP) / max(1, TOTAL_STEPS - WARMUP)
    return LR_MIN + 0.5 * (LR - LR_MIN) * (1 + math.cos(math.pi * min(p, 1)))

def build(tgt, pfx):
    Bq = tgt.shape[0]
    with torch.no_grad():
        codes = vqvae.encode(tgt)
        zh = torch.zeros(Bq, CTX, ED, device=dev)
        blocks = []
        for k in range(K - 1):
            ck_k = corr.corrupt(codes[k], k)
            zq = vqvae.vq.embeddings[k](ck_k)
            zh, nx = vqvae.vq.get_next_autoregressive_input(k, zh, zq)
            blocks.append(nx)
        return pfx, torch.cat(blocks, 1), torch.cat(codes, 1)

def loss_fn(pfx, st, lb):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = net.forward_train(pfx, st)
        loss = 0.0
        curr = 0
        for k, lk in enumerate(LEVELS):
            ce = F.cross_entropy(logits[k].reshape(-1, logits[k].size(-1)),
                                  lb[:, curr:curr+lk].reshape(-1))
            loss = loss + lwt[k] * ce
            curr += lk
        aux = net.get_aux_loss()
    return loss + aux

@torch.no_grad()
def validate():
    net.eval()
    losses = []
    for i in range(0, len(d_val), 16):
        chunk = d_val[i:i+16]
        tgt = torch.tensor([c[1] for c in chunk], dtype=torch.long, device=dev)
        pfx = torch.tensor([c[0] for c in chunk], dtype=torch.long, device=dev)
        p, s, l = build(tgt, pfx)
        losses.append(loss_fn(p, s, l).item())
    net.train()
    return float(np.mean(losses))

@torch.no_grad()
def sample():
    net.eval()
    outs = []
    for msg, mood in TEST_PROMPTS:
        prompt = f"[{mood}] <user> {msg} <jiker>"
        pfx = torch.tensor([pids(prompt, tok)], dtype=torch.long, device=dev)
        try:
            tokens, _ = net.generate(pfx, temperature=0.7, top_k=30)
            outs.append((mood, msg[:25], tok.decode(tokens[0].tolist())[:150]))
        except Exception as e:
            outs.append((mood, msg[:25], f"ERROR: {e}"))
    net.train()
    return outs

def save_best():
    torch.save({"generator_state_dict": net.state_dict(),
                "hidden_dim": HIDDEN, "prefix_length": PL,
                "levels": LEVELS, "n_layers": N_LAYERS, "n_heads": N_HEADS,
                "num_experts": N_EXPERTS, "top_k": TOP_K,
                "expert_dim": EXPERT_DIM, "multitask": True, "post_trained": True},
               f"{OUT}/ckpt/moe_pt_generator_best.pt")

best_val = float("inf")
met = open(f"{OUT}/metrics_moe_pt.jsonl", "a")
net.train()
rng2 = np.random.default_rng(777)
rl = 0.0
tl = time.time()
step = 0
while step < TOTAL_STEPS:
    # Mix: 50% dialogue/math/psych + 20% story replay + 30% more dialogue
    n_d, n_s = 12, 4
    # Random from combined data
    dr = rng2.integers(0, len(d_train), size=n_d)
    sr = rng2.integers(0, nsb, size=n_s)

    tgt = torch.cat([
        torch.tensor([d_train[i][1] for i in dr], dtype=torch.long, device=dev),
        torch.from_numpy(s_blocks[sr].astype(np.int64)).to(dev)], dim=0)
    pfx = torch.cat([
        torch.tensor([d_train[i][0] for i in dr], dtype=torch.long, device=dev),
        torch.tensor([pids(f"[caring] <user> {STORY_REQS[0]} <jiker>", tok) for _ in range(n_s)],
                     dtype=torch.long, device=dev)], dim=0)

    lr = lr_at(step)
    for g in opt.param_groups: g["lr"] = lr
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
        log(f"step {step:5d}/{TOTAL_STEPS} loss {rl/50:.4f} lr {lr:.2e} {50/dt:.1f} it/s")
        met.write(json.dumps({"step": step, "train_loss": rl / 50}) + "\n")
        met.flush()
        rl = 0.0
        tl = time.time()

    if step % VAL_EVERY == 0 or step >= TOTAL_STEPS:
        vl = validate()
        star = " **best" if vl < best_val else ""
        log(f"  VAL step {step}: loss {vl:.4f}{star}")
        met.write(json.dumps({"step": step, "val_loss": vl}) + "\n")
        met.flush()
        if vl < best_val:
            best_val = vl
            save_best()

    if step % SAMPLE_EVERY == 0 or step >= TOTAL_STEPS:
        for mood, msg, reply in sample():
            log(f"  [{mood}] {msg} -> {reply[:120]}")

log(f"POST-TRAIN DONE. best val: {best_val:.4f}")
