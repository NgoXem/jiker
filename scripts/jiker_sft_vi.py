"""
Jiker SFT - chuyen model tu "ke chuyen" sang "tro chuyen ban gai ao".

Fine-tune tu checkpoint Stage 2 (story-mode) tren dialogue_full.jsonl
(3000 cap hoi thoai that, 6 mood), tron 25% replay story de khong quen
nen ngon ngu. Doi voi moi buoc: corruption + level weights giu nguyen
Stage 2.

San pham: /marimo/jiker_run/ckpt/sft_generator_best.pt
          /marimo/jiker_run/metrics_sft.jsonl
Nguyen tac: checkpoint tot nhat theo val DIALOGUE loss.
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
K = len(LEVELS)
PREFIX_LEN = 128

B_DIALOG = 48
B_STORY = 16
TOTAL_STEPS = 3000
WARMUP = 100
LR, LR_MIN = 1e-4, 1e-5
ALPHA = 0.5
CORRUPT_HI, CORRUPT_LO = 0.25, 0.05
VAL_EVERY = 100
SAMPLE_EVERY = 500
CKPT_EVERY = 100
N_VAL_DIALOG = 300

MOODS = ["affectionate", "caring", "playful", "comforting", "reasoning",
         "helpful_code", "teasing"]
STORY_REQUESTS = [
    "K\u1ec3 em nghe m\u1ed9t c\u00e2u chuy\u1ec7n nha",
    "K\u1ec3 cho em m\u1ed9t c\u00e2u chuy\u1ec7n \u0111i",
    "\u0110\u1ecdc truy\u1ec7n cho em nghe \u0111i anh",
]

TEST_PROMPTS = [
    ("Em th\u00edch \u0103n g\u00ec nh\u1ea5t?", "affectionate"),
    ("Anh m\u1ec7t qu\u00e1 r\u1ed3i em \u01a1i...", "caring"),
    ("H\u00f4m nay anh c\u00f3 bu\u1ed3n kh\u00f4ng em?", "playful"),
]


def prefix_ids_of(text, tok, length=PREFIX_LEN):
    ids = tok.encode(text, add_eos=False)[-length:]
    return [tok.pad_token_id] * (length - len(ids)) + ids


def build_story_prompt(rng):
    mood = MOODS[rng.integers(0, 5)]
    req = STORY_REQUESTS[rng.integers(0, len(STORY_REQUESTS))]
    return f"[{mood}] <user> {req} <jiker>"


t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

torch.manual_seed(9102)
np.random.seed(9102)
torch.backends.cuda.matmul.allow_tf32 = True
dev = "cuda"

# ------------------------------------------------------------------ #
# 1. Model (tu checkpoint Stage 2 story-mode)
# ------------------------------------------------------------------ #
tok = VietnameseBPETokenizer(f"{OUT}/bpe/vocab.json")
ck = torch.load(f"{OUT}/ckpt/tokenizer_best.pt", map_location="cpu", weights_only=False)
vqvae = MultiscaleVQVAE(
    vocab_size=ck["vocab_size"], target_length=ck["levels"][-1],
    embed_dim=ck["embed_dim"], levels=ck["levels"], codebook_size=ck["codebook_size"],
)
vqvae.load_state_dict(ck["model_state_dict"])
vqvae = vqvae.to(dev).eval()
for p in vqvae.parameters():
    p.requires_grad_(False)

gck = torch.load(f"{OUT}/ckpt/generator_best.pt", map_location="cpu", weights_only=False)
net = JikerNextConceptTransformer(
    vqvae=vqvae, n_layers=gck["n_layers"], n_heads=gck["n_heads"],
    hidden_dim=gck["hidden_dim"], prefix_length=gck["prefix_length"],
).to(dev)
net.load_state_dict(gck["generator_state_dict"])
log(f"loaded story checkpoint: val 4.9463 | {sum(p.numel() for p in net.parameters())/1e6:.1f}M params")

# ------------------------------------------------------------------ #
# 2. Du lieu
# ------------------------------------------------------------------ #
items = []
with open("/marimo/jiker_dev/jiker/data/raw/dialogue_full.jsonl", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            items.append(json.loads(line))
log(f"dialogue: {len(items)} cap")

rng = np.random.default_rng(42)
order = rng.permutation(len(items))
val_ids = set(order[:N_VAL_DIALOG].tolist())

dialog_train, dialog_val = [], []
for i, it in enumerate(items):
    prefix = f"[{it.get('mood', 'affectionate')}] <user> {it['user']} <jiker>"
    p_ids = prefix_ids_of(prefix, tok)
    t_ids = tok.encode(it["jiker"], add_eos=True)[:CTX]
    t_ids = t_ids + [tok.pad_token_id] * (CTX - len(t_ids))
    (dialog_val if i in val_ids else dialog_train).append((p_ids, t_ids))
log(f"train {len(dialog_train)}, val {len(dialog_val)}")

# story replay (de khong quen ke chuyen)
train_stream = np.load(f"{OUT}/train_stream.npy")
n_story_blocks = len(train_stream) // CTX
story_blocks = train_stream[: n_story_blocks * CTX].reshape(n_story_blocks, CTX)
val_stream = np.load(f"{OUT}/val_stream.npy")
n_story_val = min(len(val_stream) // CTX, 1024)
story_val_blocks = val_stream[: n_story_val * CTX].reshape(n_story_val, CTX)
log(f"story replay: {n_story_blocks} blocks, val {n_story_val}")

# prefix story cho val (fixed)
rng_v = np.random.default_rng(7)
story_val_prefix = torch.tensor(
    [prefix_ids_of(build_story_prompt(rng_v), tok) for _ in range(n_story_val)],
    dtype=torch.long, device=dev)

# ------------------------------------------------------------------ #
# 3. Train setup
# ------------------------------------------------------------------ #
opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
corruptor = ConditioningCorruptor(
    num_levels=K, codebook_size=CODEBOOK,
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

def build_input(target_ids, prefix):
    Bq = target_ids.shape[0]
    with torch.no_grad():
        true_codes = vqvae.encode(target_ids)
        z_hat = torch.zeros(Bq, CTX, EMBED_DIM, device=dev)
        blocks = []
        for k in range(K - 1):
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
    dloss = []
    for i in range(0, len(dialog_val), 64):
        chunk = dialog_val[i : i + 64]
        tgt = torch.tensor([c[1] for c in chunk], dtype=torch.long, device=dev)
        pfx = torch.tensor([c[0] for c in chunk], dtype=torch.long, device=dev)
        p, s, l = build_input(tgt, pfx)
        dloss.append(compute_loss(p, s, l).item())
    sloss = []
    for i in range(0, n_story_val, 64):
        vb = torch.from_numpy(story_val_blocks[i : i + 64].astype(np.int64)).to(dev)
        p, s, l = build_input(vb, story_val_prefix[i : i + 64])
        sloss.append(compute_loss(p, s, l).item())
    net.train()
    return float(np.mean(dloss)), float(np.mean(sloss))

def save_best():
    torch.save({
        "generator_state_dict": net.state_dict(),
        "hidden_dim": gck["hidden_dim"],
        "prefix_length": gck["prefix_length"],
        "levels": LEVELS,
        "n_layers": gck["n_layers"],
        "n_heads": gck["n_heads"],
        "sft": True,
    }, f"{OUT}/ckpt/sft_generator_best.pt")

@torch.no_grad()
def sample_chat():
    net.eval()
    outs = []
    for msg, mood in TEST_PROMPTS:
        prompt = f"[{mood}] <user> {msg} <jiker>"
        pfx = torch.tensor([prefix_ids_of(prompt, tok)], dtype=torch.long, device=dev)
        tokens, _ = net.generate(pfx, temperature=0.8, top_k=40)
        outs.append(tok.decode(tokens[0].tolist()))
    net.train()
    return outs

start_step, best_dval = 0, float("inf")
if os.path.exists(f"{OUT}/ckpt/sft_latest.pt"):
    st = torch.load(f"{OUT}/ckpt/sft_latest.pt", map_location=dev, weights_only=False)
    net.load_state_dict(st["model"])
    opt.load_state_dict(st["opt"])
    start_step, best_dval = st["step"], st.get("best_dval", float("inf"))
    log(f"resumed from step {start_step}")

metrics = open(f"{OUT}/metrics_sft.jsonl", "a")

# ------------------------------------------------------------------ #
# 4. Vong huan luyen
# ------------------------------------------------------------------ #
net.train()
rng = np.random.default_rng(9102)
run_loss = 0.0
t_last = time.time()
step = start_step
done = False
while not done:
    rows = rng.integers(0, len(dialog_train), size=B_DIALOG)
    prefix = torch.tensor([dialog_train[r][0] for r in rows], dtype=torch.long, device=dev)
    target = torch.tensor([dialog_train[r][1] for r in rows], dtype=torch.long, device=dev)
    srows = rng.integers(0, n_story_blocks, size=B_STORY)
    starget = torch.from_numpy(story_blocks[srows].astype(np.int64)).to(dev)
    sprefix = torch.tensor(
        [prefix_ids_of(build_story_prompt(rng), tok) for _ in range(B_STORY)],
        dtype=torch.long, device=dev)
    tgt = torch.cat([target, starget], dim=0)
    pfx = torch.cat([prefix, sprefix], dim=0)

    lr = lr_at(step)
    for g in opt.param_groups:
        g["lr"] = lr
    opt.zero_grad(set_to_none=True)
    p, s, l = build_input(tgt, pfx)
    loss = compute_loss(p, s, l)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    run_loss += loss.item()
    step += 1

    if step % 50 == 0:
        dt = time.time() - t_last
        eta = dt / 50 * (TOTAL_STEPS - step) / 60
        log(f"step {step:5d}/{TOTAL_STEPS} loss {run_loss/50:.4f} lr {lr:.2e} "
            f"{50/dt:.2f} it/s eta {eta:.0f}m")
        metrics.write(json.dumps({"step": step, "train_loss": run_loss / 50}) + "\n")
        metrics.flush()
        run_loss = 0.0
        t_last = time.time()

    if step % VAL_EVERY == 0 or step >= TOTAL_STEPS:
        dval, sval = validate()
        star = " ** best" if dval < best_dval else ""
        log(f"  VAL step {step}: DIALOGUE {dval:.4f}{star} | STORY {sval:.4f}")
        metrics.write(json.dumps({"step": step, "val_dialog": dval, "val_story": sval}) + "\n")
        metrics.flush()
        if dval < best_dval:
            best_dval = dval
            save_best()

    if step % SAMPLE_EVERY == 0 or step >= TOTAL_STEPS:
        try:
            for (msg, mood), reply in zip(TEST_PROMPTS, sample_chat()):
                log(f"  CHAT [{mood}] {msg[:30]} -> {reply[:150]}")
        except Exception as e:
            log(f"  sample error (ignored): {e}")

    if step % CKPT_EVERY == 0 or step >= TOTAL_STEPS:
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(),
                    "step": step, "best_dval": best_dval},
                   f"{OUT}/ckpt/sft_latest.pt")

    if step >= TOTAL_STEPS:
        done = True

log(f"SFT DONE. best dialogue val loss: {best_dval:.4f}")
print(f"checkpoint: {OUT}/ckpt/sft_generator_best.pt")
