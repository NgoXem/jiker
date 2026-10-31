"""
Post-training optimization cho Jiker SFT: do + INT8 + ONNX + do lai.

3 muc do:
  1. Baseline fp32 (hien tai)
  2. INT8 weight-only quantization (jiker/deploy/quantize.py)
  3. ONNX export (jiker/deploy/export_onnx.py)

Do tung muc: chat quality (val loss + mau sinh) + latency (ms/cau tra loi).
"""

import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/marimo/jiker_dev/jiker")
from jiker.tokenizer.bpe import VietnameseBPETokenizer
from jiker.tokenizer.vqvae import MultiscaleVQVAE
from jiker.model.generator import JikerNextConceptTransformer
from jiker.deploy.quantize import quantize_model_weights
from jiker.deploy.export_onnx import export_to_onnx

OUT = "/marimo/jiker_run"
CTX = 64
LEVELS = [1, 4, 8, 16, 24, 32, 48, 64]
PREFIX_LEN = 128
CODEBOOK = 2048
K = len(LEVELS)
EMBED_DIM = 256

TEST_PROMPTS = [
    ("Anh m\u1ec7t qu\u00e1 r\u1ed3i em \u01a1i...", "caring"),
    ("H\u00f4m nay tr\u1eddi \u0111\u1eb9p kh\u00f4ng em?", "playful"),
    ("Em th\u00edch \u0103n g\u00ec nh\u1ea5t?", "affectionate"),
    ("Mai anh c\u00f3 bu\u1ed3n kh\u00f4ng em?", "comforting"),
    ("Vi\u1ebft cho em m\u1ed9t h\u00e0m Python \u0111i anh.", "helpful_code"),
]

t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

def load_models():
    tok = VietnameseBPETokenizer(f"{OUT}/bpe/vocab.json")
    ck = torch.load(f"{OUT}/ckpt/tokenizer_best.pt", map_location="cpu", weights_only=False)
    vqvae = MultiscaleVQVAE(
        vocab_size=ck["vocab_size"], target_length=ck["levels"][-1],
        embed_dim=ck["embed_dim"], levels=ck["levels"], codebook_size=ck["codebook_size"],
    )
    vqvae.load_state_dict(ck["model_state_dict"])
    vqvae = vqvae.cuda().eval()
    for p in vqvae.parameters():
        p.requires_grad_(False)

    gck = torch.load(f"{OUT}/ckpt/sft_generator_best.pt", map_location="cpu", weights_only=False)
    gen = JikerNextConceptTransformer(
        vqvae=vqvae, n_layers=gck["n_layers"], n_heads=gck["n_heads"],
        hidden_dim=gck["hidden_dim"], prefix_length=gck["prefix_length"],
    ).cuda()
    gen.load_state_dict(gck["generator_state_dict"])
    gen.eval()
    return tok, vqvae, gen

def prefix_ids_of(text, tok, length=PREFIX_LEN):
    ids = tok.encode(text, add_eos=False)[-length:]
    return [tok.pad_token_id] * (length - len(ids)) + ids

@torch.no_grad()
def benchmark_generation(gen, tok, vqvae, n_runs=20, warmup=5):
    """Do latency sinh 1 cau tra loi (batch 1, GPU)."""
    prompt = f"[caring] <user> {TEST_PROMPTS[0][0]} <jiker>"
    pfx = torch.tensor([prefix_ids_of(prompt, tok)], dtype=torch.long, device="cuda")
    
    for _ in range(warmup):
        gen.generate(pfx, temperature=0.8, top_k=40)
    torch.cuda.synchronize()
    
    times = []
    for _ in range(n_runs):
        torch.cuda.synchronize()
        t = time.time()
        gen.generate(pfx, temperature=0.8, top_k=40)
        torch.cuda.synchronize()
        times.append((time.time() - t) * 1000)
    return float(np.mean(times)), float(np.std(times))

@torch.no_grad()
def measure_val_loss(gen, vqvae, tok, corruption=True):
    """Do chat quality bang val loss (DIALOGUE tren val split)."""
    items = []
    with open("/marimo/jiker_dev/jiker/data/raw/dialogue_full.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    
    # Val = 300 muc cuoi (same split as SFT script)
    val_items = items[-300:]
    from jiker.engine.corruption import ConditioningCorruptor
    corruptor = ConditioningCorruptor(num_levels=K, codebook_size=CODEBOOK,
                                        corruption_start=0.25, corruption_end=0.05)
    raw_w = [l ** (-0.5) for l in LEVELS]
    sum_w = sum(raw_w)
    level_weights = [w / sum_w for w in raw_w]
    
    losses = []
    for i in range(0, min(len(val_items), 200), 32):
        chunk = val_items[i:i+32]
        prefixes = []
        targets = []
        for it in chunk:
            p = f"[{it['mood']}] <user> {it['user']} <jiker>"
            p_ids = prefix_ids_of(p, tok)
            t_ids = tok.encode(it["jiker"], add_eos=True)[:CTX]
            t_ids = t_ids + [tok.pad_token_id] * (CTX - len(t_ids))
            prefixes.append(p_ids)
            targets.append(t_ids)
        pfx = torch.tensor(prefixes, dtype=torch.long, device="cuda")
        tgt = torch.tensor(targets, dtype=torch.long, device="cuda")
        
        # Build input (voi corruption)
        Bq = tgt.shape[0]
        true_codes = vqvae.encode(tgt)
        z_hat = torch.zeros(Bq, CTX, EMBED_DIM, device="cuda")
        blocks = []
        for k in range(K - 1):
            codes_k = corruptor.corrupt(true_codes[k], k)
            z_q_k = vqvae.vq.embeddings[k](codes_k)
            z_hat, nxt = vqvae.vq.get_next_autoregressive_input(k, z_hat, z_q_k)
            blocks.append(nxt)
        stacked = torch.cat(blocks, dim=1)
        labels = torch.cat(true_codes, dim=1)
        
        with torch.autocast("cuda", dtype=torch.bfloat16):
            all_logits = gen.forward_train(pfx, stacked)
            loss = 0.0
            curr = 0
            for k, l_k in enumerate(LEVELS):
                lg = all_logits[k]
                tgt_k = labels[:, curr:curr+l_k]
                ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt_k.reshape(-1))
                loss = loss + level_weights[k] * ce
                curr += l_k
        losses.append(loss.item())
    return float(np.mean(losses))

@torch.no_grad()
def sample_replies(gen, tok, vqvae):
    """Sinh 3 cau tra loi mau."""
    outs = []
    for msg, mood in TEST_PROMPTS[:3]:
        prompt = f"[{mood}] <user> {msg} <jiker>"
        pfx = torch.tensor([prefix_ids_of(prompt, tok)], dtype=torch.long, device="cuda")
        tokens, _ = gen.generate(pfx, temperature=0.8, top_k=40)
        reply = tok.decode(tokens[0].tolist())
        outs.append((mood, msg[:25], reply[:180]))
    return outs

def model_size_mb(model):
    """Kich thuoc model tren RAM (fp32)."""
    total = 0
    for p in model.parameters():
        total += p.numel() * p.element_size()
    for b in model.buffers():
        total += b.numel() * b.element_size()
    return total / 1e6

def file_size_mb(path):
    return os.path.getsize(path) / 1e6 if os.path.exists(path) else 0


# ================================================================ #
# CHAY
# ================================================================ #
print("=" * 65)
print("POST-TRAINING OPTIMIZATION: fp32 -> INT8 -> ONNX")
print("=" * 65)

tok, vqvae, gen = load_models()
log("model loaded")

# ---- 1. BASELINE fp32 ----
print("\n--- 1. BASELINE fp32 ---")
val_fp32 = measure_val_loss(gen, vqvae, tok)
lat_fp32, lat_fp32_std = benchmark_generation(gen, tok, vqvae)
size_fp32 = model_size_mb(gen)
replies_fp32 = sample_replies(gen, tok, vqvae)
log(f"val_loss={val_fp32:.4f} | latency={lat_fp32:.1f}±{lat_fp32_std:.1f}ms | size={size_fp32:.1f}MB")

# ---- 2. INT8 QUANTIZATION ----
print("\n--- 2. INT8 WEIGHT-ONLY ---")
gen_int8 = load_models()[2]  # fresh copy
quantize_model_weights(gen_int8)
val_int8 = measure_val_loss(gen_int8, vqvae, tok)
lat_int8, lat_int8_std = benchmark_generation(gen_int8, tok, vqvae)
# INT8 trong PyTorch van chay fp32 (simulation) - kich thuoc thuc = tham so * 1 byte
size_int8 = sum(p.numel() for p in gen_int8.parameters()) / 1e6
replies_int8 = sample_replies(gen_int8, tok, vqvae)
log(f"val_loss={val_int8:.4f} | latency={lat_int8:.1f}±{lat_int8_std:.1f}ms | size~{size_int8:.1f}MB (INT8)")

# ---- 3. ONNX EXPORT ----
print("\n--- 3. ONNX EXPORT ---")
onnx_path = "/marimo/jiker_run/jiker_sft_int8.onnx"
try:
    export_to_onnx(gen_int8, vqvae, output_path=onnx_path)
    size_onnx = file_size_mb(onnx_path)
    log(f"ONNX file: {size_onnx:.1f} MB")
except Exception as e:
    log(f"ONNX export error: {e}")
    size_onnx = 0

# ---- 4. SO SANH ----
print("\n" + "=" * 65)
print("KET QUA SO SANH")
print("=" * 65)
results = {
    "fp32": {"val_loss": val_fp32, "latency_ms": lat_fp32, "size_mb": size_fp32},
    "int8": {"val_loss": val_int8, "latency_ms": lat_int8, "size_mb": size_int8},
    "onnx_mb": size_onnx,
}
print(f"\n{'':20s} {'fp32':>12s} {'INT8':>12s}")
print(f"{'Val loss':20s} {val_fp32:12.4f} {val_int8:12.4f}  (lech {abs(val_int8-val_fp32):.4f})")
print(f"{'Latency (ms)':20s} {lat_fp32:12.1f} {lat_int8:12.1f}  ({lat_fp32/lat_int8:.2f}x)")
print(f"{'Size (MB)':20s} {size_fp32:12.1f} {size_int8:12.1f}  (giam {100*(1-size_int8/size_fp32):.0f}%)")
if size_onnx > 0:
    print(f"{'ONNX file (MB)':20s} {'':12s} {size_onnx:12.1f}")

print("\n--- Chat quality: fp32 vs INT8 ---")
for i, ((m1, q1, r1), (m2, q2, r2)) in enumerate(zip(replies_fp32, replies_int8)):
    print(f"\n[{m1}] {q1}")
    print(f"  fp32: {r1[:120]}")
    print(f"  INT8: {r2[:120]}")

# Luu ket qua
with open(f"{OUT}/post_training_results.json", "w") as f:
    json.dump(results, f, indent=2)
log("results saved")

# Luu checkpoint INT8
torch.save({
    "generator_state_dict": gen_int8.state_dict(),
    "hidden_dim": 512, "prefix_length": 128, "levels": LEVELS,
    "n_layers": 8, "n_heads": 8, "sft": True, "quantized": "int8",
}, f"{OUT}/ckpt/sft_generator_int8.pt")
log(f"INT8 checkpoint: {OUT}/ckpt/sft_generator_int8.pt")

print("\nDONE")
