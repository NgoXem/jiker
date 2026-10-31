"""Benchmark MoE-NCM 535M: val loss + story quality + expert routing + speed."""
import sys, time, json
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/marimo/jiker_dev/jiker")
from jiker.tokenizer.bpe import VietnameseBPETokenizer
from jiker.tokenizer.vqvae import MultiscaleVQVAE
from jiker.model.moe_generator import MoENextConceptTransformer
from jiker.model.generator import JikerNextConceptTransformer
from jiker.engine.corruption import ConditioningCorruptor

OUT = "/marimo/jiker_run"
CTX, PL = 64, 128
LEVELS = [1, 4, 8, 16, 24, 32, 48, 64]
ED, CB, K = 256, 2048, len(LEVELS)

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

tok = VietnameseBPETokenizer(f"{OUT}/bpe/vocab.json")
ck = torch.load(f"{OUT}/ckpt/tokenizer_best.pt", map_location="cpu", weights_only=False)
vq = MultiscaleVQVAE(vocab_size=ck["vocab_size"], target_length=ck["levels"][-1],
                     embed_dim=ck["embed_dim"], levels=ck["levels"], codebook_size=ck["codebook_size"])
vq.load_state_dict(ck["model_state_dict"])
vq = vq.to("cuda").eval()
for p in vq.parameters(): p.requires_grad_(False)

corr = ConditioningCorruptor(num_levels=K, codebook_size=CB, corruption_start=0.25, corruption_end=0.05)
rwt = [l ** (-0.5) for l in LEVELS]
sw = sum(rwt)
lwt = [w / sw for w in rwt]

def pids(text, tok, length=PL):
    ids = tok.encode(text, add_eos=False)[-length:]
    return [tok.pad_token_id] * (length - len(ids)) + ids

def build_input(tgt, pfx):
    Bq = tgt.shape[0]
    with torch.no_grad():
        codes = vq.encode(tgt)
        zh = torch.zeros(Bq, CTX, ED, device="cuda")
        blocks = []
        for k in range(K - 1):
            ck_k = corr.corrupt(codes[k], k)
            zq = vq.vq.embeddings[k](ck_k)
            zh, nx = vq.vq.get_next_autoregressive_input(k, zh, zq)
            blocks.append(nx)
        return pfx, torch.cat(blocks, 1), torch.cat(codes, 1)

def val_loss(net, data, prefixes):
    net.eval()
    losses = []
    for i in range(0, len(data), 32):
        chunk = data[i:i+32]
        tgt = torch.tensor([c[1] for c in chunk], dtype=torch.long, device="cuda")
        pfx = torch.tensor([c[0] for c in chunk], dtype=torch.long, device="cuda")
        p, s, l = build_input(tgt, pfx)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = net.forward_train(p, s)
            loss = 0.0
            curr = 0
            for k, lk in enumerate(LEVELS):
                ce = F.cross_entropy(logits[k].reshape(-1, logits[k].size(-1)),
                                     l[:, curr:curr+lk].reshape(-1))
                loss = loss + lwt[k] * ce
                curr += lk
        losses.append(loss.item())
    net.train()
    return float(np.mean(losses))

def benchmark_gen(net, prompt, n=10):
    net.eval()
    pfx = torch.tensor([pids(prompt, tok)], dtype=torch.long, device="cuda")
    for _ in range(3): net.generate(pfx, temperature=0.9, top_k=40)
    torch.cuda.synchronize()
    times = []
    for _ in range(n):
        torch.cuda.synchronize()
        t = time.time()
        net.generate(pfx, temperature=0.9, top_k=40)
        torch.cuda.synchronize()
        times.append((time.time() - t) * 1000)
    net.train()
    return float(np.mean(times)), float(np.std(times))

def eval_metrics(net, samples):
    """Tinh distinct-2 va self-BLEU-2."""
    from collections import Counter
    def ngrams(text, n):
        words = text.lower().split()
        return set(tuple(words[i:i+n]) for i in range(len(words)-n+1))
    
    all_2grams = set()
    for s in samples:
        all_2grams |= ngrams(s, 2)
    total_words = sum(len(s.split()) for s in samples)
    distinct_2 = len(all_2grams) / max(1, total_words)
    
    # Repetition rate
    rep_scores = []
    for s in samples:
        words = s.lower().split()
        if len(words) > 1:
            unique_ratio = len(set(words)) / len(words)
            rep_scores.append(1 - unique_ratio)
    rep_rate = float(np.mean(rep_scores)) if rep_scores else 0
    
    return {"distinct_2": round(distinct_2, 4), "repetition_rate": round(rep_rate, 4)}

# ================================================================
# LOAD MODELS
# ================================================================
print("=" * 65)
print("BENCHMARK: Dense 35M vs MoE-NCM 535M")
print("=" * 65)

# Dense
dck = torch.load(f"{OUT}/ckpt/generator_best.pt", map_location="cpu", weights_only=False)
dense = JikerNextConceptTransformer(
    vqvae=vq, n_layers=dck.get("n_layers", 8), n_heads=dck.get("n_heads", 8),
    hidden_dim=dck.get("hidden_dim", 512), prefix_length=dck.get("prefix_length", PL),
).cuda()
dense.load_state_dict(dck["generator_state_dict"])
dense.eval()
log(f"Dense loaded: {sum(p.numel() for p in dense.parameters())/1e6:.0f}M")

# MoE
mck = torch.load(f"{OUT}/ckpt/moe_generator_best.pt", map_location="cpu", weights_only=False)
moe = MoENextConceptTransformer(
    vqvae=vq, n_layers=mck["n_layers"], n_heads=mck["n_heads"],
    hidden_dim=mck["hidden_dim"], prefix_length=mck["prefix_length"],
    num_experts=mck["num_experts"], top_k=mck["top_k"], expert_dim=mck["expert_dim"],
).cuda()
moe.load_state_dict(mck["generator_state_dict"])
moe.eval()
log(f"MoE loaded: {sum(p.numel() for p in moe.parameters())/1e6:.0f}M")

# ================================================================
# 1. STORY VAL LOSS
# ================================================================
print("\n--- 1. Story Val Loss ---")
val_stream = np.load(f"{OUT}/val_stream.npy")
nsv = min(len(val_stream) // CTX, 1024)
story_val = val_stream[:nsv * CTX].reshape(nsv, CTX)
SR = "K\u1ec3 em nghe m\u1ed9t c\u00e2u chuy\u1ec7n nha"
val_prefixes = [pids(f"[caring] <user> {SR} <jiker>", tok) for _ in range(nsv)]
val_data = [(val_prefixes[i], story_val[i].tolist()) for i in range(nsv)]

dv = val_loss(dense, val_data, val_prefixes)
mv = val_loss(moe, val_data, val_prefixes)
print(f"  Dense 35M: {dv:.4f}")
print(f"  MoE 535M:  {mv:.4f}")

# ================================================================
# 2. GENERATION SPEED
# ================================================================
print("\n--- 2. Generation Speed (8 tang, batch 1) ---")
prompt = f"[affectionate] <user> {SR} <jiker>"
dl, dl_s = benchmark_gen(dense, prompt)
ml, ml_s = benchmark_gen(moe, prompt)
print(f"  Dense 35M:  {dl:.0f}±{dl_s:.0f}ms")
print(f"  MoE 535M:   {ml:.0f}±{ml_s:.0f}ms")

# ================================================================
# 3. STORY QUALITY + METRICS
# ================================================================
print("\n--- 3. Story Quality ---")
prompts = [
    (f"[affectionate] <user> {SR} <jiker>", "affectionate"),
    (f"[caring] <user> \u0110\u1ecdc truy\u1ec7n cho em nghe <jiker>", "caring"),
    (f"[playful] <user> K\u1ec3 chuy\u1ec7n vui \u0111i anh <jiker>", "playful"),
]

for name, net in [("Dense 35M", dense), ("MoE 535M", moe)]:
    print(f"\n  [{name}]")
    stories = []
    for prompt, mood in prompts:
        pfx = torch.tensor([pids(prompt, tok)], dtype=torch.long, device="cuda")
        with torch.no_grad():
            tokens, _ = net.generate(pfx, temperature=0.8, top_k=40)
        story = tok.decode(tokens[0].tolist())
        stories.append(story)
        print(f"    [{mood}] {story[:120]}...")
    
    metrics = eval_metrics(net, stories)
    print(f"    distinct-2: {metrics['distinct_2']}, repetition: {metrics['repetition_rate']:.1%}")

# ================================================================
# 4. EXPERT ROUTING (MoE only)
# ================================================================
print("\n--- 4. Expert Routing Analysis ---")
for i in [0, 3, 6, 9, 11]:
    usage = moe.blocks[i].moe.expert_usage
    active = (usage > 0.001).sum().item()
    top_3 = torch.topk(usage, 3)
    print(f"  Layer {i:2d}: {active:2d}/40 active | top-3: "
          f"{', '.join(f'{v:.3f}' for v in top_3.values.tolist())}")

# ================================================================
# 5. SUMMARY TABLE
# ================================================================
print("\n" + "=" * 65)
print("TỔNG KẾT")
print("=" * 65)
print(f"\n{'':22s} {'Dense 35M':>12s} {'MoE 535M':>12s}")
print(f"{'Val loss (story)':22s} {dv:12.4f} {mv:12.4f}")
print(f"{'Params':22s} {'35M':>12s} {'535M':>12s}")
print(f"{'Active/token':22s} {'35M':>12s} {'102M':>12s}")
print(f"{'INT8 size':22s} {'35 MB':>12s} {'535 MB':>12s}")
print(f"{'Latency (ms)':22s} {dl:12.0f} {ml:12.0f}")
print(f"{'Tokens train':22s} {'480k':>12s} {'80k':>12s}")
print(f"{'Val / tokens':22s} {dv/480:12.4f} {mv/80:12.4f}")

results = {
    "dense": {"val_loss": dv, "latency_ms": dl, "params": "35M"},
    "moe": {"val_loss": mv, "latency_ms": ml, "params": "535M"},
}
with open(f"{OUT}/benchmark_results.json", "w") as f:
    json.dump(results, f, indent=2)
log("results saved")
print("\nDONE")
