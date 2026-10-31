"""Test MoE-NCM 500M: build + NaN check + speed + expert balance."""
import sys, time, math
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/marimo/jiker_dev/jiker")
from jiker.model.moe_generator import MoENextConceptTransformer
from jiker.tokenizer.vqvae import MultiscaleVQVAE
from jiker.tokenizer.bpe import VietnameseBPETokenizer
from jiker.engine.corruption import ConditioningCorruptor

print("=" * 60)
print("MoE-NCM 500M: Build + NaN Test + Speed")
print("=" * 60)

tok = VietnameseBPETokenizer("/marimo/jiker_run/bpe/vocab.json")
ck = torch.load("/marimo/jiker_run/ckpt/tokenizer_best.pt", map_location="cpu", weights_only=False)
vqvae = MultiscaleVQVAE(vocab_size=ck["vocab_size"], target_length=ck["levels"][-1],
                        embed_dim=ck["embed_dim"], levels=ck["levels"], codebook_size=ck["codebook_size"])
vqvae.load_state_dict(ck["model_state_dict"])
vqvae = vqvae.cuda().eval()
for p in vqvae.parameters(): p.requires_grad_(False)

net = MoENextConceptTransformer(
    vqvae=vqvae, n_layers=12, n_heads=16, hidden_dim=1024,
    prefix_length=128, dropout=0.1,
    num_experts=40, top_k=4, expert_dim=320,
).cuda()

n_params = sum(p.numel() for p in net.parameters())
print(f"\nTotal params: {n_params/1e6:.0f}M ({n_params/1e9:.3f}B)")
free, total = torch.cuda.mem_get_info()
print(f"VRAM after build: {(total-free)/1e9:.1f} / {total/1e9:.0f} GB")

print("\n--- NaN Test: 100 steps ---")
train_stream = np.load("/marimo/jiker_run/train_stream.npy")
nsb = len(train_stream) // 64
story_blocks = train_stream[:nsb*64].reshape(nsb, 64)

corr = ConditioningCorruptor(num_levels=8, codebook_size=2048,
                               corruption_start=0.25, corruption_end=0.05)
LEVELS = [1, 4, 8, 16, 24, 32, 48, 64]
rwt = [l**(-0.5) for l in LEVELS]
sw = sum(rwt)
lwt = [w/sw for w in rwt]

opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.01)
net.train()

sr = "K\u1ec3 em nghe m\u1ed9t c\u00e2u chuy\u1ec7n nha"
rng = np.random.default_rng(42)

def pids(t, tok, length=128):
    ids = tok.encode(t, add_eos=False)[-length:]
    return [tok.pad_token_id] * (length - len(ids)) + ids

nan_count = 0
t_start = time.time()
for step in range(100):
    rows = rng.integers(0, nsb, size=32)
    tgt = torch.from_numpy(story_blocks[rows].astype(np.int64)).cuda()
    pfx = torch.tensor([pids(f"[caring] <user> {sr} <jiker>", tok) for _ in range(32)],
                       dtype=torch.long, device="cuda")

    with torch.no_grad():
        codes = vqvae.encode(tgt)
        zh = torch.zeros(32, 64, 256, device="cuda")
        blocks_in = []
        for k in range(7):
            ck_k = corr.corrupt(codes[k], k)
            zq = vqvae.vq.embeddings[k](ck_k)
            zh, nx = vqvae.vq.get_next_autoregressive_input(k, zh, zq)
            blocks_in.append(nx)
        stacked = torch.cat(blocks_in, 1)
    labels = torch.cat(codes, 1)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = net.forward_train(pfx, stacked)
        loss = 0.0
        curr = 0
        for k, lk in enumerate(LEVELS):
            ce = F.cross_entropy(logits[k].reshape(-1, logits[k].size(-1)),
                                  labels[:, curr:curr+lk].reshape(-1))
            loss = loss + lwt[k] * ce
            curr += lk
        aux = net.get_aux_loss()
        total_loss = loss + aux

    if torch.isnan(total_loss) or torch.isinf(total_loss):
        nan_count += 1
        print(f"  *** STEP {step}: NaN! loss={total_loss.item()}")
        break

    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)

    if step % 20 == 0:
        usage = net.blocks[0].moe.expert_usage
        dead = (usage < 0.001).sum().item()
        print(f"  step {step:3d}: loss={total_loss.item():.4f} aux={aux.item():.4f} "
              f"dead={dead}/40 NaN={nan_count}")

dt = time.time() - t_start
free2, _ = torch.cuda.mem_get_info()
usage = net.blocks[0].moe.expert_usage
print(f"\n--- Results ---")
print(f"100 steps in {dt:.1f}s ({100/dt:.1f} it/s)")
print(f"NaN: {nan_count}/100")
print(f"Peak VRAM: {(total-free2)/1e9:.1f} GB")
print(f"Expert usage: min={usage.min():.4f} max={usage.max():.4f} mean={usage.mean():.4f}")
print(f"\n{'PASS' if nan_count == 0 else 'FAIL: NaN detected'}")
