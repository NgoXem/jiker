"""Test sức mạnh MoE 535M sau post-train: chat + chemistry + psychology + story."""
import sys, time
import torch

sys.path.insert(0, "/marimo/jiker_dev/jiker")
from jiker.tokenizer.bpe import VietnameseBPETokenizer
from jiker.tokenizer.vqvae import MultiscaleVQVAE
from jiker.model.moe_generator import MoENextConceptTransformer

OUT = "/marimo/jiker_run"
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

tok = VietnameseBPETokenizer(f"{OUT}/bpe/vocab.json")
ck = torch.load(f"{OUT}/ckpt/tokenizer_best.pt", map_location="cpu", weights_only=False)
vqvae = MultiscaleVQVAE(vocab_size=ck["vocab_size"], target_length=ck["levels"][-1],
                        embed_dim=ck["embed_dim"], levels=ck["levels"],
                        codebook_size=ck["codebook_size"])
vqvae.load_state_dict(ck["model_state_dict"])
vqvae = vqvae.cuda().eval()

mck = torch.load(f"{OUT}/ckpt/moe_pt_generator_best.pt", map_location="cpu", weights_only=False)
gen = MoENextConceptTransformer(
    vqvae=vqvae, n_layers=mck["n_layers"], n_heads=mck["n_heads"],
    hidden_dim=mck["hidden_dim"], prefix_length=mck["prefix_length"],
    num_experts=mck["num_experts"], top_k=mck["top_k"],
    expert_dim=mck["expert_dim"],
).cuda()
gen.load_state_dict(mck["generator_state_dict"])
gen.eval()
log(f"MoE post-train loaded: {sum(p.numel() for p in gen.parameters())/1e6:.0f}M")

def pids(text, length=128):
    ids = tok.encode(text, add_eos=False)[-length:]
    return [tok.pad_token_id] * (length - len(ids)) + ids

def chat(msg, mood, temp=0.8):
    prompt = f"[{mood}] <user> {msg} <jiker>"
    pfx = torch.tensor([pids(prompt)], dtype=torch.long).cuda()
    t0 = time.time()
    tokens, _ = gen.generate(pfx, temperature=temp, top_k=40)
    dt = (time.time() - t0) * 1000
    return tok.decode(tokens[0].tolist()), dt

print("\n" + "=" * 65)
print("TEST S\u1ee8C M\u1ea0NH MOE 535M SAU POST-TRAIN (val 0.806)")
print("=" * 65)

# 1. CARING / EMOTIONAL SUPPORT
print("\n--- 1. Caring / Emotional Support ---")
tests_caring = [
    ("Anh m\u1ec7t qu\u00e1 r\u1ed3i em \u01a1i...", "caring"),
    ("H\u00f4m nay l\u00e0m vi\u1ec7c c\u1ea3 ng\u00e0y m\u1ec7t mu\u1ed1n ch\u1ebft", "caring"),
    ("Anh \u0111\u00f3i b\u1ee5ng qu\u00e1 em \u01a1i", "caring"),
]
for msg, mood in tests_caring:
    reply, dt = chat(msg, mood)
    print(f"\n[{mood} | {dt:.0f}ms] \"{msg}\"")
    print(f"  -> {reply[:200]}")

# 2. PLAYFUL / TEASING
print("\n--- 2. Playful / Teasing ---")
tests_playful = [
    ("H\u00f4m nay tr\u1eddi \u0111\u1eb9p kh\u00f4ng em?", "playful"),
    ("Em \u0111ang l\u00e0m g\u00ec \u0111\u00f3?", "playful"),
    ("K\u1ec3 chuy\u1ec7n vui \u0111i anh", "playful"),
]
for msg, mood in tests_playful:
    reply, dt = chat(msg, mood)
    print(f"\n[{mood} | {dt:.0f}ms] \"{msg}\"")
    print(f"  -> {reply[:200]}")

# 3. COMFORTING / PSYCHOLOGY
print("\n--- 3. Comforting / Psychology ---")
tests_psych = [
    ("H\u00f4m nay t\u00f4i c\u1ea3m th\u1ea5y bu\u1ed3n v\u00e0 kh\u00f4ng bi\u1ebft v\u00ec sao...", "comforting"),
    ("T\u00f4i th\u1ea5y m\u00ecnh kh\u00f4ng \u0111\u1ee7 t\u1ed1t...", "comforting"),
    ("L\u00e0m sao \u0111\u1ec3 vui h\u01a1n?", "playful"),
]
for msg, mood in tests_psych:
    reply, dt = chat(msg, mood)
    print(f"\n[{mood} | {dt:.0f}ms] \"{msg}\"")
    print(f"  -> {reply[:200]}")

# 4. CHEMISTRY
print("\n--- 4. Chemistry ---")
tests_chem = [
    ("N\u01b0\u1edbc c\u00f3 c\u00f4ng th\u1ee9c h\u00f3a h\u1ecdc l\u00e0 g\u00ec em?", "helpful_code"),
    ("B\u1ea3ng tu\u1ea7n ho\u00e0n c\u00f3 bao nhi\u00eau nguy\u00ean t\u1ed1?", "helpful_code"),
    ("Kim c\u01b0\u01a1ng l\u00e0 g\u00ec v\u1ec1 m\u1eb7t h\u00f3a h\u1ecdc?", "helpful_code"),
]
for msg, mood in tests_chem:
    reply, dt = chat(msg, mood)
    print(f"\n[{mood} | {dt:.0f}ms] \"{msg}\"")
    print(f"  -> {reply[:200]}")

# 5. MATH
print("\n--- 5. Math (ki\u1ec3m tra c\u00f3 ti\u1ebfn b\u1ed9 kh\u00f4ng) ---")
tests_math = [
    ("2+2 b\u1eb1ng m\u1ea5y em?", "reasoning"),
    ("5 c\u1ed9ng 3 b\u1eb1ng bao nhi\u00eau?", "reasoning"),
    ("10 tr\u1eeb 4 b\u1eb1ng m\u1ea5y?", "reasoning"),
]
for msg, mood in tests_math:
    reply, dt = chat(msg, mood)
    print(f"\n[{mood} | {dt:.0f}ms] \"{msg}\"")
    print(f"  -> {reply[:200]}")

# 6. STORY
print("\n--- 6. Story ---")
reply, dt = chat("K\u1ec3 em nghe m\u1ed9t c\u00e2u chuy\u1ec7n nha", "affectionate")
print(f"\n[story | {dt:.0f}ms]")
print(f"  -> {reply[:300]}")

# 7. DIVERSITY TEST
print("\n--- 7. Diversity (c\u00f9ng c\u00e2u, 3 l\u1ea7n) ---")
for i in range(3):
    reply, dt = chat("H\u00f4m nay tr\u1eddi \u0111\u1eb9p kh\u00f4ng em?", "playful", temp=0.9)
    print(f"\n[l\u1ea7n {i+1} | {dt:.0f}ms]")
    print(f"  -> {reply[:150]}")

# Expert routing summary
print("\n--- Expert Routing ---")
for i in [0, 3, 6, 11]:
    usage = gen.blocks[i].moe.expert_usage
    active = (usage > 0.001).sum().item()
    print(f"  Layer {i:2d}: {active:2d}/40 active")

print("\nDONE")
