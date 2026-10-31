"""Smoke test MoE-NCM: sinh chuyện từ checkpoint hiện tại."""
import sys, torch, time
sys.path.insert(0, "/marimo/jiker_dev/jiker")
from jiker.tokenizer.bpe import VietnameseBPETokenizer
from jiker.tokenizer.vqvae import MultiscaleVQVAE
from jiker.model.moe_generator import MoENextConceptTransformer

tok = VietnameseBPETokenizer("/marimo/jiker_run/bpe/vocab.json")
ck = torch.load("/marimo/jiker_run/ckpt/tokenizer_best.pt", map_location="cpu", weights_only=False)
vq = MultiscaleVQVAE(vocab_size=ck["vocab_size"], target_length=ck["levels"][-1],
                     embed_dim=ck["embed_dim"], levels=ck["levels"], codebook_size=ck["codebook_size"])
vq.load_state_dict(ck["model_state_dict"])
vq = vq.cuda().eval()

mck = torch.load("/marimo/jiker_run/ckpt/moe_generator_best.pt", map_location="cpu", weights_only=False)
print(f"Checkpoint: step {mck.get('step', '?')}, best_val {mck.get('best_val', '?')}")
gen = MoENextConceptTransformer(
    vqvae=vq, n_layers=mck["n_layers"], n_heads=mck["n_heads"],
    hidden_dim=mck["hidden_dim"], prefix_length=mck["prefix_length"],
    num_experts=mck["num_experts"], top_k=mck["top_k"],
    expert_dim=mck["expert_dim"],
).cuda()
gen.load_state_dict(mck["generator_state_dict"])
gen.eval()
print(f"Model loaded: {sum(p.numel() for p in gen.parameters())/1e6:.0f}M params")

def pids(text, length=128):
    ids = tok.encode(text, add_eos=False)[-length:]
    return [tok.pad_token_id] * (length - len(ids)) + ids

prompts = [
    ("K\u1ec3 em nghe m\u1ed9t c\u00e2u chuy\u1ec7n nha", "affectionate"),
    ("\u0110\u1ecdc truy\u1ec7n cho em nghe", "caring"),
    ("H\u00f4m nay tr\u1eddi \u0111\u1eb9p kh\u00f4ng em?", "playful"),
]

for msg, mood in prompts:
    prompt = f"[{mood}] <user> {msg} <jiker>"
    pfx = torch.tensor([pids(prompt)], dtype=torch.long).cuda()
    t0 = time.time()
    try:
        tokens, _ = gen.generate(pfx, temperature=0.9, top_k=40)
        dt = (time.time() - t0) * 1000
        story = tok.decode(tokens[0].tolist())
        print(f"\n[{mood} | {dt:.0f}ms]")
        print(story[:350])
    except Exception as e:
        print(f"\n[{mood}] ERROR: {type(e).__name__}: {e}")

# Expert routing
print("\n--- Expert usage ---")
for i in [0, 5, 11]:
    if i < len(gen.blocks):
        usage = gen.blocks[i].moe.expert_usage
        active = (usage > 0.001).sum().item()
        print(f"Layer {i}: {active}/40 active, min={usage.min():.4f} max={usage.max():.4f}")
