"""Makes Theta's layer labels (LAPE) for one GPT shape. Needs HF_TOKEN and internet
that reaches Hugging Face's inference service.

    python make_lape.py --n_embd 64 --pattern AAAAAA
    python make_lape.py --n_embd 64 --pattern AAAAAA --dry_run    # only show what would be sent

Labels depend only on layer names and shapes, never on the weights, so one file serves every
seed of that pattern and width. Texts already embedded are kept in lape/cache.pt and never
sent twice, so other patterns mostly reuse them.
"""
import argparse
import os

import torch
from theta.lape import LAYER_PROMPT, layer_string

from tinygpt import GPT

ap = argparse.ArgumentParser()
ap.add_argument("--n_embd", type=int, required=True)
ap.add_argument("--pattern", required=True)
ap.add_argument("--vocab", type=int, default=500)
ap.add_argument("--batch", type=int, default=16, help="texts per request")
ap.add_argument("--provider", default="deepinfra",
                help="who runs Qwen3-Embedding-8B for Hugging Face: deepinfra (default) or auto")
ap.add_argument("--dry_run", action="store_true")
ap.add_argument("--random_for_testing", action="store_true",
                help="random vectors instead of Qwen; only to test the plumbing, results mean nothing")
args = ap.parse_args()

model = GPT(args.vocab, args.n_embd, args.pattern)
texts = {k: layer_string(k, tuple(v.shape))
         for k, v in model.state_dict().items() if v.is_floating_point() and v.numel()}
print(f"{len(texts)} tensors, for example:\n  " + "\n  ".join(list(texts.values())[:3]))

os.makedirs("lape", exist_ok=True)
cache_path = "lape/cache.pt"
cache = torch.load(cache_path) if os.path.exists(cache_path) else {}
todo = sorted({t for t in texts.values() if t not in cache})
print(f"{len(todo)} new texts to embed ({len(texts) - len(todo)} already in lape/cache.pt)")
if args.dry_run:
    raise SystemExit

if args.random_for_testing:
    for t in todo:
        cache[t] = torch.randn(4096)
elif todo:
    from huggingface_hub import InferenceClient
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("set HF_TOKEN first (a read token from huggingface.co/settings/tokens)")
    client = InferenceClient(model="Qwen/Qwen3-Embedding-8B", provider=args.provider,
                             api_key=os.environ["HF_TOKEN"])
    for i in range(0, len(todo), args.batch):
        chunk = todo[i:i + args.batch]
        out = client.feature_extraction([LAYER_PROMPT + t for t in chunk], normalize=False)
        for t, vec in zip(chunk, out, strict=True):
            vec = torch.as_tensor(vec, dtype=torch.float32)
            if vec.ndim != 1:
                raise SystemExit(f"expected one vector per text, got shape {tuple(vec.shape)}")
            cache[t] = vec
        torch.save(cache, cache_path)   # save as we go, so a dropped connection loses nothing
        print(f"  embedded {min(i + args.batch, len(todo))}/{len(todo)}")
torch.save(cache, cache_path)

out_path = f"lape/d{args.n_embd}_{args.pattern}.pt"
torch.save({k: cache[t] for k, t in texts.items()}, out_path)
print(f"saved {out_path}")