"""Splits the LayerNorm effect: gains vs biases vs only the small (flattened) biases.

    python ln_split.py --model exp/d128_lr0.003_AAAAA_s1337/model.pt --n_embd 128 --pattern AAAAA

One round trip through Theta, then val loss for:
  trained, round trip,
  gains back        every LayerNorm .weight put back exactly
  biases back       every LayerNorm .bias put back exactly
  small biases back LayerNorm biases with std < --threshold put back
  all LN back       everything LayerNorm put back
  random back       the same number of random non-LayerNorm weights as "gains back" (control)
Appends one row to exp/ln_split.csv.
"""
import argparse
import os

import torch
from theta import WeightSpacePipeline

from tinygpt import GPT, load_model, load_val_ids, val_loss

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--n_embd", type=int, required=True)
ap.add_argument("--pattern", required=True)
ap.add_argument("--theta", default="weightspacelabs/theta-200M")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--lape", default=None, help="label file (default lape/d{n_embd}_{pattern}.pt)")
ap.add_argument("--batches", type=int, default=100)
ap.add_argument("--threshold", type=float, default=0.14)
ap.add_argument("--out", default="exp/ln_split.csv")
args = ap.parse_args()

lape = torch.load(args.lape or f"lape/d{args.n_embd}_{args.pattern}.pt")
model = load_model(args.model, args.n_embd, args.pattern)
vocab = model.token_embedding_table.weight.shape[0]
pipeline = WeightSpacePipeline.from_pretrained(args.theta).to(args.device)
decoded = pipeline.decode(pipeline.encode(model.cpu(), lape=lape), lape=lape)

orig = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
dec = {k: v.detach().cpu().float() for k, v in decoded.state_dict.items()}
val_ids = load_val_ids()


def measure(weights):
    m = GPT(vocab, args.n_embd, args.pattern)
    m.load_state_dict(weights)
    return val_loss(m, val_ids, args.device, batches=args.batches)


def put_back(keys):
    fixed = {k: v.clone() for k, v in dec.items()}
    for k in keys:
        fixed[k] = orig[k].clone()
    return fixed


def put_back_random(count, seed=0):
    keys = [k for k in orig if "ln" not in k]
    o_flat = torch.cat([orig[k].flatten() for k in keys])
    d_flat = torch.cat([dec[k].flatten() for k in keys])
    idx = torch.randperm(o_flat.numel(), generator=torch.Generator().manual_seed(seed))[:count]
    d_flat[idx] = o_flat[idx]
    fixed = {k: v.clone() for k, v in dec.items()}
    start = 0
    for k in keys:
        size = orig[k].numel()
        fixed[k] = d_flat[start:start + size].view_as(orig[k])
        start += size
    return fixed


ln = [k for k in orig if "ln" in k]
gains = [k for k in ln if k.endswith(".weight")]
biases = [k for k in ln if k.endswith(".bias")]
small = [k for k in biases if orig[k].std() < args.threshold]
n_gains = sum(orig[k].numel() for k in gains)

r = {
    "trained": measure(orig),
    "round_trip": measure(dec),
    "gains_back": measure(put_back(gains)),
    "biases_back": measure(put_back(biases)),
    "small_biases_back": measure(put_back(small)),
    "all_ln_back": measure(put_back(ln)),
    "random_back": measure(put_back_random(n_gains)),
}
dmg = r["round_trip"] - r["trained"]
print(args.model)
for k, v in r.items():
    share = (r["round_trip"] - v) / dmg if k not in ("trained", "round_trip") else 0
    print(f"  {k:18} {v:.4f}  removes {share:.1%} of the damage")

new = not os.path.exists(args.out)
with open(args.out, "a") as f:
    if new:
        f.write("model,pattern,n_small," + ",".join(r) + "\n")
    f.write(f"{args.model},{args.pattern},{len(small)}," + ",".join(f"{v:.4f}" for v in r.values()) + "\n")
