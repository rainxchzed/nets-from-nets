"""Does Theta flatten every small-spread vector, not only LayerNorm biases?

    python scale_check.py --pattern AAAAA --seed 1337

One round trip, then for every vector in the model, how much of it comes back:
  1-D tensors (LayerNorm gains and biases, linear-layer biases): the whole vector
  2-D tensors (weight matrices, embeddings): each row separately
"slope" is (original . rebuilt) / (original . original): 1 means kept, 0 means flattened to zero.
LayerNorm gains are measured as their deviation from 1.
Appends rows to exp/scale_check.csv.
"""
import argparse
import csv
import os

import torch
from theta import WeightSpacePipeline

from tinygpt import GPT, load_model

ap = argparse.ArgumentParser()
ap.add_argument("--pattern", default="AAAAA")
ap.add_argument("--seed", default="1337")
ap.add_argument("--n_embd", type=int, default=128)
ap.add_argument("--labels", choices=["real"], default="real")
ap.add_argument("--theta", default="weightspacelabs/theta-200M")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--std_target", type=float, default=0.0,
                help="if > 0, rescale every tensor to this standard deviation before Theta and undo it after")
ap.add_argument("--out", default="exp/scale_check.csv")
args = ap.parse_args()

lape = torch.load(f"lape/d{args.n_embd}_{args.pattern}.pt")
model = load_model(f"exp/d128_lr0.003_{args.pattern}_s{args.seed}/model.pt", args.n_embd, args.pattern)
orig = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
pipeline = WeightSpacePipeline.from_pretrained(args.theta).to(args.device)
gain = {k: "ln" in k and k.endswith(".weight") for k in orig}
fac = {}
for k, v in orig.items():
    s = (v - 1 if gain[k] else v).std().item()
    fac[k] = args.std_target / s if args.std_target > 0 and s > 1e-8 else 1.0
seen = {k: (v - 1) * fac[k] + 1 if gain[k] else v * fac[k] for k, v in orig.items()}
m = GPT(orig["token_embedding_table.weight"].shape[0], args.n_embd, args.pattern)
m.load_state_dict(seen)
raw = {k: v.detach().cpu().float() for k, v in pipeline.decode(pipeline.encode(m.cpu(), lape=lape), lape=lape).state_dict.items()}
dec = {k: (raw[k] - 1) / fac[k] + 1 if gain[k] else raw[k] / fac[k] for k in orig}


def kind_of(k, t):
    if "ln" in k:
        return "ln_gain" if k.endswith(".weight") else "ln_bias"
    if t.ndim == 1:
        return "bias"
    if "embedding" in k:
        return "embedding_row"
    return "weight_row"


def measure(o, d):
    oo = (o * o).sum().item()
    slope = (o * d).sum().item() / oo if oo > 0 else float("nan")
    return o.std().item(), o.abs().mean().item(), slope


rows = []
for k, o in orig.items():
    d = dec[k]
    kind = kind_of(k, o)
    if kind == "ln_gain":
        o, d = o - 1, d - 1
    if o.ndim == 1:
        std, mabs, slope = measure(o, d)
        rows.append(dict(pattern=args.pattern, seed=args.seed, labels=args.labels, tensor=k, kind=kind, row=-1,
                         size=o.numel(), std=round(std, 5), mean_abs=round(mabs, 5), slope=round(slope, 4)))
    else:
        for i in range(o.shape[0]):
            std, mabs, slope = measure(o[i], d[i])
            rows.append(dict(pattern=args.pattern, seed=args.seed, labels=args.labels, tensor=k, kind=kind, row=i,
                             size=o.shape[1], std=round(std, 5), mean_abs=round(mabs, 5), slope=round(slope, 4)))

new = not os.path.exists(args.out)
with open(args.out, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    if new:
        w.writeheader()
    w.writerows(rows)

for kind in ["ln_gain", "ln_bias", "bias", "weight_row", "embedding_row"]:
    r = [x for x in rows if x["kind"] == kind]
    if r:
        flat = sum(x["slope"] < 0.5 for x in r)
        print(f"{kind:14s} {len(r):6d} vectors  median std {sorted(x['std'] for x in r)[len(r) // 2]:.4f}  "
              f"flattened (slope < 0.5): {flat}")
