"""Causal test of the "small biases get flattened" finding: make LayerNorms bigger without changing the function.

    python ln_rescale.py --pattern AAAAA --seed 1337 --scales 0.5 1 2 4

For each scale c: every LayerNorm gain and bias is multiplied by c, and the layer that reads it
(q/k/v for ln1, FFN up for ln2, the output head for ln_f) is divided by c. The model computes exactly
the same thing (checked), but its LayerNorm biases now have c times the spread.
If Theta flattens biases because their spread is small, c = 2 or 4 should stop the flattening and lower
the round-trip loss, and c = 0.5 should make it worse. Catch: the layers that were divided by c become
smaller too, so they might get flattened instead; their weight error is recorded to check.
Appends rows to exp/ln_rescale.csv.
"""
import argparse
import os

import torch
from theta import WeightSpacePipeline

from tinygpt import GPT, load_model, load_val_ids, val_loss

ap = argparse.ArgumentParser()
ap.add_argument("--pattern", default="AAAAA")
ap.add_argument("--seed", default="1337")
ap.add_argument("--scales", type=float, nargs="+", default=[0.5, 1, 2, 4])
ap.add_argument("--n_embd", type=int, default=128)
ap.add_argument("--theta", default="weightspacelabs/theta-200M")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--batches", type=int, default=100)
ap.add_argument("--out", default="exp/ln_rescale.csv")
ap.add_argument("--labels", choices=["real"], default="real")
args = ap.parse_args()

lape = torch.load(f"lape/d{args.n_embd}_{args.pattern}.pt")
model = load_model(f"exp/d128_lr0.003_{args.pattern}_s{args.seed}/model.pt", args.n_embd, args.pattern)
orig = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
vocab = orig["token_embedding_table.weight"].shape[0]
val_ids = load_val_ids()
pipeline = WeightSpacePipeline.from_pretrained(args.theta).to(args.device)


def readers(ln_key):
    """The weight matrices that read this LayerNorm's output."""
    if ln_key == "ln_f":
        return ["lm_head.weight"]
    block, which = ln_key.rsplit(".", 1)
    if which == "ln1":
        return [k for k in orig if k.startswith(block + ".sa.heads.") and k.endswith(".weight")]
    return [block + ".ffwd.net.0.weight"]


lns = sorted({k.rsplit(".", 1)[0] for k in orig if "ln" in k})


def rescaled(c):
    sd = {k: v.clone() for k, v in orig.items()}
    for ln in lns:
        sd[ln + ".weight"] *= c
        sd[ln + ".bias"] *= c
        for r in readers(ln):
            sd[r] /= c
    return sd


def loss(sd):
    m = GPT(vocab, args.n_embd, args.pattern)
    m.load_state_dict(sd)
    return val_loss(m, val_ids, args.device, batches=args.batches)


reader_keys = sorted({r for ln in lns for r in readers(ln)})
new = not os.path.exists(args.out)
for c in args.scales:
    sd = rescaled(c)
    m = GPT(vocab, args.n_embd, args.pattern)
    m.load_state_dict(sd)
    dec = {k: v.detach().cpu().float() for k, v in pipeline.decode(pipeline.encode(m.cpu(), lape=lape), lape=lape).state_dict.items()}
    same = loss(sd)
    rt = loss(dec)
    slopes = []
    for ln in lns:
        o, d = sd[ln + ".bias"], dec[ln + ".bias"]
        slopes.append(((o * d).sum() / (o * o).sum()).item())
    flattened = sum(s < 0.5 for s in slopes)
    rel = lambda ks: (torch.cat([(dec[k] - sd[k]).flatten() for k in ks]).norm() / torch.cat([sd[k].flatten() for k in ks]).norm()).item()
    print(f"{args.pattern} s{args.seed} c={c}: same function {same:.4f} | round trip {rt:.4f} | "
          f"flattened biases {flattened}/{len(lns)} (mean slope {sum(slopes) / len(slopes):.2f}) | "
          f"reader weight error {rel(reader_keys):.3f} | LayerNorm error {rel([ln + s for ln in lns for s in ('.weight', '.bias')]):.3f}")
    with open(args.out, "a") as f:
        if new:
            f.write("pattern,seed,scale,val_same_function,val_round_trip,flattened_biases,n_layernorms,mean_bias_slope,reader_relerr,ln_relerr\n")
            new = False
        f.write(f"{args.pattern},{args.seed},{c},{same:.4f},{rt:.4f},{flattened},{len(lns)},{sum(slopes) / len(slopes):.3f},"
                f"{rel(reader_keys):.4f},{rel([ln + s for ln in lns for s in ('.weight', '.bias')]):.4f}\n")
