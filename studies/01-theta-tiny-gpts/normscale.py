"""Does rescaling tensors before Theta (and undoing it after) help beyond LayerNorms?

    python normscale.py --pattern AAAAA --seed 1337

Settings, each compared with the plain round trip of the same model:
  none            plain round trip
  ln_both x4      LayerNorm biases x4, gains' deviation from 1 x4 (the first fix tried)
  bias_all x4     the same for every 1-D vector: all biases x4, LayerNorm gains' deviation from 1 x4
  std T           every tensor rescaled so its standard deviation is T (LayerNorm gains: their deviation from 1),
                  one stored number per tensor, undone after decoding. Tried for each T in --targets.
Only the copy Theta sees is changed. Appends rows to exp/normscale.csv.
"""
import argparse
import os

import torch
from theta import WeightSpacePipeline

from tinygpt import GPT, load_model, load_val_ids, val_loss

ap = argparse.ArgumentParser()
ap.add_argument("--pattern", default="AAAAA")
ap.add_argument("--seed", default="1337")
ap.add_argument("--n_embd", type=int, default=128)
ap.add_argument("--labels", choices=["real"], default="real")
ap.add_argument("--targets", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
ap.add_argument("--targets_only", action="store_true", help="skip the plain, ln_both and bias_all settings")
ap.add_argument("--theta", default="weightspacelabs/theta-200M")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--batches", type=int, default=100)
ap.add_argument("--out", default="exp/normscale.csv")
args = ap.parse_args()

lape = torch.load(f"lape/d{args.n_embd}_{args.pattern}.pt")
model = load_model(f"exp/d128_lr0.003_{args.pattern}_s{args.seed}/model.pt", args.n_embd, args.pattern)
orig = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
vocab = orig["token_embedding_table.weight"].shape[0]
val_ids = load_val_ids()
pipeline = WeightSpacePipeline.from_pretrained(args.theta).to(args.device)
is_gain = {k: "ln" in k and k.endswith(".weight") for k in orig}


def centred(k, v):
    return v - 1 if is_gain[k] else v


def uncentred(k, v):
    return v + 1 if is_gain[k] else v


def factors(setting):
    """One number per tensor: what the (centred) tensor is multiplied by before Theta."""
    name, value = setting
    f = {}
    for k, v in orig.items():
        if name == "none":
            f[k] = 1.0
        elif name == "ln_both":
            f[k] = value if "ln" in k else 1.0
        elif name == "bias_all":
            f[k] = value if v.ndim == 1 else 1.0
        elif name == "std":
            s = centred(k, v).std().item()
            f[k] = value / s if s > 1e-8 else 1.0
    return f


def loss(sd):
    m = GPT(vocab, args.n_embd, args.pattern)
    m.load_state_dict(sd)
    return val_loss(m, val_ids, args.device, batches=args.batches)


def round_trip(setting):
    f = factors(setting)
    seen = {k: uncentred(k, centred(k, v) * f[k]) for k, v in orig.items()}
    m = GPT(vocab, args.n_embd, args.pattern)
    m.load_state_dict(seen)
    dec = {k: v.detach().cpu().float() for k, v in pipeline.decode(pipeline.encode(m.cpu(), lape=lape), lape=lape).state_dict.items()}
    back = {k: uncentred(k, centred(k, dec[k]) / f[k]) for k in orig}
    num = sum(((back[k] - orig[k]) ** 2).sum() for k in orig)
    den = sum((orig[k] ** 2).sum() for k in orig)
    return loss(back), (num / den).sqrt().item()


trained = loss(orig)
settings = ([] if args.targets_only else [("none", 1.0), ("ln_both", 4.0), ("bias_all", 4.0)]) + [("std", t) for t in args.targets]
new = not os.path.exists(args.out)
with open(args.out, "a") as f:
    if new:
        f.write("pattern,seed,labels,setting,value,trained,round_trip,rel_error\n")
    for s in settings:
        val, err = round_trip(s)
        print(f"{args.pattern} s{args.seed} {s[0]} {s[1]:g}: val {val:.4f} (trained {trained:.4f}), relative weight error {err:.3f}")
        f.write(f"{args.pattern},{args.seed},{args.labels},{s[0]},{s[1]},{trained:.4f},{val:.4f},{err:.4f}\n")
