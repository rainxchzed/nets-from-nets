"""Better ways to rescale weights before Theta? Compares rescaling schemes on one model.

    python normscale2.py --pattern AAAAA --seed 1337

Every scheme changes only the copy Theta sees: each row r becomes (r - m) * s before encoding and
y / s + m after decoding, with m and s stored next to the latents.
  plain        no change
  tensor T     one scale per tensor, so its standard deviation is T (LayerNorm gains centred on 1). The Study 1 fix.
  tensor_up T  the same, but only ever scales up: s = max(1, T / std). Tensors that are already large are left alone.
  row T        one scale per row (the unit Theta cuts into tokens), each row to standard deviation T.
  row_z T      one mean and one scale per row: each row centred on its mean, then to standard deviation T.
  tuned        one scale per tensor, each picked from --grid by that tensor's own reconstruction error.
               Uses only the weights, no data.
Reported per scheme: validation loss after the round trip, relative weight error, rows flattened
(slope of rebuilt on original below 0.5) and how many extra numbers have to be stored.
Appends rows to exp/normscale2.csv.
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
ap.add_argument("--lr", default="0.003", help="learning rate in the run folder name")
ap.add_argument("--labels", choices=["real"], default="real")
ap.add_argument("--targets", type=float, nargs="+", default=[0.2, 0.3, 0.5])
ap.add_argument("--grid", type=float, nargs="+", default=[0.1, 0.15, 0.2, 0.3, 0.5, 1.0])
ap.add_argument("--theta", default="weightspacelabs/theta-200M")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--batches", type=int, default=100)
ap.add_argument("--out", default="exp/normscale2.csv")
args = ap.parse_args()

lape = torch.load(f"lape/d{args.n_embd}_{args.pattern}.pt")
model = load_model(f"exp/d{args.n_embd}_lr{args.lr}_{args.pattern}_s{args.seed}/model.pt", args.n_embd, args.pattern)
orig = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
vocab = orig["token_embedding_table.weight"].shape[0]
val_ids = load_val_ids()
pipeline = WeightSpacePipeline.from_pretrained(args.theta).to(args.device)
is_gain = {k: "ln" in k and k.endswith(".weight") for k in orig}


def rows_of(v):
    return v.reshape(1, -1) if v.ndim <= 1 else v.reshape(v.shape[0], -1)


def centre(k, r):
    return torch.full((1, 1), 1.0 if is_gain[k] else 0.0)


def safe(target, std):
    return torch.where(std > 1e-8, target / std.clamp_min(1e-8), torch.ones_like(std))


def plan(scheme, t=None, per_tensor=None):
    """{key: (m, s)} for every tensor, each broadcastable against rows_of(tensor)."""
    p = {}
    for k, v in orig.items():
        r = rows_of(v)
        if scheme == "plain":
            m, s = torch.zeros(1, 1), torch.ones(1, 1)
        elif scheme in ("tensor", "tensor_up", "tuned"):
            m = centre(k, r)
            target = per_tensor[k] if scheme == "tuned" else t
            s = safe(torch.tensor(target), (r - m).std()).reshape(1, 1)
            if scheme == "tensor_up":
                s = s.clamp_min(1.0)
        elif scheme == "row":
            m = centre(k, r)
            s = safe(torch.tensor(t), (r - m).std(dim=1, keepdim=True))
        elif scheme == "row_z":
            m = r.mean(dim=1, keepdim=True)
            s = safe(torch.tensor(t), r.std(dim=1, keepdim=True))
        p[k] = (m, s)
    return p


def stored(scheme):
    n_tensors, n_rows = len(orig), sum(rows_of(v).shape[0] for v in orig.values())
    return {"plain": 0, "tensor": n_tensors, "tensor_up": n_tensors, "tuned": n_tensors,
            "row": n_rows, "row_z": 2 * n_rows}[scheme]


def loss(sd):
    m = GPT(vocab, args.n_embd, args.pattern)
    m.load_state_dict(sd)
    return val_loss(m, val_ids, args.device, batches=args.batches)


def round_trip(p):
    seen = {k: ((rows_of(v) - p[k][0]) * p[k][1]).reshape(v.shape) for k, v in orig.items()}
    m = GPT(vocab, args.n_embd, args.pattern)
    m.load_state_dict(seen)
    dec = pipeline.decode(pipeline.encode(m.cpu(), lape=lape), lape=lape).state_dict
    return {k: (rows_of(dec[k].detach().cpu().float()) / p[k][1] + p[k][0]).reshape(orig[k].shape) for k in orig}


def tensor_errors(back):
    """Relative error per tensor, LayerNorm gains measured as their deviation from 1."""
    out = {}
    for k, v in orig.items():
        c = 1.0 if is_gain[k] else 0.0
        o, b = v - c, back[k] - c
        out[k] = ((b - o).norm() / o.norm().clamp_min(1e-12)).item()
    return out


def measure(back):
    num = sum(((back[k] - orig[k]) ** 2).sum() for k in orig)
    den = sum((orig[k] ** 2).sum() for k in orig)
    flat = total = 0
    for k, v in orig.items():
        c = 1.0 if is_gain[k] else 0.0
        o, b = rows_of(v) - c, rows_of(back[k]) - c
        oo = (o * o).sum(dim=1)
        ok = oo > 0
        slope = (o * b).sum(dim=1)[ok] / oo[ok]
        flat += int((slope < 0.5).sum())
        total += int(ok.sum())
    return loss(back), (num / den).sqrt().item(), flat, total


trained = loss(orig)
new = not os.path.exists(args.out)
f = open(args.out, "a")
if new:
    f.write("pattern,seed,n_embd,labels,scheme,target,trained,round_trip,rel_error,flattened_rows,rows,stored_numbers\n")


def report(scheme, target, back):
    val, err, flat, total = measure(back)
    print(f"{args.pattern} d{args.n_embd} s{args.seed} {scheme:9s} {target:<5}: val {val:.4f} (trained {trained:.4f}), "
          f"rel error {err:.3f}, flattened rows {flat}/{total}, stored {stored(scheme)}", flush=True)
    f.write(f"{args.pattern},{args.seed},{args.n_embd},{args.labels},{scheme},{target},{trained:.4f},{val:.4f},"
            f"{err:.4f},{flat},{total},{stored(scheme)}\n")
    f.flush()


report("plain", 0, round_trip(plan("plain")))

errors = {}
for g in sorted(set(args.grid) | set(args.targets)):
    back = round_trip(plan("tensor", g))
    errors[g] = tensor_errors(back)
    report("tensor", g, back)
best = {k: min(errors, key=lambda g: errors[g][k]) for k in orig}
report("tuned", 0, round_trip(plan("tuned", per_tensor=best)))
print("tuned targets:", {k: best[k] for k in list(best)[:8]}, "...", flush=True)

for scheme in ("tensor_up", "row", "row_z"):
    for t in args.targets:
        report(scheme, t, round_trip(plan(scheme, t)))
f.close()
