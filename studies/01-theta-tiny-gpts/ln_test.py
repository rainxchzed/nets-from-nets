"""Hypothesis test: does keeping the LayerNorms exact really reduce Theta's damage, and is that special to LayerNorm?

    python ln_test.py                       # all AAAAA seeds in exp/

For every model: one round trip through Theta, then val loss for
  all_theta     every weight decoded by Theta (the normal round trip)
  ln_exact      same, but the LayerNorm weights and biases put back exactly (0.25% of the weights)
  control       same, but the SAME NUMBER of randomly chosen non-LayerNorm weights put back exactly
                (--controls different random draws, averaged)
If LayerNorm is special, ln_exact helps a lot and control barely helps.
All comparisons are paired (same model, same round trip). Results: exp/theta_ln_test.csv (resumable).
"""
import argparse
import csv
import glob
import os
import re
import statistics

import torch
from theta import WeightSpacePipeline

from tinygpt import GPT, load_model, load_val_ids, val_loss

ap = argparse.ArgumentParser()
ap.add_argument("--models_dir", default="exp")
ap.add_argument("--pattern", default="AAAAA")
ap.add_argument("--n_embd", type=int, default=128)
ap.add_argument("--lr", default="0.003", help="learning rate in the run folder names")
ap.add_argument("--labels", choices=["real"], default="real")
ap.add_argument("--controls", type=int, default=3, help="random draws for the control")
ap.add_argument("--theta", default="weightspacelabs/theta-200M")
ap.add_argument("--batches", type=int, default=100)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--out", default="exp/theta_ln_test.csv")
args = ap.parse_args()

LN = re.compile(r"(\.ln1\.|\.ln2\.|^ln_f\.)")
COLUMNS = ["model", "pattern", "seed", "theta", "labels", "ln_weights", "all_weights",
           "val_before", "val_all_theta", "val_ln_exact", "val_control"]
lape = torch.load(os.path.join("lape", f"d{args.n_embd}_{args.pattern}.pt"))

paths = sorted(glob.glob(os.path.join(args.models_dir, f"d{args.n_embd}_lr{args.lr}_{args.pattern}_s*", "model.pt")))
done = set()
if os.path.exists(args.out):
    with open(args.out) as f:
        done = {(r["model"], r["labels"], r["theta"]) for r in csv.DictReader(f)}
todo = [p for p in paths if (os.path.abspath(p), args.labels, args.theta) not in done]
print(f"{len(paths)} models found, {len(todo)} to run")

if todo:
    val_ids = load_val_ids()
    pipeline = WeightSpacePipeline.from_pretrained(args.theta).to(args.device)
    new_file = not os.path.exists(args.out)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

for i, path in enumerate(todo, 1):
    model = load_model(path, args.n_embd, args.pattern)
    vocab = model.token_embedding_table.weight.shape[0]
    original = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
    encoded = pipeline.encode(model.cpu(), lape=lape, batch_size=1)
    decoded = {k: v.float() for k, v in pipeline.decode(encoded, lape=lape, batch_size=1).state_dict.items()}

    def loss(state):
        m = GPT(vocab, args.n_embd, args.pattern)
        m.load_state_dict(state)
        return val_loss(m, val_ids, args.device, batches=args.batches)

    keys = [k for k, v in original.items() if v.is_floating_point() and v.numel()]
    ln_keys = [k for k in keys if LN.search(k)]
    other = [k for k in keys if k not in ln_keys]
    n_ln = sum(original[k].numel() for k in ln_keys)

    before = loss(original)
    all_theta = loss(decoded)
    ln_exact = loss({k: original[k] if k in ln_keys else decoded[k] for k in original})

    controls = []
    flat_orig = torch.cat([original[k].flatten() for k in other])
    for c in range(args.controls):
        flat = torch.cat([decoded[k].flatten() for k in other])
        pick = torch.randperm(flat.numel(), generator=torch.Generator().manual_seed(c))[:n_ln]
        flat[pick] = flat_orig[pick]
        state, start = dict(decoded), 0
        for k in other:
            n = original[k].numel()
            state[k] = flat[start:start + n].view_as(original[k])
            start += n
        controls.append(loss(state))
    control = statistics.mean(controls)

    seed = re.search(r"_s(\d+)", path).group(1)
    with open(args.out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
            new_file = False
        writer.writerow(dict(model=os.path.abspath(path), pattern=args.pattern, seed=seed, theta=args.theta,
                             labels=args.labels, ln_weights=n_ln, all_weights=sum(original[k].numel() for k in keys),
                             val_before=f"{before:.4f}", val_all_theta=f"{all_theta:.4f}",
                             val_ln_exact=f"{ln_exact:.4f}", val_control=f"{control:.4f}"))
    print(f"[{i}/{len(todo)}] s{seed}: round trip {all_theta:.3f} | LayerNorms exact {ln_exact:.3f} | "
          f"same number of random weights exact {control:.3f}")
    if args.device == "cuda":
        torch.cuda.empty_cache()

# paired summary over everything in the CSV with these settings
with open(args.out) as f:
    rows = [r for r in csv.DictReader(f) if r["pattern"] == args.pattern and r["labels"] == args.labels
            and r["theta"] == args.theta]
if not rows:
    raise SystemExit("nothing to summarize")


def summary(xs):
    if len(xs) < 2:
        return f"{xs[0]:+.3f} (1 model)"
    return f"{statistics.mean(xs):+.3f} +- {2 * statistics.stdev(xs) / len(xs) ** 0.5:.3f}"


ln_gain = [float(r["val_all_theta"]) - float(r["val_ln_exact"]) for r in rows]
ctrl_gain = [float(r["val_all_theta"]) - float(r["val_control"]) for r in rows]
damage = [float(r["val_all_theta"]) - float(r["val_before"]) for r in rows]
share = int(rows[0]["ln_weights"]) / int(rows[0]["all_weights"])
print(f"\n{args.pattern}, {len(rows)} models. Round-trip damage {summary(damage)}")
print(f"LayerNorms exact ({int(rows[0]['ln_weights']):,} weights, {share:.2%}): val loss lower by {summary(ln_gain)}, "
      f"better in {sum(g > 0 for g in ln_gain)}/{len(rows)} models, removes {statistics.mean(ln_gain) / statistics.mean(damage):.0%} of the damage")
print(f"Same number of random other weights exact:   val loss lower by {summary(ctrl_gain)}")
print(f"LayerNorm minus control (paired):            {summary([a - b for a, b in zip(ln_gain, ctrl_gain)])}")
