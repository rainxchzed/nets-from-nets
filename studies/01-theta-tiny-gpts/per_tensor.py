"""Where does Theta's round trip do the damage? Breaks the error down by tensor type.

    python per_tensor.py                          # all AAAAA seeds in exp/, round trip only
    python per_tensor.py --patterns AMAMAM        # another pattern
    python per_tensor.py --steps 10               # after 10 refinement steps instead

The tensors are split into 8 groups (token embedding, position embedding, attention q/k/v,
attention output, FFN up, FFN down, LayerNorms, output head). For every model and every group:
  rel_error      how far that group's decoded weights are from the original (0 = exact)
  val_only_this  val loss when ONLY this group goes through Theta, everything else exact
                 -> how much damage this group does on its own
  val_fix_this   val loss when everything goes through Theta EXCEPT this group, kept exact
                 -> how much damage is left once this group is fixed
Results go to exp/theta_tensors.csv (resumable) and a chart to exp/theta_tensors.png.
"""
import argparse
import csv
import glob
import math
import os
import re
import statistics

import matplotlib.pyplot as plt
import torch
from theta import EncodedModel, WeightSpacePipeline

from tinygpt import GPT, load_model, load_val_ids, val_loss

ap = argparse.ArgumentParser()
ap.add_argument("--models_dir", default="exp")
ap.add_argument("--patterns", nargs="+", default=["AAAAA"])
ap.add_argument("--n_embd", type=int, default=128)
ap.add_argument("--lr", default="0.003", help="learning rate in the run folder names")
ap.add_argument("--labels", choices=["real"], default="real")
ap.add_argument("--steps", type=int, default=0, help="refinement steps before measuring (0 = plain round trip)")
ap.add_argument("--refine_lr", type=float, default=0.05)
ap.add_argument("--windows_per_batch", type=int, default=1)
ap.add_argument("--theta", default="weightspacelabs/theta-200M")
ap.add_argument("--batches", type=int, default=50, help="validation batches of 32 x 128 tokens")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--out", default="exp/theta_tensors.csv")
args = ap.parse_args()

GROUPS = [
    ("token embedding", r"^token_embedding_table\."),
    ("position embedding", r"^position_embedding_table\."),
    ("attention q/k/v", r"\.sa\.heads\.\d+\.(key|query|value)\."),
    ("attention output", r"\.sa\.proj\."),
    ("FFN up (net.0)", r"\.ffwd\.net\.0\."),
    ("FFN down (net.2)", r"\.ffwd\.net\.2\."),
    ("LayerNorms", r"(\.ln1\.|\.ln2\.|^ln_f\.)"),
    ("output head", r"^lm_head\."),
]
COLUMNS = ["model", "pattern", "seed", "theta", "labels", "steps", "group", "weights",
           "rel_error", "val_before", "val_all_theta", "val_only_this", "val_fix_this"]


def group_of(key):
    hits = [name for name, rx in GROUPS if re.search(rx, key)]
    if len(hits) != 1:
        raise SystemExit(f"tensor {key} matches {hits or 'no group'}; fix GROUPS in per_tensor.py")
    return hits[0]


def label_file(pattern):
    name = f"d{args.n_embd}_{pattern}.pt"
    path = os.path.join("lape", name)
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}")
    return torch.load(path)


def refine(encoded, lape):
    """Adam on the latents so the decoded weights match the original ones (same as theta_zoo.py)."""
    windows = pipeline.prepare_state(encoded.state_dict, lape)
    refined = []
    for start in range(0, len(windows), args.windows_per_batch):
        batch = windows[start:start + args.windows_per_batch]
        tokens = torch.stack([w.tokens for w in batch]).float()
        mask = torch.stack([w.mask for w in batch])
        positions = torch.stack([w.pos for w in batch])
        signals = {name: torch.stack([w.signals[name] for w in batch]) for name in batch[0].signals}
        z = torch.stack([l.float() for l in encoded.latents[start:start + len(batch)]]).to(args.device).requires_grad_()
        optimizer = torch.optim.Adam([z], lr=args.refine_lr)
        for _ in range(args.steps):
            decoded = pipeline.model.decode(z, positions, signals=signals)
            errors = ((decoded - tokens) ** 2 * mask).sum((1, 2)) / ((tokens ** 2) * mask).sum((1, 2))
            optimizer.zero_grad()
            errors.sum().backward()
            optimizer.step()
        refined.extend(z.detach().cpu().unbind(0))
    return EncodedModel(latents=refined, state_dict=encoded.state_dict)


def loss_of(vocab, pattern, state_dict):
    model = GPT(vocab, args.n_embd, pattern)
    model.load_state_dict(state_dict)
    return val_loss(model, val_ids, args.device, batches=args.batches)


# which models still need running
jobs = []
for p in args.patterns:
    jobs += sorted((p, f) for f in glob.glob(os.path.join(args.models_dir, f"d{args.n_embd}_lr{args.lr}_{p}_s*", "model.pt")))
done = set()
if os.path.exists(args.out):
    with open(args.out) as f:
        done = {(r["model"], r["labels"], r["steps"], r["theta"]) for r in csv.DictReader(f)}
todo = [(p, f) for p, f in jobs if (os.path.abspath(f), args.labels, str(args.steps), args.theta) not in done]
print(f"{len(jobs)} models found, {len(todo)} to run")

if todo:
    val_ids = load_val_ids()
    pipeline = WeightSpacePipeline.from_pretrained(args.theta).to(args.device)
    pipeline.model.requires_grad_(False)
    new_file = not os.path.exists(args.out)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

for i, (pattern, path) in enumerate(todo, 1):
    lape = label_file(pattern)
    model = load_model(path, args.n_embd, pattern)
    vocab = model.token_embedding_table.weight.shape[0]
    original = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
    encoded = pipeline.encode(model.cpu(), lape=lape, batch_size=args.windows_per_batch)
    if args.steps > 0:
        encoded = refine(encoded, lape)
    decoded = {k: v.float() for k, v in pipeline.decode(encoded, lape=lape, batch_size=args.windows_per_batch).state_dict.items()}

    before = loss_of(vocab, pattern, original)
    all_theta = loss_of(vocab, pattern, decoded)
    keys_by_group = {}
    for k, v in original.items():
        if v.is_floating_point() and v.numel():
            keys_by_group.setdefault(group_of(k), []).append(k)

    seed = re.search(r"_s(\d+)", path).group(1)
    rows = []
    for g, keys in keys_by_group.items():
        a = torch.cat([original[k].flatten() for k in keys])
        b = torch.cat([decoded[k].flatten() for k in keys])
        only_this = loss_of(vocab, pattern, {k: decoded[k] if k in keys else original[k] for k in original})
        fix_this = loss_of(vocab, pattern, {k: original[k] if k in keys else decoded[k] for k in original})
        rows.append(dict(model=os.path.abspath(path), pattern=pattern, seed=seed, theta=args.theta, labels=args.labels,
                         steps=args.steps, group=g, weights=a.numel(), rel_error=f"{((a - b).norm() / a.norm()).item():.4f}",
                         val_before=f"{before:.4f}", val_all_theta=f"{all_theta:.4f}",
                         val_only_this=f"{only_this:.4f}", val_fix_this=f"{fix_this:.4f}"))
    with open(args.out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
            new_file = False
        writer.writerows(rows)
    print(f"[{i}/{len(todo)}] {pattern} s{seed}: val {before:.3f}, everything through Theta {all_theta:.3f}")
    if args.device == "cuda":
        torch.cuda.empty_cache()

# summary + chart over everything in the CSV with these settings
with open(args.out) as f:
    rows = [r for r in csv.DictReader(f) if r["labels"] == args.labels and r["steps"] == str(args.steps)
            and r["theta"] == args.theta and r["pattern"] in args.patterns]
if not rows:
    raise SystemExit("nothing to summarize")


def mean_se(xs):
    return statistics.mean(xs), (2 * statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0)


for p in args.patterns:
    rs = [r for r in rows if r["pattern"] == p]
    if not rs:
        continue
    models = {r["model"] for r in rs}
    total, total_se = mean_se([float(r["val_all_theta"]) - float(r["val_before"]) for r in rs if r["group"] == rs[0]["group"]])
    all_weights = sum(int(r["weights"]) for r in rs if r["model"] == rs[0]["model"])
    print(f"\n{p}, {len(models)} models, {'round trip' if args.steps == 0 else f'{args.steps} refine steps'}: "
          f"everything through Theta = {total:+.3f} +- {total_se:.3f}")
    print(f"{'group':20s} {'share of weights':>16s} {'rel error':>10s} {'damage alone':>18s} {'left if fixed':>18s}")
    summary = []
    for g, _ in GROUPS:
        gs = [r for r in rs if r["group"] == g]
        if not gs:
            continue
        share = int(gs[0]["weights"]) / all_weights
        err, err_se = mean_se([float(r["rel_error"]) for r in gs])
        alone, alone_se = mean_se([float(r["val_only_this"]) - float(r["val_before"]) for r in gs])
        left, left_se = mean_se([float(r["val_fix_this"]) - float(r["val_before"]) for r in gs])
        summary.append((g, share, err, err_se, alone, alone_se))
        print(f"{g:20s} {share:16.1%} {err:10.3f} {f'{alone:+.3f} +- {alone_se:.3f}':>18s} {f'{left:+.3f} +- {left_se:.3f}':>18s}")

    # chart: two panels, same groups, sorted by damage alone (two different measures, so two axes side by side)
    summary.sort(key=lambda s: s[4])
    names = [s[0] for s in summary]
    y = range(len(summary))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 0.45 * len(summary) + 1.6), dpi=150, sharey=True)
    a1.barh(y, [s[2] for s in summary], xerr=[s[3] for s in summary], color="#257de0", height=0.6,
            error_kw=dict(elinewidth=1, capsize=2, ecolor="#444444"))
    a1.set_yticks(list(y), names)
    a1.set_title("relative weight error (0 = exact)", loc="left", fontsize=10)
    a2.barh(y, [s[4] for s in summary], xerr=[s[5] for s in summary], color="#f47230", height=0.6,
            error_kw=dict(elinewidth=1, capsize=2, ecolor="#444444"))
    a2.axvline(total, color="#888888", ls="--", lw=1.2)
    a2.text(total, len(summary) - 0.4, f" everything\n through Theta\n ({total:+.2f})", fontsize=8, color="#555555", va="top")
    a2.set_title("val loss increase when ONLY this group goes through Theta", loc="left", fontsize=10)
    for ax in (a1, a2):
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle(f"{p} d{args.n_embd}, {len(models)} seeds, {args.theta.split('/')[-1]}, "
                 f"{'round trip' if args.steps == 0 else f'{args.steps} refine steps'}: where the damage is",
                 x=0.01, ha="left", fontsize=11)
    fig.text(0.01, 0.005, f"mean ± 2 SE over seeds. {args.labels} labels.", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    out = f"exp/theta_tensors_{p}" + (f"_steps{args.steps}" if args.steps else "") + ".png"
    fig.savefig(out, bbox_inches="tight")
    print(f"saved {out}")
