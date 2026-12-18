"""Refinement curve: how val loss changes as the latents are refined for longer (0 -> 1000 steps).

    python refine_curve.py                              # AAAAA seeds 1337, 1, 2, checkpoints every 100 steps up to 1000
    python refine_curve.py --seeds 1337 --max_steps 300 # a quicker look
    python refine_curve.py --seeds 1337 --shell         # keep the latents on Theta's shell (as in its train notebook)

For each model: encode once, then Adam on the latents so the decoded weights match the original ones
(same as theta_zoo.py), saving the latents at steps 0, 10, 100, 200, ... At every checkpoint it decodes
and records val loss, the relative weight error, and the average latent norm (to see if the latents
drift away from where Theta's decoder is used to them; Theta's prior has norm about sqrt(128) = 11.3).
With --shell, every latent token is rescaled to norm sqrt(128) before decoding and after every step,
the way Theta's own latent-training notebook does it, so the latents cannot drift.
Rows go to exp/theta_refine_curve.csv (resumable per model and variant) and a chart to exp/theta_refine_curve.png
that shows both variants when both are in the CSV.
"""
import argparse
import csv
import math
import os
import statistics
import time

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from theta import EncodedModel, WeightSpacePipeline

from tinygpt import GPT, load_model, load_val_ids, val_loss

ap = argparse.ArgumentParser()
ap.add_argument("--models_dir", default="exp")
ap.add_argument("--pattern", default="AAAAA")
ap.add_argument("--seeds", nargs="+", default=["1337", "1", "2"])
ap.add_argument("--n_embd", type=int, default=128)
ap.add_argument("--lr", default="0.003", help="learning rate in the run folder names")
ap.add_argument("--labels", choices=["real"], default="real")
ap.add_argument("--max_steps", type=int, default=1000)
ap.add_argument("--every", type=int, default=100)
ap.add_argument("--refine_lr", type=float, default=0.05)
ap.add_argument("--theta", default="weightspacelabs/theta-200M")
ap.add_argument("--batches", type=int, default=100)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--shell", action="store_true", help="keep the latents on the shell of norm sqrt(128)")
ap.add_argument("--out", default="exp/theta_refine_curve.csv")
args = ap.parse_args()

checkpoints = sorted({0, min(10, args.max_steps), *range(args.every, args.max_steps + 1, args.every)})
COLUMNS = ["model", "pattern", "seed", "theta", "labels", "refine_lr", "step", "val_before", "val", "rel_error", "z_norm", "shell"]
lape_path = os.path.join("lape", f"d{args.n_embd}_{args.pattern}.pt")
lape = torch.load(lape_path)

variant = "1" if args.shell else "0"
done = set()
if os.path.exists(args.out):
    with open(args.out) as f:
        old = list(csv.DictReader(f))
    if old and "shell" not in old[0]:                  # CSV from before --shell existed: add the column
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows({**r, "shell": "0"} for r in old)
    done = {(r["model"], r["labels"], r["theta"], r["refine_lr"], r.get("shell", "0")) for r in old
            if int(r["step"]) == args.max_steps}
paths = [os.path.abspath(os.path.join(args.models_dir, f"d{args.n_embd}_lr{args.lr}_{args.pattern}_s{s}", "model.pt"))
         for s in args.seeds]
missing = [p for p in paths if not os.path.exists(p)]
if missing:
    raise SystemExit(f"model not found: {missing[0]}")
todo = [p for p in paths if (p, args.labels, args.theta, str(args.refine_lr), variant) not in done]
print(f"{len(paths)} models, {len(todo)} to run, checkpoints {checkpoints}, {'kept on the shell' if args.shell else 'plain refinement'}")


def shell(z):
    """Every latent token rescaled to the norm of a sample from Theta's prior, sqrt(latent size)."""
    return z.shape[-1] ** 0.5 * F.normalize(z, dim=-1)

if todo:
    val_ids = load_val_ids()
    pipeline = WeightSpacePipeline.from_pretrained(args.theta).to(args.device)
    pipeline.model.requires_grad_(False)
    new_file = not os.path.exists(args.out)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

for i, path in enumerate(todo, 1):
    t0 = time.time()
    seed = path.split("_s")[-1].split(os.sep)[0]
    model = load_model(path, args.n_embd, args.pattern)
    vocab = model.token_embedding_table.weight.shape[0]
    original = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
    before = val_loss(model, val_ids, args.device, batches=args.batches)
    encoded = pipeline.encode(model.cpu(), lape=lape, batch_size=1)
    windows = pipeline.prepare_state(encoded.state_dict, lape)

    snaps = {c: [] for c in checkpoints}          # step -> latents of every window at that step
    for w, window in enumerate(windows):
        tokens, mask = window.tokens[None].float(), window.mask[None]
        positions = window.pos[None]
        signals = {name: value[None] for name, value in window.signals.items()}
        z = encoded.latents[w][None].clone().float().to(args.device)
        if args.shell:
            z = shell(z)
        z.requires_grad_()
        optimizer = torch.optim.Adam([z], lr=args.refine_lr)
        for step in range(args.max_steps + 1):
            if step in snaps:
                snaps[step].append(z.detach().cpu()[0].clone())
            if step == args.max_steps:
                break
            decoded = pipeline.model.decode(shell(z) if args.shell else z, positions, signals=signals)
            error = ((decoded - tokens) ** 2 * mask).sum() / ((tokens ** 2) * mask).sum()
            optimizer.zero_grad()
            error.backward()
            optimizer.step()
            if args.shell:
                with torch.no_grad():
                    z.copy_(shell(z))
        print(f"  window {w + 1}/{len(windows)} refined ({time.time() - t0:.0f}s)")

    rows = []
    for step in checkpoints:
        state = {k: v.float() for k, v in pipeline.decode(EncodedModel(latents=snaps[step], state_dict=encoded.state_dict),
                                                           lape=lape, batch_size=1).state_dict.items()}
        rebuilt = GPT(vocab, args.n_embd, args.pattern)
        rebuilt.load_state_dict(state)
        val = val_loss(rebuilt, val_ids, args.device, batches=args.batches)
        keys = [k for k, v in original.items() if v.is_floating_point() and v.numel()]
        a = torch.cat([original[k].flatten() for k in keys])
        b = torch.cat([state[k].flatten() for k in keys])
        z_norm = torch.cat(snaps[step]).norm(dim=-1).mean().item()
        rows.append(dict(model=path, pattern=args.pattern, seed=seed, theta=args.theta, labels=args.labels,
                         refine_lr=args.refine_lr, step=step, val_before=f"{before:.4f}", val=f"{val:.4f}",
                         rel_error=f"{((a - b).norm() / a.norm()).item():.4f}", z_norm=f"{z_norm:.3f}", shell=variant))
        print(f"  step {step:5d}: val {val:.3f}  weight error {float(rows[-1]['rel_error']):.3f}  latent norm {z_norm:.2f}")
    with open(args.out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
            new_file = False
        writer.writerows(rows)
    print(f"[{i}/{len(todo)}] {args.pattern} s{seed} ({'shell' if args.shell else 'plain'}) done in {time.time() - t0:.0f}s")
    if args.device == "cuda":
        torch.cuda.empty_cache()

# chart over everything in the CSV for this pattern and these settings, both variants if present
with open(args.out) as f:
    rows = [r for r in csv.DictReader(f) if r["pattern"] == args.pattern and r["labels"] == args.labels
            and r["theta"] == args.theta and r["refine_lr"] == str(args.refine_lr)]
if not rows:
    raise SystemExit("nothing to plot")
untrained = math.log(500)
VARIANTS = [("0", "plain refinement", "#257de0", "o"), ("1", "kept on the shell", "#f47230", "s")]
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(14, 4.2), dpi=150)
for v, name, color, marker in VARIANTS:
    vr = [r for r in rows if r.get("shell", "0") == v]
    if not vr:
        continue
    seeds = list(dict.fromkeys(r["seed"] for r in vr))
    steps = sorted({int(r["step"]) for r in vr})
    for metric, ax in (("val", a1), ("rel_error", a2), ("z_norm", a3)):
        for sd in seeds:
            pts = sorted((int(r["step"]), float(r[metric])) for r in vr if r["seed"] == sd)
            ax.plot(*zip(*pts), color=color, alpha=0.3, lw=1)
        means = [statistics.mean(float(r[metric]) for r in vr if int(r["step"]) == st) for st in steps]
        ax.plot(steps, means, color=color, lw=2.2, marker=marker, ms=5,
                label=f"{name}, {len(seeds)} seed{'s' if len(seeds) > 1 else ''}")
    before = statistics.mean(float(r["val_before"]) for r in vr if int(r["step"]) == 0)
    print(f"\n{name} ({len(seeds)} seed{'s' if len(seeds) > 1 else ''}):")
    for st in steps:
        m = statistics.mean(float(r["val"]) for r in vr if int(r["step"]) == st)
        print(f"  step {st:5d}: mean val {m:.3f}  ({(m - before) / (untrained - before):.0%} of training lost)")
for ax, title in ((a1, "val loss (lower is better)"), (a2, "relative weight error (0 = exact)"),
                  (a3, "average latent norm (prior about 11.3)")):
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlabel("refinement steps")
    ax.grid(color="#eeeeee", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
before = statistics.mean(float(r["val_before"]) for r in rows if int(r["step"]) == 0)
a1.axhline(before, color="#00b894", ls="--", lw=1.2)
a1.text(a1.get_xlim()[1], before, "trained model ", color="#555555", fontsize=8, va="bottom", ha="right")
a1.legend(frameon=False, fontsize=8)
a3.axhline(math.sqrt(128), color="#888888", ls=":", lw=1)
fig.suptitle(f"{args.pattern} d{args.n_embd}, {args.theta.split('/')[-1]}: refining the latents for longer "
             f"(Adam lr {args.refine_lr}, {args.labels} labels)", x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig("exp/theta_refine_curve.png", bbox_inches="tight")
print("saved exp/theta_refine_curve.png")