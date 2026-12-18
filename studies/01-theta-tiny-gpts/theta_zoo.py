"""Round trip + latent refinement on many trained GPTs, one CSV row per model.

    python theta_zoo.py --models_dir C:\\path\\to\\your\\repo\\exp

Finds every <models_dir>/d128_lr0.003_<pattern>_s<seed>/model.pt for the patterns you give
(default AAAAA ASASASA AMAMAM). For each model it measures val loss three times:
  before            the trained model
  round trip        after Theta encodes and decodes it
  refined           after --steps Adam steps on the latents, done like Theta's refine notebook:
                    move the latents so the decoded weights match the original weights.
                    No training data, Theta stays frozen, so this can only get back toward the original.
Labels: lape/d128_<pattern>.pt (make_lape.py).
Resumable: a model already in the CSV with the same labels, steps and Theta is skipped.
"""
import argparse
import csv
import glob
import os
import re
import statistics
import time

import torch
from theta import EncodedModel, WeightSpacePipeline
from theta.tokenizer import ThetaTokenizer

from tinygpt import GPT, load_model, load_val_ids, val_loss

ap = argparse.ArgumentParser()
ap.add_argument("--models_dir", default="exp", help="folder that holds the d128_lr0.003_..._s.../ run folders")
ap.add_argument("--patterns", nargs="+", default=["AAAAA", "ASASASA", "AMAMAM"])
ap.add_argument("--n_embd", type=int, default=128)
ap.add_argument("--lr", default="0.003", help="learning rate in the run folder names")
ap.add_argument("--labels", choices=["real"], default="real")
ap.add_argument("--steps", type=int, default=10, help="refinement steps (0 = round trip only)")
ap.add_argument("--refine_lr", type=float, default=0.05)
ap.add_argument("--windows_per_batch", type=int, default=1, help="lower GPU memory = smaller number")
ap.add_argument("--theta", default="weightspacelabs/theta-200M")
ap.add_argument("--batches", type=int, default=100, help="validation batches of 32 x 128 tokens")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--out", default="exp/theta_zoo.csv")
args = ap.parse_args()

COLUMNS = ["model", "pattern", "seed", "n_embd", "theta", "labels", "steps", "weights", "tokens",
           "val_before", "val_roundtrip", "val_refined",
           "cos_roundtrip", "cos_refined", "relerr_roundtrip", "relerr_refined", "seconds"]

# which models, and which of them are already done
jobs = []
for p in args.patterns:
    found = glob.glob(os.path.join(args.models_dir, f"d{args.n_embd}_lr{args.lr}_{p}_s*", "model.pt"))
    if not found:
        print(f"no models found for {p} in {args.models_dir}")
    jobs += sorted((p, f) for f in found)
done = set()
if os.path.exists(args.out):
    with open(args.out) as f:
        done = {(r["model"], r["labels"], r["steps"], r["theta"]) for r in csv.DictReader(f)}
todo = [(p, f) for p, f in jobs if (os.path.abspath(f), args.labels, str(args.steps), args.theta) not in done]
print(f"{len(jobs)} models found, {len(jobs) - len(todo)} already in {args.out}, {len(todo)} to run")


def label_file(pattern):
    name = f"d{args.n_embd}_{pattern}.pt"
    path = os.path.join("lape", name)
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}: run make_lape.py "
                         f"--n_embd {args.n_embd} --pattern {pattern} first")
    return torch.load(path)


def compare(original, state_dict):
    """Cosine similarity and relative error between all original weights and the decoded ones."""
    keys = [k for k, v in original.items() if v.is_floating_point() and v.numel()]
    a = torch.cat([original[k].flatten().float() for k in keys])
    b = torch.cat([state_dict[k].flatten().float() for k in keys])
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item(), ((a - b).norm() / a.norm()).item()


def rebuilt_loss(vocab, pattern, state_dict):
    model = GPT(vocab, args.n_embd, pattern)
    model.load_state_dict({k: v.float() for k, v in state_dict.items()})
    return val_loss(model, val_ids, args.device, batches=args.batches)


def refine(encoded, lape):
    """Adam on the latents so the decoded weights match the original ones (Theta's refine notebook)."""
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


if todo:
    val_ids = load_val_ids()
    pipeline = WeightSpacePipeline.from_pretrained(args.theta).to(args.device)
    pipeline.model.requires_grad_(False)
    tokenizer = ThetaTokenizer()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    new_file = not os.path.exists(args.out)

for i, (pattern, path) in enumerate(todo, 1):
    t0 = time.time()
    lape = label_file(pattern)
    model = load_model(path, args.n_embd, pattern)
    original = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    vocab = model.token_embedding_table.weight.shape[0]
    before = val_loss(model, val_ids, args.device, batches=args.batches)

    encoded = pipeline.encode(model.cpu(), lape=lape, batch_size=args.windows_per_batch)
    roundtrip = pipeline.decode(encoded, lape=lape, batch_size=args.windows_per_batch).state_dict
    val_rt = rebuilt_loss(vocab, pattern, roundtrip)
    cos_rt, rel_rt = compare(original, roundtrip)

    if args.steps > 0:
        refined = pipeline.decode(refine(encoded, lape), lape=lape, batch_size=args.windows_per_batch).state_dict
        val_rf = rebuilt_loss(vocab, pattern, refined)
        cos_rf, rel_rf = compare(original, refined)
    else:
        val_rf, cos_rf, rel_rf = val_rt, cos_rt, rel_rt

    seed = re.search(r"_s(\d+)", path).group(1)
    row = dict(model=os.path.abspath(path), pattern=pattern, seed=seed, n_embd=args.n_embd, theta=args.theta,
               labels=args.labels, steps=args.steps, weights=sum(v.numel() for v in original.values()),
               tokens=tokenizer.tokenize(original)[0].shape[0],
               val_before=f"{before:.4f}", val_roundtrip=f"{val_rt:.4f}", val_refined=f"{val_rf:.4f}",
               cos_roundtrip=f"{cos_rt:.4f}", cos_refined=f"{cos_rf:.4f}",
               relerr_roundtrip=f"{rel_rt:.4f}", relerr_refined=f"{rel_rf:.4f}", seconds=f"{time.time() - t0:.0f}")
    with open(args.out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
            new_file = False
        writer.writerow(row)
    print(f"[{i}/{len(todo)}] {pattern} s{seed}: val {before:.3f} -> round trip {val_rt:.3f} -> refined {val_rf:.3f}"
          f"   ({time.time() - t0:.0f}s)")
    if args.device == "cuda":
        torch.cuda.empty_cache()

# summary over everything in the CSV with these settings
if os.path.exists(args.out):
    with open(args.out) as f:
        rows = [r for r in csv.DictReader(f)
                if r["labels"] == args.labels and r["steps"] == str(args.steps) and r["theta"] == args.theta]


    def mean_2se(xs):
        if len(xs) < 2:
            return f"{xs[0]:+.3f}" if xs else "-"
        return f"{statistics.mean(xs):+.3f} +- {2 * statistics.stdev(xs) / len(xs) ** 0.5:.3f}"


    print(f"\nval loss change, mean +- 2 SE ({args.labels} labels, {args.steps} refine steps, {args.theta})")
    print(f"{'pattern':10s} {'n':>3s} {'before':>8s} {'round trip':>18s} {'refined':>18s}")
    for p in args.patterns:
        rs = [r for r in rows if r["pattern"] == p]
        if not rs:
            continue
        b = [float(r["val_before"]) for r in rs]
        rt = [float(r["val_roundtrip"]) - float(r["val_before"]) for r in rs]
        rf = [float(r["val_refined"]) - float(r["val_before"]) for r in rs]
        print(f"{p:10s} {len(rs):3d} {statistics.mean(b):8.3f} {mean_2se(rt):>18s} {mean_2se(rf):>18s}")
