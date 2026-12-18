"""Do the LayerNorm-bias prescale and latent refinement add up? The best cheap recipe for small LMs.

    python recipe.py --pattern AAAAA --seed 1337 --steps 10 100

Versions of the same model go through Theta (pick with --variants):
  plain            as trained
  prescaled        LayerNorm biases multiplied by --bias_scale first (divided back after decoding)
  prescaled_both   also LayerNorm gains: g -> 1 + (g - 1) * --gain_scale (undone after decoding)
For each: val loss after the plain round trip, then after refining the latents for each value in --steps
(Adam on the latents so the decoded weights match the weights Theta was given, like theta_zoo.py).
Appends rows to exp/recipe.csv.
"""
import argparse
import os

import torch
from theta import EncodedModel, WeightSpacePipeline

from tinygpt import GPT, load_model, load_val_ids, val_loss

ap = argparse.ArgumentParser()
ap.add_argument("--pattern", default="AAAAA")
ap.add_argument("--seed", default="1337")
ap.add_argument("--steps", type=int, nargs="+", default=[10, 100])
ap.add_argument("--bias_scale", type=float, default=4.0)
ap.add_argument("--gain_scale", type=float, default=4.0)
ap.add_argument("--variants", nargs="+", default=["plain", "prescaled"], choices=["plain", "prescaled", "prescaled_both", "std"])
ap.add_argument("--std_target", type=float, default=0.2, help="std variant: every tensor rescaled to this standard deviation")
ap.add_argument("--refine_lr", type=float, default=0.05)
ap.add_argument("--n_embd", type=int, default=128)
ap.add_argument("--theta", default="weightspacelabs/theta-200M")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--batches", type=int, default=100)
ap.add_argument("--out", default="exp/recipe.csv")
ap.add_argument("--labels", choices=["real"], default="real")
args = ap.parse_args()

lape = torch.load(f"lape/d{args.n_embd}_{args.pattern}.pt")
model = load_model(f"exp/d128_lr0.003_{args.pattern}_s{args.seed}/model.pt", args.n_embd, args.pattern)
orig = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
vocab = orig["token_embedding_table.weight"].shape[0]
ln_biases = [k for k in orig if "ln" in k and k.endswith(".bias")]
ln_gains = [k for k in orig if "ln" in k and k.endswith(".weight")]
val_ids = load_val_ids()
pipeline = WeightSpacePipeline.from_pretrained(args.theta).to(args.device)
pipeline.model.requires_grad_(False)


def loss(sd):
    m = GPT(vocab, args.n_embd, args.pattern)
    m.load_state_dict(sd)
    return val_loss(m, val_ids, args.device, batches=args.batches)


def factors(name):
    """One number per tensor: what it is multiplied by before Theta (LayerNorm gains: their deviation from 1)."""
    if name == "std":
        f = {}
        for k, v in orig.items():
            s = (v - 1 if k in ln_gains else v).std().item()
            f[k] = args.std_target / s if s > 1e-8 else 1.0
        return f
    scale, gscale = {"plain": (1.0, 1.0), "prescaled": (args.bias_scale, 1.0),
                     "prescaled_both": (args.bias_scale, args.gain_scale)}[name]
    return {k: scale if k in ln_biases else gscale if k in ln_gains else 1.0 for k in orig}


def apply(sd, f, undo=False):
    out = {}
    for k, v in sd.items():
        c = v - 1 if k in ln_gains else v
        c = c / f.get(k, 1.0) if undo else c * f.get(k, 1.0)
        out[k] = c + 1 if k in ln_gains else c.clone()
    return out


def run(f):
    seen = apply(orig, f)
    m = GPT(vocab, args.n_embd, args.pattern)
    m.load_state_dict(seen)
    encoded = pipeline.encode(m.cpu(), lape=lape)

    def measure(enc):
        dec = {k: v.detach().cpu().float() for k, v in pipeline.decode(enc, lape=lape).state_dict.items()}
        return loss(apply(dec, f, undo=True))

    results = {0: measure(encoded)}
    windows = pipeline.prepare_state(encoded.state_dict, lape)
    zs = [l.float().to(args.device).unsqueeze(0).requires_grad_() for l in encoded.latents]
    opts = [torch.optim.Adam([z], lr=args.refine_lr) for z in zs]
    done = 0
    for target in sorted(args.steps):
        for w, z, opt in zip(windows, zs, opts):
            tokens = w.tokens.float().unsqueeze(0).to(args.device)
            mask = w.mask.unsqueeze(0).to(args.device)
            pos = w.pos.unsqueeze(0).to(args.device)
            signals = {n: s.unsqueeze(0).to(args.device) for n, s in w.signals.items()}
            for _ in range(target - done):
                out = pipeline.model.decode(z, pos, signals=signals)
                t, mk = tokens.to(out.device), mask.to(out.device)
                err = ((out - t) ** 2 * mk).sum() / ((t ** 2) * mk).sum()
                opt.zero_grad()
                err.backward()
                opt.step()
        done = target
        results[target] = measure(EncodedModel(latents=[z.detach().squeeze(0).cpu() for z in zs], state_dict=encoded.state_dict))
    return results


trained = loss(orig)
new = not os.path.exists(args.out)
for name in args.variants:
    scale = args.std_target if name == "std" else args.bias_scale if name != "plain" else 1.0
    res = run(factors(name))
    print(f"{args.pattern} s{args.seed} {name}: trained {trained:.4f} | " + " | ".join(f"{s} steps {v:.4f}" for s, v in res.items()))
    with open(args.out, "a") as f:
        if new:
            f.write("pattern,seed,variant,bias_scale,trained,steps,val\n")
            new = False
        for s, v in res.items():
            f.write(f"{args.pattern},{args.seed},{name},{scale},{trained:.4f},{s},{v:.4f}\n")
