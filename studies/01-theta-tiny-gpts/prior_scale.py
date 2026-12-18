"""Rescale each tensor to the scale Theta's decoder expects for that layer, estimated from Theta itself.

    python prior_scale.py --kind gpt --pattern AAAAA --seed 1337
    python prior_scale.py --kind vit --model 0

Idea: Theta is a VAE. Decoding random latents (drawn from its N(0, I) prior) for a model's own layer
labels and positions gives "typical" weights for those layers. The standard deviation of each decoded
tensor is the scale Theta expects there. No data and no training are needed.
Schemes (each row r becomes (r - m) * s before encoding and y / s + m after decoding):
  plain          no change
  tensor:T       every tensor to standard deviation T (LayerNorm gains centred on 1)
  row_z:T        every row centred on its mean, then to standard deviation T
  prior          every tensor to the standard deviation Theta's prior gives that tensor
  prior_row_z    every row centred on its mean, then to its tensor's prior standard deviation
Appends rows to exp/prior_scale.csv.
"""
import argparse
import os

import torch
from theta import EncodedModel, WeightSpacePipeline

ap = argparse.ArgumentParser()
ap.add_argument("--kind", choices=["gpt", "vit"], default="gpt")
ap.add_argument("--pattern", default="AAAAA")
ap.add_argument("--seed", default="1337")
ap.add_argument("--n_embd", type=int, default=128)
ap.add_argument("--model", type=int, default=0, help="ViT zoo model index")
ap.add_argument("--schemes", nargs="+", default=None)
ap.add_argument("--samples", type=int, default=3, help="random latents used to estimate the prior scale")
ap.add_argument("--theta", default="weightspacelabs/theta-200M")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--batch_size", type=int, default=8)
ap.add_argument("--batches", type=int, default=100)
ap.add_argument("--out", default="exp/prior_scale.csv")
args = ap.parse_args()

if args.kind == "gpt":
    from tinygpt import GPT, load_model, load_val_ids, val_loss
    lape = torch.load(f"lape/d{args.n_embd}_{args.pattern}.pt")
    base_model = load_model(f"exp/d{args.n_embd}_lr0.003_{args.pattern}_s{args.seed}/model.pt", args.n_embd, args.pattern)
    orig = {k: v.detach().cpu().float() for k, v in base_model.state_dict().items()}
    vocab = orig["token_embedding_table.weight"].shape[0]
    val_ids = load_val_ids()
    name = f"{args.pattern} s{args.seed}"
    schemes = args.schemes or ["plain", "tensor:0.3", "row_z:0.3", "prior", "prior_row_z"]

    def make_model():
        return GPT(vocab, args.n_embd, args.pattern)

    def score(sd):
        m = make_model()
        m.load_state_dict(sd)
        return val_loss(m, val_ids, args.device, batches=args.batches)
else:
    import timm
    from safetensors.torch import load_file
    lape = None
    orig = {k: v.float() for k, v in load_file(f"zoo/vit-cifar10/models/model_{args.model:02d}/epoch_100.safetensors").items()}
    data = torch.load("data/cifar10_test.pt")
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
    name = f"vit model_{args.model:02d}"
    schemes = args.schemes or ["plain", "tensor:0.03", "row_z:0.03", "prior", "prior_row_z"]

    def make_model():
        return timm.create_model("vit_small_patch16_224", img_size=32, patch_size=4, num_classes=10,
                                 drop_path_rate=0.1).eval()

    @torch.inference_mode()
    def score(sd):
        net = make_model()
        net.load_state_dict(sd, strict=True)
        net = net.to(args.device)
        correct = 0
        for i in range(0, len(data["labels"]), 500):
            x = ((data["images"][i:i + 500].permute(0, 3, 1, 2).float() / 255 - mean) / std).to(args.device)
            correct += (net(x).argmax(1).cpu() == data["labels"][i:i + 500]).sum().item()
        return 100 * correct / len(data["labels"])

is_gain = {k: v.ndim == 1 and k.endswith(".weight") for k, v in orig.items()}
pipeline = WeightSpacePipeline.from_pretrained(args.theta).to(args.device)


def rows_of(v):
    return v.reshape(1, -1) if v.ndim <= 1 else v.reshape(v.shape[0], -1)


def as_model(sd):
    m = make_model()
    m.load_state_dict(sd, strict=True)
    return m.cpu()


def encode(sd):
    return pipeline.encode(as_model(sd), lape=lape, batch_size=args.batch_size)


def decode(enc):
    out = pipeline.decode(enc, lape=lape, batch_size=args.batch_size).state_dict
    return {k: out[k].detach().cpu().float() for k in orig}


# The scale Theta expects for each tensor: decode random latents from the N(0, I) prior.
enc = encode(orig)
prior_std = {k: 0.0 for k in orig}
g = torch.Generator().manual_seed(0)
for _ in range(args.samples):
    z = [torch.randn(l.shape, generator=g).to(l.dtype) for l in enc.latents]
    dec = decode(EncodedModel(latents=z, state_dict=enc.state_dict))
    for k in orig:
        prior_std[k] += dec[k].std().item() / args.samples


def safe(target, s):
    target = torch.as_tensor(target, dtype=torch.float32)
    return torch.where(s > 1e-8, target / s.clamp_min(1e-8), torch.ones_like(s))


def plan(scheme, t):
    p = {}
    for k, v in orig.items():
        r = rows_of(v)
        c = torch.full((1, 1), 1.0 if is_gain[k] else 0.0)
        wide = r.shape[1] > 1
        if scheme == "plain":
            m, s = torch.zeros(1, 1), torch.ones(1, 1)
        elif scheme in ("tensor", "prior"):
            m = c
            target = prior_std[k] if scheme == "prior" else t
            s = safe(target, (r - c).std()).reshape(1, 1)
        elif scheme in ("row_z", "prior_row_z"):
            target = prior_std[k] if scheme == "prior_row_z" else t
            m = r.mean(dim=1, keepdim=True) if wide else c
            s = safe(target, r.std(dim=1, keepdim=True)) if wide else safe(target, (r - c).std()).reshape(1, 1)
        else:
            raise SystemExit(f"unknown scheme {scheme}")
        p[k] = (m, s)
    return p


def round_trip(p):
    seen = {k: ((rows_of(v) - p[k][0]) * p[k][1]).reshape(v.shape) for k, v in orig.items()}
    dec = decode(encode(seen))
    return {k: (rows_of(dec[k]) / p[k][1] + p[k][0]).reshape(orig[k].shape) for k in orig}


def flattened(back):
    flat = total = 0
    for k, v in orig.items():
        c = 1.0 if is_gain[k] else 0.0
        o, b = rows_of(v) - c, rows_of(back[k]) - c
        oo = (o * o).sum(dim=1)
        ok = oo > 0
        flat += int(((o * b).sum(dim=1)[ok] / oo[ok] < 0.5).sum())
        total += int(ok.sum())
    return flat, total


ratio = sorted(prior_std[k] / max((orig[k] - (1.0 if is_gain[k] else 0.0)).std().item(), 1e-8) for k in orig)
print(f"{name}: prior std / actual std, median {ratio[len(ratio) // 2]:.2f} "
      f"(min {ratio[0]:.2f}, max {ratio[-1]:.2f})", flush=True)
trained = score(orig)
new = not os.path.exists(args.out)
with open(args.out, "a") as f:
    if new:
        f.write("kind,name,scheme,target,original,score,flattened_rows,rows,prior_ratio_median\n")
    for item in schemes:
        scheme, _, t = item.partition(":")
        t = float(t) if t else 0.0
        back = round_trip(plan(scheme, t))
        sc = score(back)
        flat, total = flattened(back)
        print(f"  {scheme:11s} {t:<5}: {sc:.4f} (original {trained:.4f}), flattened rows {flat}/{total}", flush=True)
        f.write(f"{args.kind},{name},{scheme},{t},{trained:.4f},{sc:.4f},{flat},{total},{ratio[len(ratio) // 2]:.3f}\n")
        f.flush()
