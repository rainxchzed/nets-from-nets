"""Does rescaling help on Theta's own benchmark models? ViT-S on CIFAR-10 from weightspacelabs/eval-zoo-vit-cifar10.

    python zoo_test.py --model 0

Theta's README reports this model family at 85.1% test accuracy, and 39.2% after a Theta-200M round trip.
Each scheme changes only the copy Theta sees: each row r becomes (r - m) * s before encoding and y / s + m after
decoding (same schemes as normscale2.py). "Rows" are what Theta cuts into tokens: tensor.reshape(shape[0], -1).
Gains (1-D tensors named *.weight, i.e. LayerNorm weights) are centred on 1.
Run zoo_prep.py once first. Appends rows to exp/zoo_vit.csv.
"""
import argparse
import os

import timm
import torch
from safetensors.torch import load_file
from theta import WeightSpacePipeline

ap = argparse.ArgumentParser()
ap.add_argument("--model", type=int, default=0)
ap.add_argument("--schemes", nargs="+",
                default=["plain", "tensor:0.2", "tensor:0.3", "tensor:0.5", "tensor_up:0.3", "row:0.3", "row_z:0.3"])
ap.add_argument("--theta", default="weightspacelabs/theta-200M")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--batch_size", type=int, default=8, help="Theta windows per batch")
ap.add_argument("--out", default="exp/zoo_vit.csv")
args = ap.parse_args()


def make_model():
    return timm.create_model("vit_small_patch16_224", img_size=32, patch_size=4, num_classes=10, drop_path_rate=0.1).eval()


ckpt = f"zoo/vit-cifar10/models/model_{args.model:02d}/epoch_100.safetensors"
orig = {k: v.float() for k, v in load_file(ckpt).items()}
is_gain = {k: v.ndim == 1 and k.endswith(".weight") for k, v in orig.items()}

data = torch.load("data/cifar10_test.pt")
mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


@torch.inference_mode()
def accuracy(sd):
    net = make_model()
    net.load_state_dict(sd, strict=True)
    net = net.to(args.device)
    correct = 0
    for i in range(0, len(data["labels"]), 500):
        x = data["images"][i:i + 500].permute(0, 3, 1, 2).float() / 255
        x = ((x - mean) / std).to(args.device)
        correct += (net(x).argmax(1).cpu() == data["labels"][i:i + 500]).sum().item()
    return 100 * correct / len(data["labels"])


def rows_of(v):
    return v.reshape(1, -1) if v.ndim <= 1 else v.reshape(v.shape[0], -1)


def safe(target, s):
    return torch.where(s > 1e-8, target / s.clamp_min(1e-8), torch.ones_like(s))


def plan(scheme, t):
    p = {}
    for k, v in orig.items():
        r = rows_of(v)
        c = torch.full((1, 1), 1.0 if is_gain[k] else 0.0)
        if scheme == "plain":
            m, s = torch.zeros(1, 1), torch.ones(1, 1)
        elif scheme in ("tensor", "tensor_up"):
            m = c
            s = safe(torch.tensor(t), (r - c).std()).reshape(1, 1)
            if scheme == "tensor_up":
                s = s.clamp_min(1.0)
        elif scheme == "row":
            m = c
            s = safe(torch.tensor(t), (r - c).std(dim=1, keepdim=True)) if r.shape[1] > 1 else torch.ones(r.shape[0], 1)
        elif scheme == "row_z":
            m = r.mean(dim=1, keepdim=True) if r.shape[1] > 1 else torch.zeros(r.shape[0], 1)
            s = safe(torch.tensor(t), r.std(dim=1, keepdim=True)) if r.shape[1] > 1 else torch.ones(r.shape[0], 1)
        else:
            raise SystemExit(f"unknown scheme {scheme}")
        p[k] = (m, s)
    return p


pipeline = WeightSpacePipeline.from_pretrained(args.theta).to(args.device)


def round_trip(p):
    seen = {k: ((rows_of(v) - p[k][0]) * p[k][1]).reshape(v.shape) for k, v in orig.items()}
    net = make_model()
    net.load_state_dict(seen, strict=True)
    dec = pipeline.decode(pipeline.encode(net.cpu(), batch_size=args.batch_size), batch_size=args.batch_size).state_dict
    return {k: (rows_of(dec[k].detach().cpu().float()) / p[k][1] + p[k][0]).reshape(orig[k].shape) for k in orig}


def measure(back):
    num = sum(((back[k] - orig[k]) ** 2).sum() for k in orig)
    den = sum((orig[k] ** 2).sum() for k in orig)
    flat = total = 0
    for k, v in orig.items():
        c = 1.0 if is_gain[k] else 0.0
        o, b = rows_of(v) - c, rows_of(back[k]) - c
        oo = (o * o).sum(dim=1)
        ok = oo > 0
        flat += int(((o * b).sum(dim=1)[ok] / oo[ok] < 0.5).sum())
        total += int(ok.sum())
    return (num / den).sqrt().item(), flat, total


base = accuracy(orig)
print(f"ViT model_{args.model:02d}: original {base:.2f}%", flush=True)
new = not os.path.exists(args.out)
with open(args.out, "a") as f:
    if new:
        f.write("model,scheme,target,original_acc,acc,rel_error,flattened_rows,rows\n")
    for item in args.schemes:
        scheme, _, t = item.partition(":")
        t = float(t) if t else 0.0
        back = round_trip(plan(scheme, t))
        acc = accuracy(back)
        err, flat, total = measure(back)
        print(f"  {scheme:9s} {t:<4}: {acc:.2f}%  rel error {err:.3f}  flattened rows {flat}/{total}", flush=True)
        f.write(f"{args.model},{scheme},{t},{base:.2f},{acc:.2f},{err:.4f},{flat},{total}\n")
        f.flush()
