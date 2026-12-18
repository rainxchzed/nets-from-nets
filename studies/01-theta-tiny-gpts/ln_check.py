import argparse
import math
import os

import torch
from theta import WeightSpacePipeline
from theta.tokenizer import ThetaTokenizer

from tinygpt import GPT, load_model, load_val_ids, val_loss

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--n_embd", type=int, required=True)
ap.add_argument("--pattern", required=True)
ap.add_argument("--theta", default="weightspacelabs/theta-200M")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--lape", default=None, help="label file (default lape/d{n_embd}_{pattern}.pt)")
ap.add_argument("--batches", type=int, default=100, help="validation batches of 32 x 128 tokens")
ap.add_argument("--out", default=None, help="also append the lines to this text file")
args = ap.parse_args()

lape_path = args.lape or f"lape/d{args.n_embd}_{args.pattern}.pt"
if not os.path.exists(lape_path):
    raise SystemExit(f"missing {lape_path}: run make_lape.py first")
lape = torch.load(lape_path)

model = load_model(args.model, args.n_embd, args.pattern)
vocab = model.token_embedding_table.weight.shape[0]
n_weights = sum(p.numel() for p in model.parameters())

pipeline = WeightSpacePipeline.from_pretrained(args.theta).to(args.device)
encoded = pipeline.encode(model.cpu(), lape=lape)
decoded = pipeline.decode(encoded, lape=lape)

rebuilt = GPT(vocab, args.n_embd, args.pattern)
rebuilt.load_state_dict({k: v.float() for k, v in decoded.state_dict.items()})

orig = model.state_dict()
dec = rebuilt.state_dict()

lines = []
for k in orig:
    if "ln" not in k:
        continue
    
    if k.endswith("weight"):    
        o = orig[k] - 1
        d = dec[k] - 1
    else:
        o = orig[k]
        d = dec[k]
    
    slope = (o * d).sum() / (o * o).sum()
    correlation = torch.corrcoef(torch.stack([o, d]))[0, 1]
    
    line = f"{k:28} slope {slope:.3f} corr {correlation:.3f} std {o.std():.3f} -> {d.std():.3f}"
    print(line)
    lines.append(line)

if args.out:
    seed = os.path.basename(os.path.dirname(args.model)).rsplit("_s", 1)[-1]
    with open(args.out, "a", encoding="utf-8") as f:
        f.write(f"== {args.pattern} s{seed}\n" + "\n".join(lines) + "\n")
