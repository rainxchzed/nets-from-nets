"""Checks theta_rescale.roundtrip_with_rescale against normscale.py (setting std 0.3) on the standard layout, seed 1337."""
import csv

import torch
from theta import WeightSpacePipeline

from theta_rescale import roundtrip_with_rescale
from tinygpt import GPT, load_model, load_val_ids, val_loss

device = "cuda" if torch.cuda.is_available() else "cpu"
pipeline = WeightSpacePipeline.from_pretrained("weightspacelabs/theta-200M").to(device)
lape = torch.load("lape/d128_AAAAA.pt")
model = load_model("exp/d128_lr0.003_AAAAA_s1337/model.pt", 128, "AAAAA")
state = roundtrip_with_rescale(pipeline, model, lape=lape, target=0.3)
m = GPT(500, 128, "AAAAA")
m.load_state_dict(state)
got = val_loss(m, load_val_ids(), device, batches=100)
want = [r["round_trip"] for r in csv.DictReader(open("exp/normscale.csv"))
        if r["pattern"] == "AAAAA" and r["seed"] == "1337" and r["labels"] == "real" and r["setting"] == "std" and r["value"] == "0.3"]
print(f"helper round trip, s1337, target 0.3: {got:.4f}   normscale.py: {want}")
