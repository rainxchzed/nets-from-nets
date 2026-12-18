"""Spread (standard deviation) of every tensor in the five ViT-S models used in zoo_test.py.

    python vit_spread.py

LayerNorm gains (1-D tensors named *.weight) are measured as their deviation from 1, as in zoo_test.py.
Writes exp/vit_spread.csv.
"""
from safetensors.torch import load_file

with open("exp/vit_spread.csv", "w") as f:
    f.write("model,tensor,numel,std\n")
    for i in range(5):
        sd = load_file(f"zoo/vit-cifar10/models/model_{i:02d}/epoch_100.safetensors")
        for k, v in sd.items():
            v = v.float()
            if v.numel() < 2:
                continue
            c = v - 1 if v.ndim == 1 and k.endswith(".weight") else v
            f.write(f"{i},{k},{v.numel()},{c.std().item():.5f}\n")
print("wrote exp/vit_spread.csv")
