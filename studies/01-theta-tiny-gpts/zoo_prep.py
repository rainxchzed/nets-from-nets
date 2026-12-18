"""One-time download for the Theta eval-zoo test. Needs internet, so run it in a normal PowerShell window,
not the queue window (that one is set to offline mode).

    python zoo_prep.py

Downloads:
  zoo/vit-cifar10/models/model_0X/epoch_100.safetensors   5 ViT-S CIFAR-10 models from Theta's own eval zoo (about 430 MB)
  data/cifar10_test.pt                                     the 10,000 CIFAR-10 test images as one tensor file
Then checks that every library zoo_test.py needs is importable.
"""
import os

import torch

print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
import timm  # noqa: E402
import torchvision  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

print(f"timm {timm.__version__}, torchvision {torchvision.__version__}")

ZOO = "weightspacelabs/eval-zoo-vit-cifar10"
for i in range(5):
    name = f"models/model_{i:02d}/epoch_100.safetensors"
    path = hf_hub_download(ZOO, name, repo_type="dataset", local_dir="zoo/vit-cifar10")
    sd = load_file(path)
    print(f"{name}: {sum(v.numel() for v in sd.values()):,} numbers")

os.makedirs("data", exist_ok=True)
if not os.path.exists("data/cifar10_test.pt"):
    try:
        ds = torchvision.datasets.CIFAR10("data", train=False, download=True)
        images, labels = torch.from_numpy(ds.data), torch.tensor(ds.targets)
    except Exception as e:  # the Toronto server can be slow or blocked; fall back to Hugging Face
        print(f"torchvision download failed ({e}); trying Hugging Face instead")
        import numpy as np
        from datasets import load_dataset
        ds = load_dataset("uoft-cs/cifar10", split="test")
        images = torch.from_numpy(np.stack([np.array(img) for img in ds["img"]]))
        labels = torch.tensor(ds["label"])
    torch.save({"images": images, "labels": labels}, "data/cifar10_test.pt")
d = torch.load("data/cifar10_test.pt")
print(f"CIFAR-10 test: images {tuple(d['images'].shape)} {d['images'].dtype}, labels {tuple(d['labels'].shape)}")

model = timm.create_model("vit_small_patch16_224", img_size=32, patch_size=4, num_classes=10, drop_path_rate=0.1)
model.load_state_dict(load_file("zoo/vit-cifar10/models/model_00/epoch_100.safetensors"), strict=True)
print("ready: ViT loads, data is in place")
