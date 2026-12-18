

      
"""The GPT from train_gpt.py, rebuilt so it can be used outside training.

Same layer names as train_gpt.py, so its model.pt files load straight in.
One change: the causal mask (tril) is no longer saved with the weights, so Theta
only sees real weights. Old model.pt files still load: their tril entries are dropped.
"""
import os

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

BLOCK_SIZE = 128
N_HEAD = 4


class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size=BLOCK_SIZE):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # persistent=False: the mask is rebuilt on load instead of being saved as "weights"
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)), persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        k, q, v = self.key(x), self.query(x), self.value(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        return F.softmax(wei, dim=-1) @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.heads = nn.ModuleList([Head(n_embd, n_embd // n_head) for _ in range(n_head)])
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        return self.proj(torch.cat([h(x) for h in self.heads], dim=-1))


class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.ReLU(), nn.Linear(4 * n_embd, n_embd))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, use_attn=True, use_ffwd=True):
        super().__init__()
        if use_attn:
            self.sa = MultiHeadAttention(n_embd, n_head)
            self.ln1 = nn.LayerNorm(n_embd)
        if use_ffwd:
            self.ffwd = FeedForward(n_embd)
            self.ln2 = nn.LayerNorm(n_embd)
        self.use_attn, self.use_ffwd = use_attn, use_ffwd

    def forward(self, x):
        if self.use_attn:
            x = x + self.sa(self.ln1(x))
        if self.use_ffwd:
            x = x + self.ffwd(self.ln2(x))
        return x


class GPT(nn.Module):
    """A = attention + FFN, M = FFN only, S = attention only."""

    def __init__(self, vocab_size, n_embd, pattern, block_size=BLOCK_SIZE, n_head=N_HEAD):
        super().__init__()
        assert set(pattern) <= {"A", "M", "S"}, f"pattern can only use A, M and S, got {pattern}"
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[
            Block(n_embd, n_head, use_attn=(p in "AS"), use_ffwd=(p in "AM")) for p in pattern
        ])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=idx.device))
        logits = self.lm_head(self.ln_f(self.blocks(x)))
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))


def load_model(path, n_embd, pattern):
    """Loads a model.pt saved by train_gpt.py (drops the old tril entries)."""
    sd = torch.load(path, map_location="cpu")
    sd = {k: v for k, v in sd.items() if not k.endswith(".tril")}
    model = GPT(sd["token_embedding_table.weight"].shape[0], n_embd, pattern)
    model.load_state_dict(sd)   # strict: fails loudly if the pattern or width is wrong
    return model.eval()


def load_val_ids(root="."):
    """The same 90/10 split as train_gpt.py; returns the validation tokens."""
    npy = os.path.join(root, "tok500.npy")
    if not os.path.exists(npy):
        from fast_bpe import Tokenizer
        tok = Tokenizer.load(os.path.join(root, "tok500.json"))
        text = open(os.path.join(root, "TinyStoriesV2-GPT4-valid.txt"), encoding="utf-8").read()
        np.save(npy, np.array(tok.encode(text), dtype=np.uint16))
    try:
        arr = np.load(npy)
    except ValueError:
        arr = np.zeros(())
    if arr.ndim != 1 or arr.size < 100_000:
        raise SystemExit(f"{npy} is not a list of tokens (shape {arr.shape}, {arr.size} values). "
                         "Delete it and rerun to rebuild it from tok500.json and TinyStoriesV2-GPT4-valid.txt.")
    ids = torch.from_numpy(arr.astype(np.int64))
    return ids[int(0.9 * len(ids)):]


@torch.no_grad()
def val_loss(model, val_ids, device, batches=100, batch_size=32, block_size=BLOCK_SIZE, seed=0):
    """Mean loss on the same fixed random batches every time, so before/after compare fairly."""
    g = torch.Generator().manual_seed(seed)
    model = model.to(device).eval()
    total = 0.0
    for _ in range(batches):
        ix = torch.randint(len(val_ids) - block_size - 1, (batch_size,), generator=g)
        x = torch.stack([val_ids[i:i + block_size] for i in ix]).to(device)
        y = torch.stack([val_ids[i + 1:i + block_size + 1] for i in ix]).to(device)
        total += model(x, y)[1].item()
    return total / batches

    