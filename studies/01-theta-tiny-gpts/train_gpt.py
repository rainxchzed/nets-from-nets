from fast_bpe import Tokenizer

import argparse

import torch
import torch.nn as nn
from torch.nn import functional as F

import time

import numpy as np, torch
import os

def train_model(learning_rate, n_embd, pattern, seed):
    assert set(pattern) <= {"A", "M", "S"}, f"pattern can only use A, M, and S got {pattern}"
    torch.manual_seed(seed)

    # hyperparams
    batch_size = 32
    block_size = 128
    max_iters = 5000 # better keep this 5001 next time
    eval_interval = 500
    # learning_rate = 1e-3
    device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    eval_iters = 200
    n_head = 4

    run_dir = os.path.join("exp", f"d{n_embd}_lr{learning_rate}_{pattern}_s{seed}")
    os.makedirs(run_dir, exist_ok=True)

    log_path    = os.path.join(run_dir, "log.csv")
    model_path  = os.path.join(run_dir, "model.pt")
    sample_path = os.path.join(run_dir, "sample.txt")
    open(log_path, "w").close()  # start a fresh log, even if this run is repeated

    tok = Tokenizer.load("tok500.json")
    if not os.path.exists("tok500.npy"):
        text = open("TinyStoriesV2-GPT4-valid.txt", encoding="utf-8").read()
        np.save("tok500.npy", np.array(tok.encode(text), dtype=np.uint16))
    data = torch.from_numpy(np.load("tok500.npy").astype(np.int64))
    n = int(.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    vocab_size = len(tok.vocab)

    def get_batch(split):
        data = train_data if split == "train" else val_data
        ix = torch.randint(len(data) - block_size, (batch_size,))
        x = torch.stack([data[i:i+block_size] for i in ix])
        y = torch.stack([data[i+1:i+block_size+1] for i in ix])
        x, y = x.to(device), y.to(device)
        return x, y


    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ['train', 'eval']:
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                X, Y = get_batch(split)
                logits, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean()
        model.train()
        return out

    class Block(nn.Module):
        def __init__(self, n_embd, n_head, use_attn=True, use_ffwd=True):
            super().__init__()
            head_size = n_embd // n_head
            if use_attn:
                self.sa = MultiHeadAttention(n_head, head_size)
                self.ln1 = nn.LayerNorm(n_embd)

            if use_ffwd:
                self.ffwd = FeedForward(n_embd)
                self.ln2 = nn.LayerNorm(n_embd)

            self.use_attn = use_attn
            self.use_ffwd = use_ffwd
            

        def forward(self, x):
            if self.use_attn:
                x = x + self.sa(self.ln1(x))
            if self.use_ffwd:
                x = x + self.ffwd(self.ln2(x))
            return x
        
    class Head(nn.Module):
        """ one head of self-attention """

        def __init__(self, head_size):
            super().__init__()
            self.key = nn.Linear(n_embd, head_size, bias=False)
            self.query = nn.Linear(n_embd, head_size, bias=False)
            self.value = nn.Linear(n_embd, head_size, bias=False)
            self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

        def forward(self, x):
            B,T,C =  x.shape
            k = self.key(x)
            q = self.query(x)

            # compute attention scores
            wei = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5 # B, T, C @ B, C, T -> B, T, T
            wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
            wei = F.softmax(wei, dim=-1)

            v = self.value(x)
            out = wei @ v
            return out

    class MultiHeadAttention(nn.Module):
        """ multiple heads of self-attention in parallel """

        def __init__(self, num_heads, head_size):
            super().__init__()
            self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
            self.proj = nn.Linear(n_embd, n_embd)
            
        def forward(self, x):
            out = torch.cat([h(x) for h in self.heads], dim=-1)
            out = self.proj(out)
            return out

    class FeedForward(nn.Module):
        """ a simple linear layer followed by a non-linearity """
        
        def __init__(self, n_embd):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_embd, 4 * n_embd),
                nn.ReLU(),
                nn.Linear(4 * n_embd, n_embd),
            )
        
        def forward(self, x):
            return self.net(x)

    class GPT(nn.Module):
        def __init__(self, vocab_size) -> None:
            super().__init__()
            self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
            self.position_embedding_table = nn.Embedding(block_size, n_embd) # ContextSize, C
            self.blocks = nn.Sequential(*[
                Block(n_embd, n_head=n_head, use_attn=(p == "A" or p == "S"), use_ffwd=(p == "A" or p == "M")) 
                for p in pattern
            ])
            self.ln_f = nn.LayerNorm(n_embd)
            self.lm_head = nn.Linear(n_embd, vocab_size)

        def forward(self, idx, targets=None):
            B, T = idx.shape
            
            tok_emb = self.token_embedding_table(idx)  # (B,T,C)
            pos_emb = self.position_embedding_table(torch.arange(T, device=device))
            x = tok_emb + pos_emb
            x = self.blocks(x)
            x = self.ln_f(x)
            logits = self.lm_head(x)

            if targets is None:
                loss = None
            else:
                B, T, C = logits.shape
                logits = logits.view(B*T, C)
                targets = targets.view(B*T)
                loss = F.cross_entropy(logits, targets)

            return logits, loss

        def generate(self, idx, max_new_token):
            for _ in range(max_new_token):
                idx_cond = idx[:, -block_size:]
                logits, loss = self(idx_cond)
                logits = logits[:, -1, :]  # (B, T)
                probs = F.softmax(logits, dim=-1)
                id_next = torch.multinomial(probs, num_samples=1)
                idx = torch.cat((idx, id_next), dim=1)
            return idx


    model = GPT(vocab_size)
    m = model.to(device)
    n_params = sum(p.numel() for p in m.parameters())
    print(f"pattern {pattern}: {n_params} params")

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    torch.manual_seed(seed)
    t0 = time.time()
    for iter in range(max_iters):
        if iter % eval_interval == 0:
            losses = estimate_loss()
            print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['eval']:.4f} ({time.time() - t0:.0f}s)")
            with open(log_path, "a") as f:
                f.write(f"{iter},{losses['train']:.4f},{losses['eval']:.4f}\n")

        xb, yb = get_batch('train')

        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    sec_per_step = (time.time() - t0) / max_iters

    torch.save(m.state_dict(), model_path)

    start = torch.tensor([tok.encode("<|endoftext|>")], dtype=torch.long, device=device)
    with open(sample_path, "w", encoding="utf-8") as f:
        f.write(tok.decode(m.generate(start, max_new_token=500)[0].tolist()))

    final = estimate_loss()
    with open("exp/summary_arch.csv", "a") as f:
        f.write(f"{pattern},{n_embd},{learning_rate},{n_params},{final['train']:.4f},{final['eval']:.4f},{sec_per_step:.4f},{seed}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--learning_rate", required=True, type=float)
    ap.add_argument("--n_embd", required=True, type=int)
    ap.add_argument("--pattern", default="AAAAAA")
    ap.add_argument("--seed", default=1337, type=int)
    args = ap.parse_args()
    train_model(args.learning_rate, args.n_embd, args.pattern, args.seed)

if __name__ == "__main__":
    main()