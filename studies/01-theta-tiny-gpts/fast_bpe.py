"""
Fast byte-level BPE tokenizer (GPT-2 style pre-tokenization, CS336-style tie rule).

Train:
    python fast_bpe.py train --input TinyStoriesV2-GPT4-valid.txt --vocab-size 5000 --out tok5k.json
Evaluate (compression, speed, round trip):
    python fast_bpe.py eval --tok tok5k.json --input TinyStoriesV2-GPT4-valid.txt

Why it's fast:
1. Count each distinct pre-token ("word") once, with how often it appears.
2. Keep pair counts up to date after each merge, touching only the words that
   contain the merged pair, instead of recounting everything.
3. Pre-tokenization (the regex step) runs on several CPU cores.
The merge loop itself stays sequential: each merge depends on the previous one.
"""

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

import regex as re

PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
SPECIALS = ["<|endoftext|>"]


# ---------------------------------------------------------------- pre-tokenization

def split_on_specials(text, specials):
    """Split text around special tokens, keeping them as separate items."""
    if not specials:
        return [text]
    pattern = "(" + "|".join(re.escape(s) for s in sorted(specials, key=len, reverse=True)) + ")"
    return [part for part in re.split(pattern, text) if part]


def _count_words(docs):
    """Worker: count pre-tokens (as bytes) in a list of documents."""
    counts = Counter()
    for doc in docs:
        for m in PAT.finditer(doc):
            counts[m.group().encode("utf-8")] += 1
    return counts


def count_words(text, specials, workers):
    """word bytes -> how many times it appears. Special tokens are dropped here."""
    docs = [p for p in split_on_specials(text, specials) if p not in specials]
    if workers <= 1 or len(docs) < 1000:
        return _count_words(docs)
    n = workers * 4
    batches = [docs[i::n] for i in range(n)]
    total = Counter()
    with Pool(workers) as pool:
        for c in pool.imap_unordered(_count_words, batches):
            total.update(c)
    return total


# ---------------------------------------------------------------- training

def merge_word(ids, pair, new_id):
    """Replace every non-overlapping occurrence of pair in ids, left to right."""
    out, i, a, b = [], 0, pair[0], pair[1]
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train_bpe(word_counts, vocab_size, specials, verbose=True):
    """Returns (vocab: id -> bytes, merges: list of (a, b, new_id))."""
    vocab = {i: bytes([i]) for i in range(256)}
    for s in specials:
        vocab[len(vocab)] = s.encode("utf-8")

    words = [list(w) for w in word_counts]          # each word as a list of ids
    freqs = list(word_counts.values())

    pair_counts = defaultdict(int)                   # (a, b) -> weighted count
    where = defaultdict(set)                         # (a, b) -> indices of words containing it
    for wi, (ids, f) in enumerate(zip(words, freqs)):
        for p in zip(ids, ids[1:]):
            pair_counts[p] += f
            where[p].add(wi)

    merges = []
    t0 = time.time()
    while len(vocab) < vocab_size and pair_counts:
        top = max(pair_counts.values())
        if top <= 0:
            break
        # tie rule: among the most frequent pairs, pick the lexicographically greater (bytes, bytes)
        best = max((p for p, c in pair_counts.items() if c == top),
                   key=lambda p: (vocab[p[0]], vocab[p[1]]))
        new_id = len(vocab)
        vocab[new_id] = vocab[best[0]] + vocab[best[1]]
        merges.append((best[0], best[1], new_id))

        for wi in list(where[best]):
            ids, f = words[wi], freqs[wi]
            if len(ids) < 2:
                continue
            for p in zip(ids, ids[1:]):              # remove this word's old pairs
                pair_counts[p] -= f
                if pair_counts[p] == 0:
                    del pair_counts[p]
            new_ids = merge_word(ids, best, new_id)
            words[wi] = new_ids
            for p in zip(new_ids, new_ids[1:]):      # add its new pairs
                pair_counts[p] += f
                where[p].add(wi)
        where.pop(best, None)
        pair_counts.pop(best, None)

        if verbose and len(merges) % 500 == 0:
            print(f"  {len(merges)} merges, {time.time() - t0:.1f}s, last: {vocab[new_id]!r}")
    return vocab, merges


# ---------------------------------------------------------------- tokenizer

class Tokenizer:
    def __init__(self, merges, specials):
        self.specials = list(specials)
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.special_ids = {}
        for s in self.specials:
            self.special_ids[s] = len(self.vocab)
            self.vocab[len(self.vocab)] = s.encode("utf-8")
        self.merges = [tuple(m) for m in merges]
        self.ranks = {}                               # (a, b) -> (rank, new_id)
        for rank, (a, b, new_id) in enumerate(self.merges):
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
            self.ranks[(a, b)] = (rank, new_id)
        self._cache = {}

    def _encode_word(self, word_bytes):
        if word_bytes in self._cache:
            return self._cache[word_bytes]
        ids = list(word_bytes)
        while len(ids) >= 2:
            # the pair learned earliest wins
            best = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, (float("inf"),))[0])
            if best not in self.ranks:
                break
            ids = merge_word(ids, best, self.ranks[best][1])
        self._cache[word_bytes] = ids
        return ids

    def encode(self, text):
        out = []
        for part in split_on_specials(text, self.specials):
            if part in self.special_ids:
                out.append(self.special_ids[part])
            else:
                for m in PAT.finditer(part):
                    out.extend(self._encode_word(m.group().encode("utf-8")))
        return out

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"specials": self.specials, "merges": self.merges}, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls(d["merges"], d["specials"])


# ---------------------------------------------------------------- command line

def cmd_train(args):
    text = open(args.input, encoding="utf-8").read()
    print(f"read {len(text):,} characters")
    t0 = time.time()
    wc = count_words(text, SPECIALS, args.workers)
    t1 = time.time()
    print(f"pre-tokenized: {sum(wc.values()):,} words, {len(wc):,} distinct, in {t1 - t0:.1f}s")
    vocab, merges = train_bpe(wc, args.vocab_size, SPECIALS)
    t2 = time.time()
    print(f"trained {len(merges):,} merges (vocab {len(vocab):,}) in {t2 - t1:.1f}s")
    tok = Tokenizer(merges, SPECIALS)
    tok.save(args.out)
    longest = sorted(tok.vocab.values(), key=len, reverse=True)[:10]
    print("longest tokens:", [t.decode("utf-8", errors="replace") for t in longest])
    print(f"saved to {args.out}")


def cmd_eval(args):
    tok = Tokenizer.load(args.tok)
    text = open(args.input, encoding="utf-8").read()
    if args.max_chars:
        text = text[: args.max_chars]
    t0 = time.time()
    ids = tok.encode(text)
    t1 = time.time()
    n_bytes = len(text.encode("utf-8"))
    print(f"vocab size:        {len(tok.vocab):,}")
    print(f"text:              {n_bytes:,} bytes")
    print(f"tokens:            {len(ids):,}")
    print(f"bytes per token:   {n_bytes / max(len(ids), 1):.2f}   (higher = better compression)")
    print(f"encode time:       {t1 - t0:.1f}s")
    sample = text[:20000]
    print(f"round trip OK:     {tok.decode(tok.encode(sample)) == sample}")
    print(f"round trip Russian: {tok.decode(tok.encode('привет, мир!')) == 'привет, мир!'}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--input", required=True)
    t.add_argument("--vocab-size", type=int, default=5000)
    t.add_argument("--out", default="tokenizer.json")
    t.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    e = sub.add_parser("eval")
    e.add_argument("--tok", required=True)
    e.add_argument("--input", required=True)
    e.add_argument("--max-chars", type=int, default=0)
    args = ap.parse_args()
    cmd_train(args) if args.cmd == "train" else cmd_eval(args)


if __name__ == "__main__":
    main()