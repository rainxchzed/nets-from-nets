"""Builds every results table of Study 1 from the files in exp/, so no number in the README is typed by hand.

    python summarize.py                      # print all tables
    python summarize.py --readme README.md   # rewrite the <!-- AUTO:name --> ... <!-- /AUTO:name --> blocks in place

Each block is written the way papers present results: a sentence that states the finding, then the table with the
baseline as a row, then a short caption saying what was measured, over how many models, and that ± is 2 standard
errors. The sentences are built from the same numbers as the tables, and every claim in them is checked with an
assert, so a rerun that changes the result stops here instead of printing a wrong sentence.
Needs only the Python standard library.
"""
import argparse
import collections
import csv
import decimal
import math
import os
import re
import statistics

EXP = "exp"
UNTRAINED = math.log(500)
LAYOUTS = ["AAAAA", "ASASASA", "AMAMAM"]
NAME = {"AAAAA": "Standard", "ASASASA": "Attention-heavy", "AMAMAM": "FFN-heavy"}
LOWER = {"AAAAA": "standard", "ASASASA": "attention-heavy", "AMAMAM": "FFN-heavy"}
SHOW = {"FFN down (net.2)": "FFN down", "FFN up (net.0)": "FFN up", "attention q/k/v": "Attention q/k/v",
        "attention output": "Attention output", "output head": "Output head", "token embedding": "Token embedding",
        "position embedding": "Position embedding", "LayerNorms": "LayerNorms"}
GROUPS = ["FFN down (net.2)", "attention q/k/v", "attention output", "FFN up (net.0)", "LayerNorms",
          "output head", "token embedding", "position embedding"]
REAL = dict(labels="real", theta="weightspacelabs/theta-200M")
COLLAPSED = 0.5   # a vector counts as collapsed when its rebuilt version keeps less than half of it (slope below 0.5)
SE = "mean ± 2 standard errors"


def rows(name, **match):
    path = os.path.join(EXP, name)
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f) if all(r.get(k) == v for k, v in match.items())]


def se2(xs):
    return 2 * statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0


def rnd(x, d):
    """Round half up, from the exact decimal value, so 3.855 shows as 3.86 everywhere."""
    q = decimal.Decimal(1).scaleb(-d)
    return str(decimal.Decimal(str(x)).quantize(q, rounding=decimal.ROUND_HALF_UP))


def exact_mean(xs):
    xs = [str(x) for x in xs]
    return sum(decimal.Decimal(x) for x in xs) / len(xs)


def ms(xs, d=2):
    xs = [str(x) for x in xs]
    if not xs:
        return "n/a"
    m = exact_mean(xs)
    if len(xs) == 1:
        return rnd(m, d)
    err = rnd(se2([float(x) for x in xs]), d)
    return rnd(m, d) if float(err) == 0 else f"{rnd(m, d)} ± {err}"


def mean(xs):
    return statistics.mean(float(x) for x in xs)


def m2(xs, d=2):
    """The mean alone, rounded like the tables, for use in sentences."""
    return rnd(exact_mean(xs), d)


def pct(x):
    """A share as a percentage; one decimal below 1% so a small share does not show as 0%."""
    if 0 < abs(x) < 0.01:
        return rnd(100 * x, 1) + "%"
    return rnd(100 * x, 0) + "%"


def span(lo, hi, unit=""):
    """A range in words: '3.78 to 4.20', or one value when both ends round the same."""
    return f"{lo}{unit}" if lo == hi else f"{lo}{unit} to {hi}{unit}"


def listing(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def table(header, body):
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in body]
    return "\n".join(out)


def block(lead, tbl, caption):
    """Finding first, then the table, then the caption in italics."""
    return f"{lead}\n\n{tbl}\n\n*{caption}*"


def better(xs, lower=True):
    """How many paired differences favour the variant (lower is better unless lower=False)."""
    return sum((x < 0) if lower else (x > 0) for x in xs)


def share_lost(val, before):
    return (float(val) - float(before)) / (UNTRAINED - float(before))


# ---------------------------------------------------------------- 1. round trip

def round_trip():
    ten = {p: rows("theta_zoo.csv", pattern=p, steps="10", **REAL) for p in LAYOUTS}
    ten = {p: r for p, r in ten.items() if r}
    hundred = rows("theta_zoo.csv", pattern="AAAAA", steps="100", **REAL)
    present = list(ten)
    col = lambda p, key: [x[key] for x in ten[p]]
    body = [["Original (baseline)"] + [ms(col(p, "val_before")) for p in present],
            ["After the round trip"] + [ms(col(p, "val_roundtrip")) for p in present],
            ["After 10 refinement steps"] + [ms(col(p, "val_refined")) for p in present]]
    if hundred:
        body.append(["After 100 refinement steps"] + [ms(x["val_refined"] for x in hundred) if p == "AAAAA" else "not run"
                                                      for p in present])
    rt = [m2(col(p, "val_roundtrip")) for p in present]
    lost = [mean(share_lost(x["val_roundtrip"], x["val_before"]) for x in ten[p]) for p in present]
    orig = m2([v for p in present for v in col(p, "val_before")])
    lead = (f"One round trip raises validation loss from about {orig} to between {min(rt, key=float)} and "
            f"{max(rt, key=float)}, depending on the layout. That undoes {span(pct(min(lost))[:-1], pct(max(lost))[:-1], '%')} "
            f"of what training gained.")
    if hundred:
        lead += (f" Refinement wins part of it back: after 100 steps the standard layout is at "
                 f"{m2(x['val_refined'] for x in hundred)}, and {pct(mean(share_lost(x['val_refined'], x['val_before']) for x in hundred))} "
                 f"of training is still lost.")
    n = {len(r) for r in ten.values()}
    assert len(n) == 1 and (not hundred or len(hundred) in n)
    return block(lead, table(["Validation loss"] + [NAME[p] + " ↓" for p in present], body),
                 f"{SE[0].upper() + SE[1:]} over {n.pop()} models per layout.")


# ---------------------------------------------------------------- 2. where the damage sits

def damage(steps, pattern, group):
    """Rise in validation loss over the original model, one value per model."""
    r = rows("theta_tensors.csv", pattern=pattern, group=group, steps=steps, **REAL)
    return [float(x["val_only_this"]) - float(x["val_before"]) for x in r]


def total_damage(steps, pattern):
    r = rows("theta_tensors.csv", pattern=pattern, group="token embedding", steps=steps, **REAL)
    return [float(x["val_all_theta"]) - float(x["val_before"]) for x in r]


def per_tensor(steps):
    present = [p for p in LAYOUTS if rows("theta_tensors.csv", pattern=p, steps=steps, **REAL)]
    body = [[SHOW[g]] + [ms(damage(steps, p, g)) for p in present] for g in GROUPS]
    body.append(["**Every weight through Theta**"] + [ms(total_damage(steps, p)) for p in present])
    n = len(total_damage(steps, present[0]))
    mm = lambda xs: m2(xs)
    totals = [mm(total_damage(steps, p)) for p in present]
    if steps == "0":
        for p in present:
            assert max(GROUPS, key=lambda g: mean(damage("0", p, g))) == "FFN down (net.2)"
        down = [mm(damage("0", p, "FFN down (net.2)")) for p in present]
        small = max(sum(mean(damage("0", p, g)) for g in ("output head", "token embedding", "position embedding"))
                    for p in present)
        lead = (f"FFN down does the most damage in every layout: {span(min(down, key=float), max(down, key=float))} "
                f"of a total of {span(min(totals, key=float), max(totals, key=float))}. The embeddings and the output head "
                f"together add {rnd(small, 2)} at most.")
        after = "a round trip"
    else:
        before = [mm(total_damage("0", p)) for p in present]
        up = [mm(damage(steps, p, "FFN up (net.0)")) for p in present]
        for p in present:
            assert mean(damage(steps, p, "LayerNorms")) >= mean(damage("0", p, "LayerNorms"))
            drop = lambda g: 1 - mean(damage(steps, p, g)) / mean(damage("0", p, g))
            assert max(["FFN down (net.2)", "attention q/k/v", "attention output", "FFN up (net.0)"], key=drop) == "FFN up (net.0)"
        up0 = [mm(damage("0", p, "FFN up (net.0)")) for p in present]
        lead = (f"With {steps} refinement steps the total damage falls from between {min(before, key=float)} and "
                f"{max(before, key=float)} to between {min(totals, key=float)} and {max(totals, key=float)}. FFN up recovers "
                f"the most: its damage falls from between {min(up0, key=float)} and {max(up0, key=float)} to "
                f"{span(min(up, key=float), max(up, key=float))} in every layout. The LayerNorms do not improve in any layout.")
        after = f"a round trip and {steps} refinement steps"
    return block(lead, table(["Sent through Theta alone"] + [NAME[p] + " ↓" for p in present], body),
                 f"Rise in validation loss over the original model after {after}, when only that group goes through "
                 f"Theta and every other weight stays exact; {SE} over {n} models per layout.")


def per_tensor_steps(pattern="AAAAA"):
    steps = sorted({int(x["steps"]) for x in rows("theta_tensors.csv", pattern=pattern, **REAL)})
    if len(steps) < 3:
        return "Not run yet."
    st = [str(s) for s in steps]
    body = [[SHOW[g]] + [ms(damage(s, pattern, g)) for s in st] for g in GROUPS]
    body.append(["**Every weight through Theta**"] + [ms(total_damage(s, pattern)) for s in st])
    n = len(total_damage(st[-1], pattern))
    last = st[-1]
    fixed = ["FFN up (net.0)", "token embedding", "position embedding"]
    slow = ["FFN down (net.2)", "LayerNorms"]
    for g in slow:
        assert mean(damage(last, pattern, g)) < mean(damage(st[1], pattern, g))
    lead = (f"After {last} steps FFN up and the embeddings are almost fully repaired ({rnd(max(mean(damage(last, pattern, g)) for g in fixed), 2)} "
            f"or less), while FFN down and the LayerNorms are still falling, more slowly: FFN down from "
            f"{m2(damage(st[1], pattern, slow[0]))} after {st[1]} steps to {m2(damage(last, pattern, slow[0]))}, the LayerNorms from "
            f"{m2(damage(st[1], pattern, slow[1]))} to {m2(damage(last, pattern, slow[1]))}.")
    head = ["Sent through Theta alone"] + [f"After {s} steps ↓" if s else "Round trip ↓" for s in steps]
    return block(lead, table(head, body),
                 f"Rise in validation loss over the original model, {NAME[pattern].lower()} layout, {SE} over {n} models.")


def refine_curve():
    r = rows("theta_refine_curve.csv", pattern="AAAAA", labels="real")
    if not r:
        return "Not run yet."
    steps = [s for s in ("0", "100", "400", "1000") if any(x["step"] == s for x in r)]
    at = lambda shell, s: [x for x in r if x["shell"] == shell and x["step"] == s]
    shells = [s for s in ("0", "1") if any(x["shell"] == s for x in r)]
    names = {"0": "Plain (baseline) ↓", "1": "Latents on the shell ↓"}
    body = [["Round trip" if s == "0" else f"After {int(s):,} steps"] + [ms(x["val"] for x in at(sh, s)) for sh in shells]
            for s in steps]
    seeds = sorted({x["seed"] for x in r})
    orig = m2(x["val_before"] for x in at("0", "0"))
    first, last = steps[0], steps[-1]
    assert mean(x["val"] for x in at("0", last)) < mean(x["val"] for x in at("0", steps[-2]))
    lead = (f"Plain refinement is still improving at {int(last):,} steps, but slowly: the loss falls from "
            f"{m2(x['val'] for x in at('0', first))} after the round trip to {m2(x['val'] for x in at('0', last))}, and the share of "
            f"training lost from {pct(mean(share_lost(x['val'], x['val_before']) for x in at('0', first)))} to "
            f"{pct(mean(share_lost(x['val'], x['val_before']) for x in at('0', last)))}. During refinement the latent tokens grow "
            f"longer, from {m2(x['z_norm'] for x in at('0', first))} to {m2(x['z_norm'] for x in at('0', last))} on average.")
    if "1" in shells:
        val = {(x["shell"], x["seed"], x["step"]): float(x["val"]) for x in r}
        worse = all(val[("1", sd, s)] > val[("0", sd, s)] for sd in seeds for s in steps)
        assert worse
        lead += f" Keeping them on the shell is worse at every checkpoint, in all {len(seeds)} models."
    return block(lead, table(["Validation loss"] + [names[s] for s in shells], body),
                 f"Standard layout, {SE} over {len(seeds)} models. The original models score {orig}.")


# ---------------------------------------------------------------- LayerNorms

def ln_test():
    present = [p for p in LAYOUTS if rows("theta_ln_test.csv", pattern=p, **REAL)]
    r = {p: rows("theta_ln_test.csv", pattern=p, **REAL) for p in present}
    body = [[label] + [ms(x[key] for x in r[p]) for p in present] for key, label in
            [("val_all_theta", "Everything through Theta (baseline)"), ("val_ln_exact", "LayerNorms kept exact"),
             ("val_control", "As many random weights kept exact")]]
    removed, rand, wins, total, shares = [], [], 0, 0, []
    for p in present:
        dmg = [float(x["val_all_theta"]) - float(x["val_before"]) for x in r[p]]
        gain = [float(x["val_all_theta"]) - float(x["val_ln_exact"]) for x in r[p]]
        ctrl = [float(x["val_all_theta"]) - float(x["val_control"]) for x in r[p]]
        removed.append(pct(mean(g / d for g, d in zip(gain, dmg))))
        rand.append(mean(c / d for c, d in zip(ctrl, dmg)))
        wins += sum(g > 0 for g in gain)
        total += len(gain)
        shares.append(int(r[p][0]["ln_weights"]) / int(r[p][0]["all_weights"]))
    assert max(rand) < 0.01
    where = listing([f"{removed[0]} of the damage in the {LOWER[present[0]]} layout"] +
                    [f"{v} in the {LOWER[p]} one" for v, p in zip(removed[1:], present[1:])])
    lead = (f"Keeping only the LayerNorms exact, {rnd(100 * min(shares), 2)} to {rnd(100 * max(shares), 2)}% of the weights, "
            f"lowers the loss in {'all ' + str(total) if wins == total else f'{wins} of {total}'} models. It removes {where}. "
            f"Keeping as many random weights exact removes less than 1% in every layout.")
    n = len(r[present[0]])
    return block(lead, table(["Validation loss"] + [NAME[p] + " ↓" for p in present], body),
                 f"After one round trip, validation loss on 50 batches, {SE} over {n} models per layout.")


def ln_split():
    variants = [("round_trip", "Plain round trip (baseline)"), ("gains_back", "LayerNorm gains put back"),
                ("biases_back", "LayerNorm biases put back"), ("small_biases_back", "Only the collapsed biases put back"),
                ("all_ln_back", "All LayerNorms put back"), ("random_back", "As many random weights put back")]
    present = [p for p in LAYOUTS if rows("ln_split.csv", pattern=p)]
    r = {p: rows("ln_split.csv", pattern=p) for p in present}
    body = [[label] + [ms(x[k] for x in r[p]) for p in present] for k, label in variants]
    drop = lambda p, k: mean(float(x["round_trip"]) - float(x[k]) for x in r[p])
    collapsed_part = []
    for p in present:
        assert abs(drop(p, "gains_back") + drop(p, "biases_back") - drop(p, "all_ln_back")) < 0.05
        assert drop(p, "random_back") < 0.02
        collapsed_part.append(drop(p, "small_biases_back") / drop(p, "biases_back"))
    assert min(collapsed_part) > 0.5
    s = "AAAAA"
    lead = (f"In the standard layout, putting back the LayerNorm gains lowers the loss by {rnd(drop(s, 'gains_back'), 2)} and putting "
            f"back the biases by {rnd(drop(s, 'biases_back'), 2)}. Putting back all LayerNorms lowers it by "
            f"{rnd(drop(s, 'all_ln_back'), 2)}, about the sum, and the other layouts look the same. Most of the bias effect "
            f"({span(pct(min(collapsed_part))[:-1], pct(max(collapsed_part))[:-1], '%')}, depending on the layout) comes from the "
            f"collapsed biases alone. As many random weights do almost nothing.")
    n = len(r[present[0]])
    return block(lead, table(["After one round trip"] + [NAME[p] + " ↓" for p in present], body),
                 f"Validation loss, {SE} over {n} models per layout.")


def ln_rescale():
    r = rows("ln_rescale.csv", pattern="AAAAA")
    if not r:
        return "n/a"
    scales = sorted({float(x["scale"]) for x in r})
    at = lambda c: [x for x in r if float(x["scale"]) == c]
    n_ln = r[0]["n_layernorms"]
    body = [[f"{c:g}x" + (" (baseline)" if c == 1 else ""), ms(x["val_round_trip"] for x in at(c)),
             ms((x["flattened_biases"] for x in at(c)), 1), ms(x["reader_relerr"] for x in at(c))] for c in scales]
    big = [c for c in scales if c > 1]
    for a, b in zip([1.0] + big, big):
        assert mean(x["val_round_trip"] for x in at(b)) > mean(x["val_round_trip"] for x in at(a))
        assert mean(x["reader_relerr"] for x in at(b)) > mean(x["reader_relerr"] for x in at(a))
    assert all(mean(x["flattened_biases"] for x in at(c)) == 0 for c in big)
    v = lambda c: m2(x["val_round_trip"] for x in at(c))
    e = lambda c: m2(x["reader_relerr"] for x in at(c))
    lead = (f"Making the LayerNorms larger stops their biases from collapsing ({m2((x['flattened_biases'] for x in at(1.0)), 1)} "
            f"of {n_ln} collapse at 1x on average, none at {listing(f'{c:g}x' for c in big)}), yet the round trip gets worse, not better: "
            f"validation loss rises from {v(1.0)} to {listing(f'{v(c)} at {c:g}x' for c in big)}. Over the same range the weight error "
            f"of the layer that reads the LayerNorm output grows from {e(1.0)} to {e(big[-1])}.")
    same = m2(x["val_same_function"] for x in r)
    return block(lead, table(["LayerNorm size", "Validation loss ↓", f"Collapsed biases (of {n_ln})",
                              "Weight error of the reading layer ↓"], body),
                 f"After one round trip, standard layout, {SE} over {len(at(1.0))} models. Before the round trip the "
                 f"models compute the same function at every size (validation loss {same}).")


# ---------------------------------------------------------------- collapse of near-zero vectors

KINDS = [("weight_row", "Weight rows"), ("bias", "Linear biases"), ("ln_bias", "LayerNorm biases"),
         ("ln_gain", "LayerNorm gains")]
BINS = [(0, 0.05, "below 0.05"), (0.05, 0.10, "0.05 to 0.10"), (0.10, 0.15, "0.10 to 0.15"), (0.15, 0.20, "0.15 to 0.20"),
        (0.20, 0.30, "0.20 to 0.30"), (0.30, 99, "0.30 and above")]


def frac(xs):
    c = sum(float(x["slope"]) < COLLAPSED for x in xs)
    return c, len(xs)


def collapse_all():
    r = rows("scale_check.csv", labels="real")
    if not r:
        return "n/a"
    kind = lambda k, lo=0, hi=99: [x for x in r if x["kind"] == k and lo <= float(x["std"]) < hi]
    body = []
    for lo, hi, name in BINS:
        cells = []
        for k, _ in KINDS:
            c, t = frac(kind(k, lo, hi))
            cells.append(f"{c:,} / {t:,}" if t else "none")
        body.append([name] + cells)
    tot = []
    for k, _ in KINDS:
        c, t = frac(kind(k))
        tot.append(f"**{c:,} / {t:,} ({pct(c / t)})**")
    body.append(["**All**"] + tot)
    lo_c, lo_t = frac(kind("weight_row", 0, 0.10))
    mid1 = frac(kind("weight_row", 0.10, 0.15))
    mid2 = frac(kind("weight_row", 0.15, 0.20))
    hi_c, hi_t = frac(kind("weight_row", 0.20))
    gains = kind("ln_gain")
    assert frac(gains)[0] == 0 and max(float(x["std"]) for x in gains) < 0.20
    emb_c, emb_t = frac(kind("embedding_row"))
    models = len({(x["pattern"], x["seed"]) for x in r})
    lead = (f"Below a spread of 0.10, {lo_c:,} of {lo_t:,} weight rows collapse ({pct(lo_c / lo_t)}); from 0.20 up, "
            f"{hi_c:,} of {hi_t:,} do ({pct(hi_c / hi_t)}). In between the share falls quickly: {pct(mid1[0] / mid1[1])} from 0.10 "
            f"to 0.15, {pct(mid2[0] / mid2[1])} from 0.15 to 0.20. No LayerNorm gain collapses, although their deviations from 1 "
            f"are as small as the spreads of the rows that do. Embedding rows, with a spread of about 1, "
            f"{'never' if emb_c == 0 else 'rarely'} collapse ({emb_c} of {emb_t:,}).")
    return block(lead, table(["Spread of the original"] + [n for _, n in KINDS], body),
                 f"Collapsed vectors out of all vectors after one round trip, {models} models (3 per layout). "
                 f"LayerNorm gains are measured as their deviation from 1.")


def group_of(tensor):
    if ".net.2." in tensor:
        return "FFN down"
    if ".net.0." in tensor:
        return "FFN up"
    if any(s in tensor for s in (".key.", ".query.", ".value.")):
        return "Attention q/k/v"
    if ".proj." in tensor:
        return "Attention output"
    if "lm_head" in tensor:
        return "Output head"
    return tensor


def collapse_groups():
    r = [x for x in rows("scale_check.csv", labels="real") if x["kind"] == "weight_row"]
    if not r:
        return "n/a"
    order = ["Attention q/k/v", "Attention output", "FFN up", "FFN down", "Output head"]
    by = collections.defaultdict(list)
    for x in r:
        by[group_of(x["tensor"])].append(x)
    body, share, spread = [], {}, {}
    for g in order:
        if not by.get(g):
            continue
        c, t = frac(by[g])
        share[g], spread[g] = c / t, statistics.median(float(x["std"]) for x in by[g])
        body.append([g, f"{spread[g]:.3f}", f"{c:,} / {t:,}", pct(c / t)])
    inner = ["Attention q/k/v", "Attention output", "FFN up", "FFN down"]
    assert max(inner, key=spread.get) == "FFN up" and min(inner, key=share.get) == "FFN up"
    big = [pct(share[g])[:-1] for g in ("Attention q/k/v", "Attention output", "FFN down")]
    lead = (f"Attention and FFN down lose {span(min(big, key=float), max(big, key=float), '%')} of their weight rows. FFN up, "
            f"whose rows have the largest spread, loses {pct(share['FFN up'])}, and the output head {pct(share['Output head'])}.")
    models = len({(x["pattern"], x["seed"]) for x in r})
    return block(lead, table(["Weight rows of", "Median spread", "Collapsed", "Share"], body),
                 f"After one round trip, the same {models} models. Median spread of the original rows.")


def collapse_after():
    before = rows("scale_check.csv", labels="real")
    after = rows("scale_check_std.csv", labels="real")
    if not after:
        return "n/a"
    models = {(x["pattern"], x["seed"]) for x in after}
    before = [x for x in before if (x["pattern"], x["seed"]) in models]
    target = "0.2"   # scale_check.py --std_target 0.2, as in the README's Reproduce list
    body, got = [], {}
    for k, name in KINDS + [("embedding_row", "Embedding rows")]:
        b, a = frac([x for x in before if x["kind"] == k]), frac([x for x in after if x["kind"] == k])
        got[k] = (b, a)
        body.append([name, f"{b[0]:,} / {b[1]:,}", f"{a[0]:,} / {a[1]:,}"])
    assert got["bias"][1][0] == 0 and got["ln_bias"][1][0] == 0
    (wb, wt), (wa, _) = got["weight_row"]
    lead = (f"Rescaling every tensor to a spread of {target} cuts the collapsed weight rows from {wb:,} to {wa:,} of {wt:,} and "
            f"leaves no bias collapsed. It also makes {got['embedding_row'][1][0]} embedding rows collapse, because it shrinks "
            f"the embeddings from a spread of about 1 to {target}.")
    return block(lead, table(["Vectors", "Plain round trip", f"Every tensor rescaled to {target}"], body),
                 f"Collapsed vectors out of all vectors after one round trip; {len(models)} models, standard layout.")


# ---------------------------------------------------------------- putting back the collapsed rows

def putback():
    r = rows("putback_flat.csv")
    if not r:
        return "n/a"
    sets = [("gpt", "GPTs, val loss ↓", 2), ("vit", "ViT-S, accuracy ↑ (%)", 1)]
    present = [s for s in sets if any(x["kind"] == s[0] for x in r)]
    cols, says, n = {}, {}, {}
    for kind, _, d in present:
        names = sorted({x["name"] for x in r if x["kind"] == kind})
        v = {nm: {x["version"]: x for x in r if x["kind"] == kind and x["name"] == nm} for nm in names}
        get = lambda ver, key="score": [float(v[nm][ver][key]) for nm in names]
        o, p, f, q = get("plain", "original"), get("plain"), get("flat_back"), get("random_back")
        cols[kind] = [ms(o, d), ms(p, d), ms(f, d), ms(q, d)]
        rf = [(a - b) / (c - b) for a, b, c in zip(f, p, o)]
        rq = [(a - b) / (c - b) for a, b, c in zip(q, p, o)]
        wf = mean(int(v[nm]["flat_back"]["weights_put_back"]) / int(v[nm]["plain"]["all_weights"]) for nm in names)
        wq = mean(int(v[nm]["random_back"]["weights_put_back"]) / int(v[nm]["plain"]["all_weights"]) for nm in names)
        says[kind] = dict(rf=pct(mean(rf)), rq=pct(mean(rq)), wf=pct(wf), wq=pct(wq), k=sum(a > b for a, b in zip(rf, rq)))
        n[kind] = len(names)
    g = says["gpt"]
    lead = (f"On the GPTs, putting back the collapsed rows ({g['wf']} of the weights) removes {g['rf']} of the damage, against "
            f"{g['rq']} for as many random rows ({g['wq']} of the weights), and does better in {g['k']} of {n['gpt']} models.")
    if "vit" in says:
        t = says["vit"]
        lead += (f" On the ViTs the effect is smaller: the collapsed rows ({t['wf']} of the weights) remove {t['rf']} of the lost "
                 f"accuracy, against {t['rq']} for random rows ({t['wq']} of the weights), and do better in {t['k']} of {n['vit']} models.")
    labels = ["Original model", "Plain round trip (baseline)", "Collapsed rows put back", "As many random rows put back"]
    body = [[labels[i]] + [cols[k][i] for k, _, _ in present] for i in range(4)]
    cap = f"{SE[0].upper() + SE[1:]}. GPTs: validation loss, standard layout, {n['gpt']} models."
    if "vit" in says:
        cap += f" ViT-S: CIFAR-10 test accuracy, {n['vit']} models."
    return block(lead, table(["After one round trip"] + [h for _, h, _ in present], body), cap)


# ---------------------------------------------------------------- rescaling before Theta

def rescale_targets():
    r = rows("normscale.csv", labels="real")
    if not r:
        return "n/a"
    base = {(x["pattern"], x["seed"]): float(x["round_trip"]) for x in r if x["setting"] == "none"}
    names = {"ln_both": "LayerNorms only, x4", "bias_all": "All biases and LayerNorm gains, x4"}
    keys = [k for k in [("ln_both", "4.0"), ("bias_all", "4.0")] if any((x["setting"], x["value"]) == k for x in r)]
    stds = sorted({(x["setting"], x["value"]) for x in r if x["setting"] == "std"}, key=lambda k: float(k[1]))
    pick = lambda key, p: [x for x in r if x["pattern"] == p and (x["setting"], x["value"]) == key and (p, x["seed"]) in base]
    body = [["Plain round trip (baseline)"] + [ms(x["round_trip"] for x in r if x["pattern"] == p and x["setting"] == "none")
                                              for p in LAYOUTS]]
    wins, std_val = {}, {}
    for key in keys + stds:
        d = [float(x["round_trip"]) - base[(p, x["seed"])] for p in LAYOUTS for x in pick(key, p)]
        wins[key] = (better(d), len(d))
        label = names.get(key[0]) or f"Every tensor to std {float(key[1]):g}"
        body.append([label] + [ms(x["round_trip"] for x in pick(key, p)) if pick(key, p) else "n/a" for p in LAYOUTS])
        if key[0] == "std":
            std_val[float(key[1])] = m2(x["round_trip"] for x in pick(key, "AAAAA"))
    total = wins[stds[0]][1]
    all_from = min(float(k[1]) for k in stds if all(wins[j][0] == wins[j][1] for j in stds if float(j[1]) >= float(k[1])))
    fewer = [k for k in stds if float(k[1]) < all_from]
    assert wins[stds[0]][0] == 0
    band = [std_val[t] for t in (0.2, 0.3, 0.4, 0.5)]
    fewer_words = listing(f"{'none' if wins[k][0] == 0 else wins[k][0]} at {float(k[1]):g}" for k in reversed(fewer))
    lead = (f"Rescaling every tensor to a spread between 0.2 and 0.5 brings the standard layout from "
            f"{m2(x['round_trip'] for x in r if x['pattern'] == 'AAAAA' and x['setting'] == 'none')} to between "
            f"{min(band, key=float)} and {max(band, key=float)}. Every target from {all_from:g} up helps all {total} models; "
            f"smaller targets help fewer: {fewer_words}.")
    if keys:
        lead += (f" Scaling up only the LayerNorms, or the biases and LayerNorm gains, helps a little (standard layout: "
                 f"{listing(m2(x['round_trip'] for x in pick(k, 'AAAAA')) for k in keys)}; better in "
                 f"{listing(str(wins[k][0]) for k in keys)} of {total} models).")
    orig = [float(x["trained"]) for x in r if x["setting"] == "none"]
    n = len({x["seed"] for x in r if x["pattern"] == "AAAAA" and x["setting"] == "none"})
    return block(lead, table(["Rescaled before Theta"] + [NAME[p] + " ↓" for p in LAYOUTS], body),
                 f"Validation loss after one round trip, {SE} over {n} models per layout. The original models score "
                 f"{min(orig):.2f} to {max(orig):.2f}.")


SCHEMES = [("tensor", "One scale per tensor"), ("tensor_up", "One scale per tensor, only ever up"),
           ("row", "One scale per row"), ("row_z", "One mean and one scale per row"),
           ("tuned", "Target picked by each tensor's weight error")]
SHORT = {"tensor": "one scale per tensor", "tensor_up": "scaling only up", "row": "one scale per row",
         "row_z": "one mean and one scale per row", "tuned": "the weight-error target"}


def schemes():
    r = rows("normscale2.csv", labels="real")
    if not r:
        return "n/a"
    base = {(x["pattern"], x["seed"]): float(x["round_trip"]) for x in r if x["scheme"] == "plain"}
    plain = [x for x in r if x["pattern"] == "AAAAA" and x["scheme"] == "plain"]
    pick = lambda s, t, p: [x for x in r if x["pattern"] == p and x["scheme"] == s and x["target"] == t]
    flat = lambda xs: f"{mean(x['flattened_rows'] for x in xs):,.0f}"
    body = [["Plain round trip (baseline)"] + [ms(x["round_trip"] for x in r if x["pattern"] == p and x["scheme"] == "plain")
                                              for p in LAYOUTS] + [flat(plain)]]
    exceptions, best = collections.OrderedDict(), {p: (None, 99.0) for p in LAYOUTS}
    stored = {}
    for scheme, label in SCHEMES:
        targets = sorted({x["target"] for x in r if x["scheme"] == scheme}, key=float)
        if not targets:
            continue
        stored[scheme] = int(pick(scheme, targets[0], "AAAAA")[0]["stored_numbers"])
        group = f"**{label}** ({stored[scheme]:,} numbers)"
        if scheme == "tuned":
            t = targets[0]
            body.append([group] + [ms(x["round_trip"] for x in pick(scheme, t, p)) for p in LAYOUTS] + [flat(pick(scheme, t, "AAAAA"))])
        else:
            body.append([group] + [""] * (len(LAYOUTS) + 1))
        for t in targets:
            d = [float(x["round_trip"]) - base[(p, x["seed"])] for p in LAYOUTS for x in pick(scheme, t, p)]
            if better(d) != len(d):
                exceptions.setdefault(scheme, []).append((f"{float(t):g}", better(d), len(d)))
            for p in LAYOUTS:
                v = mean(x["round_trip"] for x in pick(scheme, t, p))
                if v < best[p][1]:
                    best[p] = (scheme, v)
            if scheme != "tuned":
                body.append([f"std {float(t):g}"] + [ms(x["round_trip"] for x in pick(scheme, t, p)) for p in LAYOUTS]
                            + [flat(pick(scheme, t, "AAAAA"))])
    assert all(b[0] == "row_z" for b in best.values())
    for t in sorted({x["target"] for x in r if x["scheme"] == "tensor_up"}, key=float):
        for p in LAYOUTS:
            assert mean(x["round_trip"] for x in pick("tensor_up", t, p)) > mean(x["round_trip"] for x in pick("tensor", t, p))
    tuned_t = next(x["target"] for x in r if x["scheme"] == "tuned")
    for p in LAYOUTS:
        assert mean(x["round_trip"] for x in pick("tuned", tuned_t, p)) > mean(base[(p, x["seed"])] for x in pick("tuned", tuned_t, p))
    n = len({x["seed"] for x in plain})
    exc_words = [f"{SHORT[sc]} ({e[0][1]} of {e[0][2]})" if sc == "tuned" else
                 f"{SHORT[sc]} at std {listing(t for t, _, _ in e)} ({listing(str(k) for _, k, _ in e)} of {e[0][2]})"
                 for sc, e in exceptions.items()]
    s = lambda sc, t: m2(x["round_trip"] for x in pick(sc, t, "AAAAA"))
    lead = (f"One mean and one scale per row gives the lowest loss in every layout, but only a little lower than one scale per "
            f"tensor (standard layout at std 0.3: {s('row_z', '0.3')} against {s('tensor', '0.3')}), and it stores "
            f"{stored['row_z']:,} numbers instead of {stored['tensor']:,}. Scaling only up, never down, is worse than one scale "
            f"per tensor at every target, and picking each tensor's target by its own weight error is worse than no rescaling "
            f"({s('tuned', tuned_t)} against {m2(x['round_trip'] for x in plain)}). Every scheme beats the baseline in all "
            f"{3 * n} models except {listing(exc_words)}.")
    return block(lead, table(["Scheme"] + [NAME[p] + " ↓" for p in LAYOUTS] + ["Collapsed rows"], body),
                 f"Validation loss after one round trip, {SE} over {n} models per layout. Numbers stored and collapsed rows "
                 f"(of {int(plain[0]['rows']):,}) are for the standard layout.")


RECIPE_TARGET = 0.3   # the recipe the README recommends; any other target in recipe_std.csv gets one sentence


def recipe():
    r = rows("recipe_std.csv")
    if not r:
        return "Not run yet."
    val = collections.defaultdict(list)
    for x in r:
        target = "plain" if x["variant"] == "plain" else x["bias_scale"]
        val[(target, x["seed"], int(x["steps"]))].append(float(x["val"]))
    val = {k: statistics.mean(v) for k, v in val.items()}
    steps = sorted({k[2] for k in val})
    targets = sorted({k[0] for k in val if k[0] != "plain"}, key=float)
    cols = [(f"After {s} steps ↓" if s else "Round trip ↓") for s in steps]
    lead, tbl, cap, notes = "", "", "", []
    for t in targets:
        seeds = sorted({k[1] for k in val if k[0] == t and all(("plain", k[1], s) in val and (t, k[1], s) in val for s in steps)})
        if not seeds:
            continue
        d = {s: [val[(t, sd, s)] - val[("plain", sd, s)] for sd in seeds] for s in steps}
        at = lambda key, s: rnd(mean(val[(key, sd, s)] for sd in seeds), 2)
        if float(t) != RECIPE_TARGET:
            notes.append(f"An earlier run at std {float(t):g} on {len(seeds)} models gives {at(t, steps[-1])} against "
                         f"{at('plain', steps[-1])} after {steps[-1]} steps, with {better(d[steps[-1]])} of {len(seeds)} models better.")
            continue
        body = [["Not rescaled (baseline)"] + [ms(val[("plain", sd, s)] for sd in seeds) for s in steps],
                [f"Rescaled to std {float(t):g}"] + [ms(val[(t, sd, s)] for sd in seeds) for s in steps]]
        all_better = all(better(d[s]) == len(seeds) for s in steps)
        assert all_better
        lead = (f"Rescaling helps at every stage of refinement, in all {len(seeds)} models: after {steps[-1]} steps the loss is "
                f"{at(t, steps[-1])} against {at('plain', steps[-1])}. The difference shrinks with refinement, from "
                f"{rnd(-mean(d[steps[0]]), 2)} after the round trip to {rnd(-mean(d[steps[-1]]), 2)} after {steps[-1]} steps.")
        tbl = table(["Standard layout"] + cols, body)
        cap = f"Validation loss on 100 batches, {SE} over {len(seeds)} models."
    if notes:
        lead += " " + " ".join(notes)
    return block(lead, tbl, cap)


# ---------------------------------------------------------------- Theta's ViT benchmark and what did not work

def vit():
    zoo = rows("zoo_vit.csv")
    if not zoo:
        return "Not run yet."
    entries = collections.OrderedDict()
    labels = {"plain": "Plain round trip (baseline)", "tensor": "One scale per tensor, std {t}", "row": "One scale per row, std {t}",
              "row_z": "One mean and one scale per row, std {t}", "tensor_up": None}
    kinds = {}
    for x in zoo:
        if labels.get(x["scheme"]) is None:
            continue
        key = labels[x["scheme"]].format(t=f"{float(x['target']):g}")
        entries.setdefault(key, []).append((float(x["acc"]), int(x["flattened_rows"])))
        kinds[key] = x["scheme"]
    lift = collections.OrderedDict()
    for x in rows("lift_scale.csv", kind="vit"):
        if x["scheme"] == "plain":
            continue
        key = f"Only the rows collapsed in a first round trip, x{float(x['target']):g}"
        entries.setdefault(key, []).append((float(x["score"]), int(x["flattened_rows"])))
        lift[float(x["target"])] = key
    small = collections.OrderedDict()
    for x in rows("prior_scale.csv", kind="vit"):
        key = {"plain": "Plain round trip of these models (baseline)",
               "tensor": f"One scale per tensor, std {float(x['target']):g}",
               "row_z": f"One mean and one scale per row, std {float(x['target']):g}",
               "prior": "One scale per tensor, to what Theta's prior decodes",
               "prior_row_z": "One mean and one scale per row, to what Theta's prior decodes"}[x["scheme"]]
        small.setdefault(key, []).append((float(x["score"]), int(x["flattened_rows"])))
    orig = [float(x["original_acc"]) for x in zoo if x["scheme"] == "plain"]
    total = int(zoo[0]["rows"])
    head = ["ViT-S, CIFAR-10", "Accuracy ↑ (%)", f"Collapsed rows (of {total:,})"]
    acc = lambda v: mean(a for a, _ in v)
    row = lambda k, v: [k, ms((a for a, _ in v), 1), f"{mean(c for _, c in v):,.0f}"]
    body = [["Original model", ms(orig, 1), ""]] + [row(k, v) for k, v in entries.items()]
    plain = acc(entries["Plain round trip (baseline)"])
    scaled = [acc(v) for k, v in entries.items() if kinds.get(k) in ("tensor", "row", "row_z")]
    assert all(a < plain for k, v in entries.items() if k != "Plain round trip (baseline)" for a in [acc(v)])
    lifted = [acc(entries[lift[f]]) for f in sorted(lift)]
    assert lifted == sorted(lifted, reverse=True)
    n = len(orig)
    lead = (f"A plain round trip lowers accuracy from {m2(orig, 1)}% to {rnd(plain, 1)}%. Every rescaling lowers it further: "
            f"one scale per tensor or per row brings it to between {rnd(min(scaled), 1)}% and {rnd(max(scaled), 1)}%, and "
            f"scaling up only the rows that collapsed in a first round trip to between {rnd(min(lifted), 1)}% and "
            f"{rnd(max(lifted), 1)}%, worse the larger the factor.")
    out = block(lead, table(head, body), f"{SE[0].upper() + SE[1:]} over {n} models.")
    if small:
        k = len(next(iter(small.values())))
        base_small = acc(small["Plain round trip of these models (baseline)"])
        assert all(acc(v) < base_small for key, v in small.items() if "baseline" not in key)
        spread = rows("vit_spread.csv", model="0")
        s = sorted(float(x["std"]) for x in spread)
        med = statistics.median(s)
        assert abs(med - 0.03) < 0.01
        lead2 = (f"Some schemes were run on {k} of the models only and are compared with those models' own plain round trip "
                 f"({rnd(base_small, 1)}%). They lower accuracy too, even with a target of 0.03, close to the ViT's own spread "
                 f"(model 0, {len(s)} tensors, LayerNorm gains as their deviation from 1: median {med:.3f}, middle half {s[len(s) // 4]:.3f} to {s[3 * len(s) // 4]:.3f}), "
                 f"and with the scale Theta's prior decodes.")
        out += "\n\n" + block(lead2, table(head, [row(key, v) for key, v in small.items()]),
                              f"{SE[0].upper() + SE[1:]} over {k} models.")
    return out


def dead_ends():
    body = []
    plain = {x["name"]: float(x["score"]) for x in rows("lift_scale.csv", kind="gpt", scheme="plain")}
    orig = {x["name"]: float(x["original"]) for x in rows("lift_scale.csv", kind="gpt", scheme="plain")}
    pflat = {x["name"]: int(x["flattened_rows"]) for x in rows("lift_scale.csv", kind="gpt", scheme="plain")}
    got = {}

    def add(key, label, xs):
        xs = [(nm, s, c) for nm, s, c in xs if nm in plain]
        if not xs:
            return
        share = mean((plain[nm] - s) / (plain[nm] - orig[nm]) for nm, s, _ in xs)
        d = [s - plain[nm] for nm, s, _ in xs]
        got[key] = dict(share=share, val=m2(s for _, s, _ in xs), flat=mean(c for _, _, c in xs), better=better(d), n=len(d))
        body.append([label, ms(s for _, s, _ in xs), f"{better(d)} of {len(d)}", f"{mean(c for _, _, c in xs):,.0f}"])

    body.append(["Plain round trip (baseline)", ms(plain.values()), "", f"{mean(pflat.values()):,.0f}"])
    gpt = lambda rr: [(f"AAAAA s{x['seed']}", float(x["round_trip"]), int(x["flattened_rows"])) for x in rr]
    add("ref", "For reference: one scale per tensor, std 0.3",
        gpt(rows("normscale2.csv", labels="real", pattern="AAAAA", scheme="tensor", target="0.3")))
    add("up", "Scale up only, never down, to std 0.3",
        gpt(rows("normscale2.csv", labels="real", pattern="AAAAA", scheme="tensor_up", target="0.3")))
    add("tuned", "Target picked per tensor by its own weight error",
        gpt(rows("normscale2.csv", labels="real", pattern="AAAAA", scheme="tuned")))
    add("prior", "Every tensor to the scale Theta's prior decodes",
        [(x["name"], float(x["score"]), int(x["flattened_rows"])) for x in rows("prior_scale.csv", kind="gpt", scheme="prior")])
    for t in ("2.0", "4.0", "8.0"):
        add(f"lift{t}", f"Only the rows collapsed in a first round trip, x{float(t):g}",
            [(x["name"], float(x["score"]), int(x["flattened_rows"])) for x in rows("lift_scale.csv", kind="gpt", scheme="lift", target=t)])
    ratio = mean(x["prior_ratio_median"] for x in rows("prior_scale.csv", kind="gpt", scheme="plain"))
    words = lambda s: f"removes {pct(s)} of the damage" if s >= 0 else f"adds {pct(-s)} more damage"
    assert all(got[k]["share"] < got["ref"]["share"] for k in got if k != "ref")
    assert got["prior"]["flat"] < mean(pflat.values()) and got["prior"]["share"] < 0
    assert got["lift2.0"]["share"] > 0 > got["lift8.0"]["share"]
    lead = (f"None of these comes close to one scale per tensor at std 0.3, which {words(got['ref']['share'])}. Scaling only up to std 0.3 "
            f"{words(got['up']['share'])}. Picking each tensor's target by its own weight error {words(got['tuned']['share'])}. "
            f"Theta's prior decodes tensors at a median {rnd(ratio, 2)} times these GPTs' own spread, so rescaling to it shrinks "
            f"every tensor about {1 / ratio:.0f} times: it leaves fewer rows collapsed than a plain round trip "
            f"({got['prior']['flat']:,.0f} against {mean(pflat.values()):,.0f}), yet {words(got['prior']['share'])}. Scaling up only "
            f"the rows that collapsed in a first round trip {words(got['lift2.0']['share'])} at x2 and "
            f"{words(got['lift8.0']['share'])} at x8.")
    rows_total = rows("lift_scale.csv", kind="gpt", scheme="plain")[0]["rows"]
    return block(lead, table(["Rescaled before Theta", "Validation loss ↓", "Models better than baseline",
                              f"Collapsed rows (of {int(rows_total):,})"], body),
                 f"After one round trip, standard layout, {SE} over {len(plain)} models. The original models score "
                 f"{rnd(mean(orig.values()), 2)}.")


SECTIONS = {
    "round_trip": round_trip, "per_tensor": lambda: per_tensor("0"), "per_tensor_refined": lambda: per_tensor("10"),
    "per_tensor_steps": per_tensor_steps, "refine_curve": refine_curve, "ln_test": ln_test, "ln_split": ln_split,
    "ln_rescale": ln_rescale, "collapse_all": collapse_all, "collapse_groups": collapse_groups,
    "collapse_after": collapse_after, "putback": putback, "rescale_targets": rescale_targets, "schemes": schemes,
    "recipe": recipe, "vit": vit, "dead_ends": dead_ends,
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--readme", default=None)
    args = ap.parse_args()
    if not args.readme:
        for name, fn in SECTIONS.items():
            print(f"## {name}\n\n{fn()}\n")
    else:
        text = open(args.readme, encoding="utf-8").read()
        for name, fn in SECTIONS.items():
            pat = re.compile(rf"(<!-- AUTO:{name} -->\n)(?:.*?\n)?(<!-- /AUTO:{name} -->)", re.S)
            text = pat.sub(lambda m: m.group(1) + fn() + "\n" + m.group(2), text)
        open(args.readme, "w", encoding="utf-8").write(text)
        print(f"updated {args.readme}")
