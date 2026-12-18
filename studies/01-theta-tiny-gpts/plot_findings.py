"""Draws the figures in the Study 1 README from the files in exp/.

    python plot_findings.py      # writes exp/fig_*.png

fig_collapse.png        share of vectors rebuilt collapsed, by the spread of the original (scale_check.csv)
fig_putback.png         damage removed by putting back the collapsed rows vs random rows (putback_flat.csv)
fig_rescale.png         damage removed by rescaling every tensor before Theta, by target spread (normscale.csv)
fig_damage_share.png    share of weights vs share of damage per weight group (theta_tensors.csv)
fig_refine_groups.png   damage per weight group after 0, 10 and 100 refinement steps (theta_tensors.csv)
"""
import argparse
import csv
import math
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--exp", default="exp")
args = ap.parse_args()
EXP = args.exp
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SEQ = ["#84b9f3", "#257de0", "#0e3d7e"]
LAYOUTS = [("AAAAA", "Standard"), ("ASASASA", "Attention-heavy"), ("AMAMAM", "FFN-heavy")]
plt.rcParams.update({"font.size": 10, "text.color": TXT, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.edgecolor": GRID, "axes.titlesize": 12, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "figure.facecolor": "white", "axes.facecolor": "white"})


def read(name, **match):
    path = os.path.join(EXP, name)
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if all(r.get(k) == v for k, v in match.items())]


def se2(xs):
    return 2 * st.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0


def clean(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def titled(ax, title, subtitle):
    ax.set_title(title, pad=24)
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, color=TXT2, fontsize=9)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(EXP, name), dpi=200, bbox_inches="tight", pad_inches=0.2)   # keeps long titles inside the image
    plt.close(fig)
    print("wrote", name)


# 1. collapse by spread
sc = read("scale_check.csv", labels="real")
if sc:
    def binned(kinds, edges, min_n):
        xs, ys = [], []
        for lo, hi in zip(edges, edges[1:]):
            b = [float(r["slope"]) for r in sc if r["kind"] in kinds and lo <= float(r["std"]) < hi]
            if len(b) >= min_n:
                xs.append((lo + hi) / 2)
                ys.append(100 * sum(s < 0.5 for s in b) / len(b))
        return xs, ys

    fine = [0.03 + 0.02 * i for i in range(15)]
    coarse = [0.05, 0.10, 0.15, 0.20, 0.30]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    clean(ax)
    series = [(("weight_row",), fine, 20, BLUE, "Weight-matrix rows"),
              (("bias", "ln_bias"), coarse, 5, ORANGE, "Biases (linear layers and LayerNorms)"),
              (("ln_gain",), coarse, 5, AQUA, "LayerNorm gains (deviation from 1)")]
    for kinds, edges, n, color, label in series:
        xs, ys = binned(kinds, edges, n)
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=5, markeredgecolor="white", label=label, zorder=3)
    ax.set_xlabel("Spread of the original vector (standard deviation)")
    ax.set_ylabel("Rebuilt collapsed (%)")
    ax.set_ylim(-4, 104)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    models = len({(r["pattern"], r["seed"]) for r in sc})
    titled(ax, "Theta collapses vectors whose values are all near zero",
           f"{models} tiny GPTs, one Theta-200M round trip. Collapsed: the rebuilt vector keeps less than half of the original")
    save(fig, "fig_collapse.png")

# 2. put back the collapsed rows vs random rows
pb = read("putback_flat.csv")
if pb:
    cats, flat, rand, fe, re_ = [], [], [], [], []
    for kind, label in (("gpt", "Tiny GPTs"), ("vit", "ViT-S, CIFAR-10\n(Theta's benchmark)")):
        names = sorted({r["name"] for r in pb if r["kind"] == kind})
        f, q = [], []
        for n in names:
            v = {r["version"]: r for r in pb if r["kind"] == kind and r["name"] == n}
            o, p = float(v["plain"]["original"]), float(v["plain"]["score"])
            f.append(100 * (float(v["flat_back"]["score"]) - p) / (o - p))
            q.append(100 * (float(v["random_back"]["score"]) - p) / (o - p))
        cats.append(f"{label}\n{len(names)} models")
        flat.append(st.mean(f)); rand.append(st.mean(q)); fe.append(se2(f)); re_.append(se2(q))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    clean(ax, "x")
    h = 0.34
    y = list(range(len(cats)))
    ax.barh([i - h / 2 - 0.02 for i in y], flat, height=h, color=BLUE, xerr=fe, ecolor=TXT2, capsize=3,
            error_kw={"linewidth": 1}, label="Collapsed rows put back exactly")
    ax.barh([i + h / 2 + 0.02 for i in y], rand, height=h, color=ORANGE, xerr=re_, ecolor=TXT2, capsize=3,
            error_kw={"linewidth": 1}, label="Same number of random rows put back")
    for i in y:
        ax.text(flat[i] + fe[i] + 1, i - h / 2 - 0.02, f"{flat[i]:.0f}%", va="center", fontsize=9, color=TXT)
        ax.text(rand[i] + re_[i] + 1, i + h / 2 + 0.02, f"{rand[i]:.0f}%", va="center", fontsize=9, color=TXT)
    ax.set_yticks(y); ax.set_yticklabels(cats); ax.invert_yaxis()
    ax.set_xlim(0, 65)
    ax.set_xlabel("Round-trip damage removed (%)")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    titled(ax, "Collapse is half of the GPT damage, a quarter of the ViT damage",
           "After one round trip, rows put back to their original values. Error bars: 2 standard errors")
    save(fig, "fig_putback.png")

# 3. rescaling target sweep
ns = read("normscale.csv", labels="real")
if ns:
    base = {(r["pattern"], r["seed"]): float(r["round_trip"]) for r in ns if r["setting"] == "none"}
    trained = {(r["pattern"], r["seed"]): float(r["trained"]) for r in ns}

    def removed(rr):
        return [100 * (base[(r["pattern"], r["seed"])] - float(r["round_trip"])) /
                (base[(r["pattern"], r["seed"])] - trained[(r["pattern"], r["seed"])]) for r in rr]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    clean(ax)
    ax.axhline(0, color=TXT2, linewidth=1)
    targets = sorted({float(r["value"]) for r in ns if r["setting"] == "std"})
    for (p, label), color in zip(LAYOUTS, (BLUE, ORANGE, AQUA)):
        ys = [st.mean(removed([r for r in ns if r["pattern"] == p and r["setting"] == "std" and float(r["value"]) == t]))
              for t in targets]
        ax.plot(targets, ys, color=color, linewidth=2, marker="o", markersize=5, markeredgecolor="white", label=label, zorder=3)
    ln = st.mean(removed([r for r in ns if r["setting"] == "ln_both"]))
    ax.axhline(ln, color=TXT2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(targets[0], ln + 3, f"LayerNorms only, x4: {ln:.0f}%", color=TXT2, fontsize=9, va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(targets); ax.set_xticklabels([f"{t:g}" for t in targets])
    ax.minorticks_off()
    ax.set_xlabel("Standard deviation every tensor is rescaled to before Theta (log scale)")
    ax.set_ylabel("Round-trip damage removed (%)")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    titled(ax, "One stored number per tensor removes up to half the damage",
           "Tiny GPTs, 10 models per layout. Below 0 the rescaling makes the round trip worse")
    save(fig, "fig_rescale.png")

# 4 and 5 from theta_tensors.csv, standard layout
tt = read("theta_tensors.csv", pattern="AAAAA", labels="real", theta="weightspacelabs/theta-200M")
ORDER = ["FFN down (net.2)", "attention q/k/v", "attention output", "FFN up (net.0)", "LayerNorms",
         "output head", "token embedding", "position embedding"]
LABEL = {"FFN down (net.2)": "FFN down", "FFN up (net.0)": "FFN up", "attention q/k/v": "Attention q/k/v",
         "attention output": "Attention output", "LayerNorms": "LayerNorms", "output head": "Output head",
         "token embedding": "Token embedding", "position embedding": "Position embedding"}
r0 = [r for r in tt if r["steps"] == "0"]
if r0:
    total_w = {}
    for r in r0:
        total_w[r["seed"]] = total_w.get(r["seed"], 0) + int(r["weights"])
    wshare, dshare = [], []
    for g in ORDER:
        rr = [r for r in r0 if r["group"] == g]
        wshare.append(100 * st.mean(int(r["weights"]) / total_w[r["seed"]] for r in rr))
        dshare.append(100 * st.mean((float(r["val_all_theta"]) - float(r["val_fix_this"])) /
                                    (float(r["val_all_theta"]) - float(r["val_before"])) for r in rr))
    fig, ax = plt.subplots(figsize=(7, 4.4))
    clean(ax, "x")
    ypos = list(range(len(ORDER)))
    h = 0.36
    ax.barh([y - h / 2 - 0.02 for y in ypos], wshare, height=h, color=BLUE, label="Share of weights")
    ax.barh([y + h / 2 + 0.02 for y in ypos], dshare, height=h, color=ORANGE,
            label="Share of round-trip damage removed\nby keeping this group exact")
    for y, w, d in zip(ypos, wshare, dshare):
        ax.text(w + 0.5, y - h / 2 - 0.02, f"{w:.2f}%" if w < 1 else f"{w:.0f}%", va="center", fontsize=8, color=TXT2)
        ax.text(d + 0.5, y + h / 2 + 0.02, f"{d:.0f}%", va="center", fontsize=8, color=TXT2)
    ax.set_yticks(ypos); ax.set_yticklabels([LABEL[g] for g in ORDER]); ax.invert_yaxis()
    ax.set_xlabel("Percent")
    i = ORDER.index("LayerNorms")
    titled(ax, f"LayerNorms: {wshare[i]:.2f}% of the weights, {dshare[i]:.0f}% of the damage",
           f"Standard layout, mean of {len({r['seed'] for r in r0})} models")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    save(fig, "fig_damage_share.png")

steps = ["0", "10", "100"]
if all(any(r["steps"] == s for r in tt) for s in steps):
    fig, ax = plt.subplots(figsize=(7, 4.4))
    clean(ax, "x")
    ypos = list(range(len(ORDER)))
    h = 0.26
    for i, (s, nm) in enumerate(zip(steps, ["Round trip", "10 refinement steps", "100 refinement steps"])):
        vals = [st.mean(float(r["val_only_this"]) - float(r["val_before"]) for r in tt if r["steps"] == s and r["group"] == g)
                for g in ORDER]
        ax.barh([y + (i - 1) * (h + 0.02) for y in ypos], vals, height=h, color=SEQ[i], label=nm)
    ax.set_yticks(ypos); ax.set_yticklabels([LABEL[g] for g in ORDER]); ax.invert_yaxis()
    ax.set_xlabel("Val loss increase when only this group goes through Theta")
    titled(ax, "Refinement repairs weight groups at different speeds",
           f"Standard layout, mean of {len({r['seed'] for r in tt if r['steps'] == '100'})} models")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    save(fig, "fig_refine_groups.png")
else:
    print("fig_refine_groups.png skipped: the 100-step run is not in theta_tensors.csv yet")
