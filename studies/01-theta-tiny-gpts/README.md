# Study 1: Theta on tiny GPTs

Part of [nets-from-nets](../../). Why a pretrained weight autoencoder loses half of what small language models learned, and how much of that can be prevented without retraining it.

## Summary

[Theta](https://github.com/weightspacelabs/theta) is an autoencoder for neural network weights, trained by WeightSpace Labs on 50,000 Hugging Face models. It encodes a network into a latent representation and decodes it back. This study measures what one encode-decode round trip of Theta-200M does to 30 small GPT language models (1.1M parameters), finds the main cause of the damage, and tests ways to prevent it.

One round trip loses about half of what training gained. The main cause is that Theta rebuilds vectors whose values are all close to zero as nearly zero: weight rows with a standard deviation below 0.1 almost always collapse, and rows above 0.2 almost never do. Putting back exactly the collapsed rows (12% of the weights) removes 53% of the damage; the same number of random rows removes 10%. Rescaling every tensor before encoding and undoing it after decoding, one stored number per tensor, removes 39 to 51% of the damage, depending on the layout, helps all 30 models, and the gain survives latent refinement. The result does not carry over to Theta's own ViT-S CIFAR-10 benchmark: there, collapse accounts for about a quarter of the damage, and every rescaling tried lowers accuracy.

## Key results

**1. One round trip loses about half of what training gained.** Validation loss rises from about 1.64 to between 3.8 and 4.2, which is 47 to 56% of the gap between an untrained model and the trained one, depending on the layout. [Details](#1-round-trip)

**2. Theta collapses vectors whose values are all close to zero.** Of the weight rows with a standard deviation below 0.10, 99% come back as nearly zero; above 0.20, 0.1% do. About 11% of all weight rows collapse: about 18% of the rows in attention and in the second feed-forward layer (FFN down), 4% in the first (FFN up). LayerNorm gains vary about as little as the collapsing rows but sit around 1, and none of them collapse: what matters is how close the values are to zero. [Details](#4-collapse-of-near-zero-vectors)

![Share of vectors rebuilt collapsed, by the spread of the original](exp/fig_collapse.png)

**3. Collapse causes about half of the damage.** After a round trip, putting back the original values of exactly the collapsed rows (12% of the weights) brings validation loss from 3.86 to 2.67, removing 53% of the damage. Putting back the same number of randomly chosen rows brings it to 3.63, removing 10%. The collapsed rows did better in 10 of 10 models. [Details](#5-putting-back-the-collapsed-rows)

![Damage removed by putting back collapsed rows vs random rows](exp/fig_putback.png)

**4. Rescaling every tensor before Theta removes 39 to 51% of the damage, depending on the layout.** Each tensor of the copy Theta sees is multiplied by one number so that its standard deviation becomes 0.3, and divided by the same number after decoding. This stores one number per tensor (116 for the standard layout). In the standard layout the round-trip validation loss falls from 3.86 to 2.83, and every one of the 30 models improved. Targets from 0.2 to 0.5 work about equally well; much smaller targets make the round trip worse. One mean and one scale per row lowers the loss a little more (2.76 in the standard layout) but stores about 120 times as many numbers. The implementation is [`theta_rescale.py`](theta_rescale.py); see [Usage](#usage). [Details](#6-rescaling-before-theta)

![Damage removed by rescaling every tensor, by target standard deviation](exp/fig_rescale.png)

**5. The gain survives latent refinement.** Refinement adjusts the latents so that the decoded weights match the originals more closely. Starting refinement from the rescaled copy, validation loss after 100 steps is 2.11, against 2.83 without rescaling (10 models, all better). The difference shrinks with refinement, from 1.03 after the round trip to 0.71 after 100 steps. [Details](#7-rescaling-and-refinement)

**6. The fix does not carry over to Theta's ViT benchmark.** On five ViT-S models from Theta's own CIFAR-10 evaluation set, a plain round trip lowers test accuracy from 85.3% to 34.7% (Theta's README reports 85.1% to 39.2%). Collapse is part of the damage there too, but a smaller part: putting back the collapsed rows raises accuracy to 47.1%, against 41.7% for as many random rows (24% and 14% of the lost accuracy). Every rescaling tried lowers accuracy further; the per-tensor and per-row schemes bring it down to 13 to 17%, even when the target is close to the ViT's own typical spread. Why rescaling hurts the ViT is not known. [Details](#9-thetas-vit-benchmark)

The status, evidence and limits of each claim are in [FINDINGS.md](FINDINGS.md), together with the predictions written before each run.

## Setup

**Models.** Small GPT language models: 128-dimensional embeddings, learned position embeddings, LayerNorm before each sublayer, 4 attention heads, feed-forward blocks of two layers (128 to 512 to 128, ReLU), context of 128 tokens, about 1.13M parameters.

**Layouts.** Each model is a stack of blocks of three kinds: **A**, the standard transformer block (attention, then a feed-forward block); **S**, attention only; **M**, feed-forward only. Three layouts with the same parameter count change only the ratio of attention to feed-forward layers:

| Layout | Blocks | Attention layers | Feed-forward layers |
| --- | --- | --- | --- |
| Standard | AAAAA | 5 | 5 |
| Attention-heavy | ASASASA | 7 | 4 |
| FFN-heavy | AMAMAM | 3 | 6 |

Each layout is trained with 10 random seeds, giving 30 models.

**Training.** [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) V2 (the 22 MB GPT-4 validation file), split 90/10 into training and validation; a 500-token BPE tokenizer; AdamW, learning rate 0.003, batches of 32 × 128 tokens, 5,000 steps. Code: [`train_gpt.py`](train_gpt.py).

**Theta.** Theta-200M ([`weightspacelabs/theta-200M`](https://huggingface.co/weightspacelabs/theta-200M)). Theta reshapes each tensor into rows, cuts the rows into tokens of 256 numbers, and compresses each token to 128 numbers. It also reads a label for each layer, a text such as the layer's name and shape embedded with Qwen3-Embedding-8B, which tells it what kind of layer it is reading. The labels for these models were made with [`make_lape.py`](make_lape.py) and are in [`lape/`](lape/).

**ViT benchmark.** Five ViT-S models (21.3M parameters, 32 × 32 inputs, 4 × 4 patches) from Theta's evaluation set [`weightspacelabs/eval-zoo-vit-cifar10`](https://huggingface.co/datasets/weightspacelabs/eval-zoo-vit-cifar10), models 0 to 4 at epoch 100, scored on the 10,000 CIFAR-10 test images. Theta's own labels are used for these. Download: [`zoo_prep.py`](zoo_prep.py).

**Terms.**

- *Round trip*: encode with Theta, then decode, with no other change.
- *Refinement*: gradient steps on the latents so that the decoded weights match the original weights. It uses no training data.
- *Damage*: the increase in validation loss caused by the round trip (for the ViT: the accuracy lost).
- *Share of training lost*: damage divided by (6.21 minus the trained validation loss), where 6.21 = ln 500 is the loss of an untrained model that guesses uniformly over the 500 tokens. 100% means everything training gained is gone.
- *Spread*: the standard deviation of a vector's values. For LayerNorm gains, of their deviation from 1.
- *Collapsed*: the rebuilt vector keeps less than half of the original one, measured as the slope (original · rebuilt) / (original · original) being below 0.5. A slope of 1 means kept, 0 means rebuilt as zero. Scripts and CSV columns call this *flattened*.
- *Rescaling*: only the copy of the model that Theta sees is changed. Each tensor is multiplied by one number before encoding and divided by it after decoding; LayerNorm gains are scaled around 1.
- *Baseline*: what a variant is compared with, usually the plain round trip of the same models. Tables show the measured value of every variant, with the baseline as a row; ↓ marks columns where lower is better, ↑ where higher is better.
- Numbers are averages over the models listed, ± two standard errors (roughly a 95% confidence range).

All Theta runs used one RTX 3060 Laptop GPU (6 GB).

## Results

Each table below, with the sentence above it and the caption under it, is generated from the files in `exp/` by [`summarize.py`](summarize.py).

### 1. Round trip

[`theta_zoo.py`](theta_zoo.py) sends each model through Theta once, then refines the latents.

<!-- AUTO:round_trip -->
One round trip raises validation loss from about 1.64 to between 3.78 and 4.20, depending on the layout. That undoes 47% to 56% of what training gained. Refinement wins part of it back: after 100 steps the standard layout is at 2.83, and 26% of training is still lost.

| Validation loss | Standard ↓ | Attention-heavy ↓ | FFN-heavy ↓ |
| --- | --- | --- | --- |
| Original (baseline) | 1.64 | 1.64 | 1.65 |
| After the round trip | 3.86 ± 0.08 | 3.78 ± 0.09 | 4.20 ± 0.13 |
| After 10 refinement steps | 3.44 ± 0.10 | 3.30 ± 0.11 | 3.46 ± 0.09 |
| After 100 refinement steps | 2.83 ± 0.08 | not run | not run |

*Mean ± 2 standard errors over 10 models per layout.*
<!-- /AUTO:round_trip -->

Theta's own test on a small GPT-2 (6 layers, width 128) shows a loss of similar size ([Theta blog](https://weightspacelabs.ai/theta/)).

### 2. Where the damage sits

[`per_tensor.py`](per_tensor.py) sends one group of weights through Theta at a time and keeps every other weight exact.

<!-- AUTO:per_tensor -->
FFN down does the most damage in every layout: 0.81 to 1.02 of a total of 2.14 to 2.55. The embeddings and the output head together add 0.07 at most.

| Sent through Theta alone | Standard ↓ | Attention-heavy ↓ | FFN-heavy ↓ |
| --- | --- | --- | --- |
| FFN down | 0.86 ± 0.05 | 1.02 ± 0.08 | 0.81 ± 0.03 |
| Attention q/k/v | 0.45 ± 0.06 | 0.31 ± 0.07 | 0.54 ± 0.06 |
| Attention output | 0.36 ± 0.04 | 0.33 ± 0.03 | 0.38 ± 0.05 |
| FFN up | 0.21 ± 0.01 | 0.17 ± 0.01 | 0.36 ± 0.02 |
| LayerNorms | 0.19 ± 0.04 | 0.14 ± 0.02 | 0.15 ± 0.03 |
| Output head | 0.03 | 0.04 ± 0.01 | 0.04 ± 0.01 |
| Token embedding | 0.02 | 0.02 | 0.02 |
| Position embedding | 0.01 | 0.01 | 0.01 |
| **Every weight through Theta** | 2.21 ± 0.08 | 2.14 ± 0.09 | 2.55 ± 0.13 |

*Rise in validation loss over the original model after a round trip, when only that group goes through Theta and every other weight stays exact; mean ± 2 standard errors over 10 models per layout.*
<!-- /AUTO:per_tensor -->

The groups roughly add up to the total. Damage does not follow size: in the standard layout, LayerNorms are a quarter of a percent of the weights but do about as much damage as FFN up, which is 29% of them.

![Share of weights vs share of damage per weight group](exp/fig_damage_share.png)

[`ln_test.py`](ln_test.py) puts all LayerNorm weights back exactly after the round trip and, as a control, the same number of randomly chosen weights.

<!-- AUTO:ln_test -->
Keeping only the LayerNorms exact, 0.23 to 0.27% of the weights, lowers the loss in all 30 models. It removes 12% of the damage in the standard layout, 15% in the attention-heavy one and 12% in the FFN-heavy one. Keeping as many random weights exact removes less than 1% in every layout.

| Validation loss | Standard ↓ | Attention-heavy ↓ | FFN-heavy ↓ |
| --- | --- | --- | --- |
| Everything through Theta (baseline) | 3.86 ± 0.08 | 3.78 ± 0.09 | 4.20 ± 0.13 |
| LayerNorms kept exact | 3.58 ± 0.06 | 3.46 ± 0.09 | 3.89 ± 0.12 |
| As many random weights kept exact | 3.85 ± 0.08 | 3.77 ± 0.09 | 4.19 ± 0.13 |

*After one round trip, validation loss on 50 batches, mean ± 2 standard errors over 10 models per layout.*
<!-- /AUTO:ln_test -->

### 3. The first clue: small LayerNorm biases

[`ln_check.py`](ln_check.py) shows that LayerNorm gains come back noisy but the right size, while LayerNorm biases with a small spread come back as nearly zero. [`ln_split.py`](ln_split.py) puts back part of the LayerNorms exactly after the round trip.

<!-- AUTO:ln_split -->
In the standard layout, putting back the LayerNorm gains lowers the loss by 0.13 and putting back the biases by 0.15. Putting back all LayerNorms lowers it by 0.27, about the sum, and the other layouts look the same. Most of the bias effect (81% to 100%, depending on the layout) comes from the collapsed biases alone. As many random weights do almost nothing.

| After one round trip | Standard ↓ | Attention-heavy ↓ | FFN-heavy ↓ |
| --- | --- | --- | --- |
| Plain round trip (baseline) | 3.86 ± 0.08 | 3.78 ± 0.09 | 4.20 ± 0.13 |
| LayerNorm gains put back | 3.73 ± 0.05 | 3.66 ± 0.10 | 4.11 ± 0.14 |
| LayerNorm biases put back | 3.70 ± 0.08 | 3.60 ± 0.11 | 3.99 ± 0.11 |
| Only the collapsed biases put back | 3.73 ± 0.08 | 3.60 ± 0.11 | 4.02 ± 0.11 |
| All LayerNorms put back | 3.58 ± 0.06 | 3.46 ± 0.09 | 3.89 ± 0.12 |
| As many random weights put back | 3.85 ± 0.08 | 3.77 ± 0.09 | 4.19 ± 0.13 |

*Validation loss, mean ± 2 standard errors over 10 models per layout.*
<!-- /AUTO:ln_split -->

[`ln_rescale.py`](ln_rescale.py). A causal test: every LayerNorm gain and bias multiplied by c, and the layer that reads it divided by c, so the model computes exactly the same thing.

<!-- AUTO:ln_rescale -->
Making the LayerNorms larger stops their biases from collapsing (3.6 of 11 collapse at 1x on average, none at 2x and 4x), yet the round trip gets worse, not better: validation loss rises from 3.86 to 4.93 at 2x and 6.35 at 4x. Over the same range the weight error of the layer that reads the LayerNorm output grows from 0.27 to 0.65.

| LayerNorm size | Validation loss ↓ | Collapsed biases (of 11) | Weight error of the reading layer ↓ |
| --- | --- | --- | --- |
| 0.5x | 4.55 ± 0.08 | 8.8 ± 0.5 | 0.16 |
| 1x (baseline) | 3.86 ± 0.08 | 3.6 ± 0.7 | 0.27 |
| 2x | 4.93 ± 0.15 | 0.0 | 0.52 |
| 4x | 6.35 ± 0.28 | 0.0 | 0.65 |

*After one round trip, standard layout, mean ± 2 standard errors over 10 models. Before the round trip the models compute the same function at every size (validation loss 1.64).*
<!-- /AUTO:ln_rescale -->

So the small spread is what makes the biases collapse. But Theta's accuracy depends on the absolute size of the values: making one part of the model larger makes the part that reads it smaller, and that part is rebuilt worse. This is why the fix in section 6 scales only the copy Theta sees and undoes the scaling after decoding.

### 4. Collapse of near-zero vectors

[`scale_check.py`](scale_check.py) checks, after one round trip, whether each row of every weight matrix and each bias collapsed.

<!-- AUTO:collapse_all -->
Below a spread of 0.10, 971 of 982 weight rows collapse (99%); from 0.20 up, 20 of 19,651 do (0.1%). In between the share falls quickly: 45% from 0.10 to 0.15, 7% from 0.15 to 0.20. No LayerNorm gain collapses, although their deviations from 1 are as small as the spreads of the rows that do. Embedding rows, with a spread of about 1, never collapse (0 of 5,652).

| Spread of the original | Weight rows | Linear biases | LayerNorm biases | LayerNorm gains |
| --- | --- | --- | --- | --- |
| below 0.05 | 54 / 54 | none | none | 0 / 3 |
| 0.05 to 0.10 | 917 / 928 | 27 / 75 | 22 / 22 | 0 / 51 |
| 0.10 to 0.15 | 2,940 / 6,567 | 18 / 40 | 10 / 32 | 0 / 31 |
| 0.15 to 0.20 | 2,134 / 29,140 | 6 / 22 | 0 / 34 | 0 / 14 |
| 0.20 to 0.30 | 20 / 19,525 | 0 / 7 | 0 / 11 | none |
| 0.30 and above | 0 / 126 | none | none | none |
| **All** | **6,065 / 56,340 (11%)** | **51 / 144 (35%)** | **32 / 99 (32%)** | **0 / 99 (0%)** |

*Collapsed vectors out of all vectors after one round trip, 9 models (3 per layout). LayerNorm gains are measured as their deviation from 1.*
<!-- /AUTO:collapse_all -->

The same weight rows, by group:

<!-- AUTO:collapse_groups -->
Attention and FFN down lose 18% to 19% of their weight rows. FFN up, whose rows have the largest spread, loses 4%, and the output head 0.2%.

| Weight rows of | Median spread | Collapsed | Share |
| --- | --- | --- | --- |
| Attention q/k/v | 0.177 | 3,036 / 17,280 | 18% |
| Attention output | 0.166 | 1,046 / 5,760 | 18% |
| FFN up | 0.204 | 861 / 23,040 | 4% |
| FFN down | 0.184 | 1,114 / 5,760 | 19% |
| Output head | 0.160 | 8 / 4,500 | 0.2% |

*After one round trip, the same 9 models. Median spread of the original rows.*
<!-- /AUTO:collapse_groups -->

### 5. Putting back the collapsed rows

[`putback_flat.py`](putback_flat.py). After one round trip, the rows that collapsed are given back their original values. The control gives back the same number of randomly chosen rows instead.

<!-- AUTO:putback -->
On the GPTs, putting back the collapsed rows (12% of the weights) removes 53% of the damage, against 10% for as many random rows (10% of the weights), and does better in 10 of 10 models. On the ViTs the effect is smaller: the collapsed rows (14% of the weights) remove 24% of the lost accuracy, against 14% for random rows (15% of the weights), and do better in 4 of 5 models.

| After one round trip | GPTs, val loss ↓ | ViT-S, accuracy ↑ (%) |
| --- | --- | --- |
| Original model | 1.64 | 85.3 ± 0.3 |
| Plain round trip (baseline) | 3.86 ± 0.08 | 34.7 ± 4.2 |
| Collapsed rows put back | 2.67 ± 0.05 | 47.1 ± 4.1 |
| As many random rows put back | 3.63 ± 0.05 | 41.7 ± 3.9 |

*Mean ± 2 standard errors. GPTs: validation loss, standard layout, 10 models. ViT-S: CIFAR-10 test accuracy, 5 models.*
<!-- /AUTO:putback -->

Random rows remove damage roughly in proportion to the weights they hold. Per weight, the collapsed rows are worth about 4 times as much as random rows on the GPTs, and about 2 times as much on the ViT.

### 6. Rescaling before Theta

[`normscale.py`](normscale.py) rescales the copy Theta sees in several ways and undoes the scaling after decoding.

<!-- AUTO:rescale_targets -->
Rescaling every tensor to a spread between 0.2 and 0.5 brings the standard layout from 3.86 to between 2.83 and 2.88. Every target from 0.15 up helps all 30 models; smaller targets help fewer: 29 at 0.1, 8 at 0.05 and none at 0.02. Scaling up only the LayerNorms, or the biases and LayerNorm gains, helps a little (standard layout: 3.63 and 3.62; better in 30 and 28 of 30 models).

| Rescaled before Theta | Standard ↓ | Attention-heavy ↓ | FFN-heavy ↓ |
| --- | --- | --- | --- |
| Plain round trip (baseline) | 3.86 ± 0.08 | 3.78 ± 0.09 | 4.20 ± 0.13 |
| LayerNorms only, x4 | 3.63 ± 0.04 | 3.57 ± 0.09 | 3.99 ± 0.13 |
| All biases and LayerNorm gains, x4 | 3.62 ± 0.05 | 3.59 ± 0.11 | 4.02 ± 0.12 |
| Every tensor to std 0.02 | 5.20 ± 0.21 | 4.79 ± 0.20 | 6.10 ± 0.32 |
| Every tensor to std 0.05 | 4.11 ± 0.12 | 3.70 ± 0.24 | 4.84 ± 0.26 |
| Every tensor to std 0.1 | 3.35 ± 0.08 | 3.01 ± 0.15 | 3.88 ± 0.17 |
| Every tensor to std 0.15 | 3.01 ± 0.06 | 2.76 ± 0.11 | 3.48 ± 0.14 |
| Every tensor to std 0.2 | 2.87 ± 0.05 | 2.68 ± 0.09 | 3.28 ± 0.12 |
| Every tensor to std 0.3 | 2.83 ± 0.07 | 2.68 ± 0.07 | 3.20 ± 0.12 |
| Every tensor to std 0.4 | 2.84 ± 0.09 | 2.74 ± 0.08 | 3.18 ± 0.12 |
| Every tensor to std 0.5 | 2.88 ± 0.10 | 2.79 ± 0.08 | 3.19 ± 0.13 |
| Every tensor to std 1 | 2.95 ± 0.08 | 3.02 ± 0.14 | 3.20 ± 0.08 |

*Validation loss after one round trip, mean ± 2 standard errors over 10 models per layout. The original models score 1.63 to 1.66.*
<!-- /AUTO:rescale_targets -->

[`normscale2.py`](normscale2.py) tries other ways to choose the scale. It is a separate run, so its per-tensor rows differ from the table above by up to 0.14 at std 0.1 and by 0.07 or less at the other targets.

<!-- AUTO:schemes -->
One mean and one scale per row gives the lowest loss in every layout, but only a little lower than one scale per tensor (standard layout at std 0.3: 2.76 against 2.83), and it stores 13,852 numbers instead of 116. Scaling only up, never down, is worse than one scale per tensor at every target, and picking each tensor's target by its own weight error is worse than no rescaling (5.20 against 3.86). Every scheme beats the baseline in all 30 models except one scale per tensor at std 0.1 (29 of 30), scaling only up at std 0.2 and 0.3 (24 and 28 of 30) and the weight-error target (0 of 30).

| Scheme | Standard ↓ | Attention-heavy ↓ | FFN-heavy ↓ | Collapsed rows |
| --- | --- | --- | --- | --- |
| Plain round trip (baseline) | 3.86 ± 0.08 | 3.78 ± 0.09 | 4.20 ± 0.13 | 694 |
| **One scale per tensor** (116 numbers) |  |  |  |  |
| std 0.1 | 3.22 ± 0.05 | 3.03 ± 0.08 | 3.80 ± 0.17 | 184 |
| std 0.15 | 3.00 ± 0.04 | 2.83 ± 0.06 | 3.48 ± 0.15 | 186 |
| std 0.2 | 2.87 ± 0.04 | 2.73 ± 0.05 | 3.30 ± 0.12 | 184 |
| std 0.3 | 2.83 ± 0.06 | 2.73 ± 0.06 | 3.23 ± 0.13 | 161 |
| std 0.5 | 2.88 ± 0.08 | 2.79 ± 0.07 | 3.18 ± 0.12 | 119 |
| std 1 | 3.02 ± 0.08 | 3.05 ± 0.11 | 3.26 ± 0.10 | 74 |
| **One scale per tensor, only ever up** (116 numbers) |  |  |  |  |
| std 0.2 | 3.67 ± 0.04 | 3.63 ± 0.09 | 4.15 ± 0.15 | 535 |
| std 0.3 | 3.57 ± 0.06 | 3.48 ± 0.07 | 3.99 ± 0.15 | 460 |
| std 0.5 | 3.04 ± 0.07 | 2.94 ± 0.07 | 3.33 ± 0.09 | 267 |
| **One scale per row** (6,926 numbers) |  |  |  |  |
| std 0.2 | 2.94 ± 0.06 | 2.83 ± 0.05 | 3.41 ± 0.16 | 46 |
| std 0.3 | 2.89 ± 0.07 | 2.83 ± 0.04 | 3.32 ± 0.14 | 32 |
| std 0.5 | 2.89 ± 0.08 | 2.88 ± 0.06 | 3.21 ± 0.10 | 20 |
| **One mean and one scale per row** (13,852 numbers) |  |  |  |  |
| std 0.2 | 2.83 ± 0.05 | 2.65 ± 0.05 | 3.34 ± 0.18 | 44 |
| std 0.3 | 2.76 ± 0.05 | 2.63 ± 0.05 | 3.21 ± 0.13 | 31 |
| std 0.5 | 2.77 ± 0.05 | 2.66 ± 0.05 | 3.13 ± 0.10 | 21 |
| **Target picked by each tensor's weight error** (116 numbers) | 5.20 ± 0.22 | 4.92 ± 0.28 | 5.56 ± 0.47 | 1,322 |

*Validation loss after one round trip, mean ± 2 standard errors over 10 models per layout. Numbers stored and collapsed rows (of 6,926) are for the standard layout.*
<!-- /AUTO:schemes -->

Per-row scaling leaves far fewer rows collapsed, yet helps only a little more than one number per tensor. Scaling only up leaves more rows collapsed than scaling both ways, so shrinking the tensors with a large spread matters as much as enlarging the small ones.

[`scale_check.py`](scale_check.py) `--std_target 0.2` counts the collapsed vectors again, with every tensor rescaled.

<!-- AUTO:collapse_after -->
Rescaling every tensor to a spread of 0.2 cuts the collapsed weight rows from 2,036 to 460 of 18,780 and leaves no bias collapsed. It also makes 37 embedding rows collapse, because it shrinks the embeddings from a spread of about 1 to 0.2.

| Vectors | Plain round trip | Every tensor rescaled to 0.2 |
| --- | --- | --- |
| Weight rows | 2,036 / 18,780 | 460 / 18,780 |
| Linear biases | 13 / 48 | 0 / 48 |
| LayerNorm biases | 10 / 33 | 0 / 33 |
| LayerNorm gains | 0 / 33 | 0 / 33 |
| Embedding rows | 0 / 1,884 | 37 / 1,884 |

*Collapsed vectors out of all vectors after one round trip; 3 models, standard layout.*
<!-- /AUTO:collapse_after -->

### 7. Rescaling and refinement

[`recipe.py`](recipe.py) starts refinement from the latents of the rescaled copy and undoes the scaling after decoding.

<!-- AUTO:recipe -->
Rescaling helps at every stage of refinement, in all 10 models: after 100 steps the loss is 2.11 against 2.83. The difference shrinks with refinement, from 1.03 after the round trip to 0.71 after 100 steps. An earlier run at std 0.2 on 5 models gives 2.13 against 2.87 after 100 steps, with 5 of 5 models better.

| Standard layout | Round trip ↓ | After 10 steps ↓ | After 100 steps ↓ |
| --- | --- | --- | --- |
| Not rescaled (baseline) | 3.86 ± 0.08 | 3.44 ± 0.10 | 2.83 ± 0.07 |
| Rescaled to std 0.3 | 2.83 ± 0.07 | 2.43 ± 0.04 | 2.11 ± 0.04 |

*Validation loss on 100 batches, mean ± 2 standard errors over 10 models.*
<!-- /AUTO:recipe -->

### 8. Refinement

[`per_tensor.py`](per_tensor.py) `--steps 10` repeats the damage-per-group test with 10 refinement steps.

<!-- AUTO:per_tensor_refined -->
With 10 refinement steps the total damage falls from between 2.14 and 2.55 to between 1.65 and 1.81. FFN up recovers the most: its damage falls from between 0.17 and 0.36 to 0.05 in every layout. The LayerNorms do not improve in any layout.

| Sent through Theta alone | Standard ↓ | Attention-heavy ↓ | FFN-heavy ↓ |
| --- | --- | --- | --- |
| FFN down | 0.70 ± 0.04 | 0.85 ± 0.06 | 0.69 ± 0.03 |
| Attention q/k/v | 0.29 ± 0.06 | 0.22 ± 0.06 | 0.38 ± 0.05 |
| Attention output | 0.31 ± 0.04 | 0.29 ± 0.03 | 0.32 ± 0.05 |
| FFN up | 0.05 ± 0.01 | 0.05 ± 0.01 | 0.05 ± 0.01 |
| LayerNorms | 0.20 ± 0.03 | 0.17 ± 0.04 | 0.17 ± 0.04 |
| Output head | 0.02 ± 0.01 | 0.02 ± 0.01 | 0.02 |
| Token embedding | 0.00 | 0.00 | 0.00 |
| Position embedding | 0.00 | 0.00 | 0.00 |
| **Every weight through Theta** | 1.79 ± 0.10 | 1.65 ± 0.11 | 1.81 ± 0.09 |

*Rise in validation loss over the original model after a round trip and 10 refinement steps, when only that group goes through Theta and every other weight stays exact; mean ± 2 standard errors over 10 models per layout.*
<!-- /AUTO:per_tensor_refined -->

The same test with 100 steps, standard layout:

<!-- AUTO:per_tensor_steps -->
After 100 steps FFN up and the embeddings are almost fully repaired (0.02 or less), while FFN down and the LayerNorms are still falling, more slowly: FFN down from 0.70 after 10 steps to 0.46, the LayerNorms from 0.20 to 0.13.

| Sent through Theta alone | Round trip ↓ | After 10 steps ↓ | After 100 steps ↓ |
| --- | --- | --- | --- |
| FFN down | 0.86 ± 0.05 | 0.70 ± 0.04 | 0.46 ± 0.03 |
| Attention q/k/v | 0.45 ± 0.06 | 0.29 ± 0.06 | 0.15 ± 0.02 |
| Attention output | 0.36 ± 0.04 | 0.31 ± 0.04 | 0.22 ± 0.02 |
| FFN up | 0.21 ± 0.01 | 0.05 ± 0.01 | 0.02 |
| LayerNorms | 0.19 ± 0.04 | 0.20 ± 0.03 | 0.13 ± 0.02 |
| Output head | 0.03 | 0.02 ± 0.01 | 0.01 |
| Token embedding | 0.02 | 0.00 | 0.00 |
| Position embedding | 0.01 | 0.00 | 0.00 |
| **Every weight through Theta** | 2.21 ± 0.08 | 1.79 ± 0.10 | 1.19 ± 0.07 |

*Rise in validation loss over the original model, standard layout, mean ± 2 standard errors over 10 models.*
<!-- /AUTO:per_tensor_steps -->

![Damage per weight group after a round trip, 10 and 100 refinement steps](exp/fig_refine_groups.png)

[`refine_curve.py`](refine_curve.py). Refinement over 1,000 steps, standard layout. Latent tokens sampled from Theta's prior have a length of about √128 ≈ 11.3 ("the shell"). The second variant rescales every latent token to that length before decoding and after every step, as in Theta's training notebook.

<!-- AUTO:refine_curve -->
Plain refinement is still improving at 1,000 steps, but slowly: the loss falls from 3.83 after the round trip to 2.21, and the share of training lost from 48% to 12%. During refinement the latent tokens grow longer, from 11.44 to 12.46 on average. Keeping them on the shell is worse at every checkpoint, in all 3 models.

| Validation loss | Plain (baseline) ↓ | Latents on the shell ↓ |
| --- | --- | --- |
| Round trip | 3.83 ± 0.10 | 5.15 ± 0.44 |
| After 100 steps | 2.81 ± 0.11 | 3.19 ± 0.13 |
| After 400 steps | 2.34 ± 0.02 | 2.57 ± 0.06 |
| After 1,000 steps | 2.21 ± 0.10 | 2.35 ± 0.12 |

*Standard layout, mean ± 2 standard errors over 3 models. The original models score 1.64.*
<!-- /AUTO:refine_curve -->

### 9. Theta's ViT benchmark

[`zoo_test.py`](zoo_test.py), [`prior_scale.py`](prior_scale.py), [`lift_scale.py`](lift_scale.py). These run the same rescaling schemes on the five ViT-S models from Theta's CIFAR-10 evaluation set.

<!-- AUTO:vit -->
A plain round trip lowers accuracy from 85.3% to 34.7%. Every rescaling lowers it further: one scale per tensor or per row brings it to between 14.0% and 16.1%, and scaling up only the rows that collapsed in a first round trip to between 18.1% and 29.8%, worse the larger the factor.

| ViT-S, CIFAR-10 | Accuracy ↑ (%) | Collapsed rows (of 41,968) |
| --- | --- | --- |
| Original model | 85.3 ± 0.3 |  |
| Plain round trip (baseline) | 34.7 ± 4.2 | 6,475 |
| One scale per tensor, std 0.2 | 14.9 ± 1.4 | 7,491 |
| One scale per tensor, std 0.3 | 16.0 ± 1.9 | 7,362 |
| One scale per tensor, std 0.5 | 16.1 ± 1.4 | 7,359 |
| One scale per row, std 0.3 | 14.0 ± 1.2 | 5,047 |
| One mean and one scale per row, std 0.3 | 14.0 ± 1.0 | 5,023 |
| Only the rows collapsed in a first round trip, x2 | 29.8 ± 2.4 | 8,956 |
| Only the rows collapsed in a first round trip, x4 | 25.7 ± 2.2 | 10,916 |
| Only the rows collapsed in a first round trip, x8 | 18.1 ± 2.6 | 16,160 |

*Mean ± 2 standard errors over 5 models.*

Some schemes were run on 3 of the models only and are compared with those models' own plain round trip (34.0%). They lower accuracy too, even with a target of 0.03, close to the ViT's own spread (model 0, 152 tensors, LayerNorm gains as their deviation from 1: median 0.030, middle half 0.020 to 0.035), and with the scale Theta's prior decodes.

| ViT-S, CIFAR-10 | Accuracy ↑ (%) | Collapsed rows (of 41,968) |
| --- | --- | --- |
| Plain round trip of these models (baseline) | 34.0 ± 7.0 | 6,548 |
| One scale per tensor, std 0.03 | 14.7 ± 3.0 | 6,622 |
| One mean and one scale per row, std 0.03 | 13.3 ± 2.3 | 2,573 |
| One scale per tensor, to what Theta's prior decodes | 16.9 ± 1.7 | 6,091 |
| One mean and one scale per row, to what Theta's prior decodes | 14.6 ± 2.3 | 3,074 |

*Mean ± 2 standard errors over 3 models.*
<!-- /AUTO:vit -->

So on the ViT, fewer collapsed rows do not mean a better round trip: the per-row schemes leave the fewest rows collapsed and do about as badly as the others, and scaling up only the rows that collapsed makes more rows collapse, not fewer. One possible explanation is that Theta, trained on many ViTs, relies on the usual scale of each ViT layer, so any rescaling makes the input look unfamiliar; this is untested.

### 10. What did not work

[`normscale2.py`](normscale2.py), [`prior_scale.py`](prior_scale.py), [`lift_scale.py`](lift_scale.py). These try other rescaling ideas on the standard layout.

<!-- AUTO:dead_ends -->
None of these comes close to one scale per tensor at std 0.3, which removes 46% of the damage. Scaling only up to std 0.3 removes 12% of the damage. Picking each tensor's target by its own weight error adds 61% more damage. Theta's prior decodes tensors at a median 0.13 times these GPTs' own spread, so rescaling to it shrinks every tensor about 7 times: it leaves fewer rows collapsed than a plain round trip (356 against 694), yet adds 49% more damage. Scaling up only the rows that collapsed in a first round trip removes 8% of the damage at x2 and adds 10% more damage at x8.

| Rescaled before Theta | Validation loss ↓ | Models better than baseline | Collapsed rows (of 6,926) |
| --- | --- | --- | --- |
| Plain round trip (baseline) | 3.86 ± 0.08 |  | 694 |
| For reference: one scale per tensor, std 0.3 | 2.83 ± 0.06 | 10 of 10 | 161 |
| Scale up only, never down, to std 0.3 | 3.57 ± 0.06 | 10 of 10 | 460 |
| Target picked per tensor by its own weight error | 5.20 ± 0.22 | 0 of 10 | 1,322 |
| Every tensor to the scale Theta's prior decodes | 4.94 ± 0.22 | 0 of 10 | 356 |
| Only the rows collapsed in a first round trip, x2 | 3.67 ± 0.06 | 8 of 10 | 571 |
| Only the rows collapsed in a first round trip, x4 | 3.80 ± 0.09 | 6 of 10 | 680 |
| Only the rows collapsed in a first round trip, x8 | 4.08 ± 0.11 | 1 of 10 | 691 |

*After one round trip, standard layout, mean ± 2 standard errors over 10 models. The original models score 1.64.*
<!-- /AUTO:dead_ends -->

## Usage

```python
import torch
from theta import WeightSpacePipeline
from theta_rescale import roundtrip_with_rescale

pipeline = WeightSpacePipeline.from_pretrained("weightspacelabs/theta-200M")
lape = torch.load("lape/d128_AAAAA.pt")
state = roundtrip_with_rescale(pipeline, model, lape=lape, target=0.3)   # every tensor to std 0.3 before Theta
model.load_state_dict(state)
```

Tested on these small GPTs, where it helps, and on Theta's ViT-S benchmark models, where it hurts. Measure on your own models first. [`check_rescale.py`](check_rescale.py) checks the helper against [`normscale.py`](normscale.py).

## Limitations

- Small GPTs only (1.1M parameters, width 128), one dataset, one Theta size (200M).
- The fix lowers accuracy on Theta's ViT-S benchmark. Other model families are untested, and why the two differ is not known.
- The collapse counts in section 4 use 9 models (3 per layout); the put-back test and the refinement tests use the standard layout only.
- The 1,000-step refinement curve uses 3 models.
- Validation loss uses 100 batches of 32 × 128 tokens (50 in section 2 and section 8), so values differ slightly between tables.
- All Theta runs on one laptop GPU.

## Reproduce

Run everything from this folder. Download `TinyStoriesV2-GPT4-valid.txt` from [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) into it first. Each script appends to a file in `exp/` and can be rerun. Each training run writes a folder such as `exp/d128_lr0.003_AAAAA_s1337/` with its log (`log.csv`: step, train loss, validation loss) and a 500-token sample; the model files (about 4.5 MB each) are not included in the repository.

```bash
python train_gpt.py --n_embd 128 --learning_rate 3e-3 --pattern AAAAA --seed 1337   # every layout x seeds 1337, 1 ... 9
python make_lape.py --n_embd 128 --pattern AAAAA                                   # labels; the ones used are in lape/
python theta_zoo.py --labels real --steps 10
python theta_zoo.py --patterns AAAAA --labels real --steps 100
python per_tensor.py --patterns AAAAA ASASASA AMAMAM --labels real                 # and --steps 10; AAAAA only: --steps 100
python ln_test.py --pattern AAAAA --labels real                                    # and ASASASA, AMAMAM
python ln_check.py --model exp/d128_lr0.003_AAAAA_s1337/model.pt --n_embd 128 --pattern AAAAA --out exp/ln_check_all.txt
python ln_split.py --model exp/d128_lr0.003_AAAAA_s1337/model.pt --n_embd 128 --pattern AAAAA --lape lape/d128_AAAAA.pt
python ln_rescale.py --pattern AAAAA --seed 1337 --labels real
python scale_check.py --pattern AAAAA --seed 1337                                  # and --std_target 0.2 --out exp/scale_check_std.csv
python putback_flat.py --kind gpt --pattern AAAAA --seed 1337
python normscale.py --pattern AAAAA --seed 1337 --targets 0.02 0.05 0.1 0.15 0.2 0.3 0.4 0.5 1
python normscale2.py --pattern AAAAA --seed 1337
python recipe.py --pattern AAAAA --seed 1337 --steps 10 100 --batches 100 --variants plain std --std_target 0.3 --labels real --out exp/recipe_std.csv
python refine_curve.py --labels real && python refine_curve.py --labels real --shell
python prior_scale.py --kind gpt --pattern AAAAA --seed 1337
python lift_scale.py --kind gpt --pattern AAAAA --seed 1337
python zoo_prep.py                                                                 # once: 5 ViT-S models and the CIFAR-10 test set
python zoo_test.py --model 0                                                       # and putback_flat.py, prior_scale.py, lift_scale.py with --kind vit --model 0 ... 4
python summarize.py --readme README.md                                             # rebuild every table
python plot_findings.py                                                            # rebuild the figures in exp/
```
