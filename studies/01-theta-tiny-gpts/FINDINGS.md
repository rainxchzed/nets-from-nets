# Study 1 findings

All claims from this study, with status and evidence. Retracted claims are kept with the reason. Layouts: standard (AAAAA), attention-heavy (ASASASA), FFN-heavy (AMAMAM); see the [README](README.md#setup) for these and for the terms used.

**Status.** Confirmed: 10 or more models, a control or causal test, and an interval for the difference from the baseline (mean ± 2 standard errors) that excludes zero. Tentative: effect present, but few models, one layout, or an alternative explanation still open. Open: not yet tested properly. Retracted: shown wrong.

## Main

### F1. Theta collapses vectors whose values are all close to zero

- **Status:** confirmed (16 Dec 2026)
- **Evidence:** every bias and every weight-matrix row of 9 models, 62,334 vectors. Weight rows with a spread below 0.10: 971 of 982 collapse. 0.10 to 0.15: 2,940 of 6,567. 0.15 to 0.20: 2,134 of 29,140. Above 0.20: 20 of 19,651. In total 6,065 of 56,340 weight rows (11%): about 18% of the rows in attention and in FFN down, 4% in FFN up. LayerNorm gains, whose deviations from 1 have spreads in the same range, never collapse (0 of 99), and neither do embedding rows, with a spread of about 1 (0 of 5,652). Causal test: making every LayerNorm 2 times larger, with the layer that reads it divided by 2 so the model computes the same thing, takes the collapsed LayerNorm biases from 3.6 of 11 per model to 0 (10 models).
- **Files:** `exp/scale_check.csv`, `exp/ln_rescale.csv`, `exp/ln_check_all.txt`, `exp/fig_collapse.png`
- **Scripts:** `scale_check.py`, `ln_rescale.py`, `ln_check.py`
- **Limits:** small GPTs; the full count uses 9 models (3 per layout). Whether "close to zero" is absolute or relative to the other values Theta sees at the same time is open (O1).

### F2. Collapse causes about half of the round-trip damage on small GPTs

- **Status:** confirmed (17 Dec 2026)
- **Evidence:** standard layout, 10 models. After one round trip (validation loss 3.86 ± 0.08; original 1.64), putting back the original values of exactly the collapsed rows (12% of the weights) brings the loss to 2.67 ± 0.05, removing 53% of the damage. Putting back the same number of random rows (10% of the weights) brings it to 3.63 ± 0.05, removing 10%. The collapsed rows did better in 10 of 10 models.
- **Files:** `exp/putback_flat.csv`, `exp/fig_putback.png`
- **Scripts:** `putback_flat.py`
- **Limits:** standard layout only; one definition of collapsed (slope below 0.5).

### F3. Rescaling every tensor before Theta removes 39 to 51% of the damage

- **Status:** confirmed in all three layouts (16 Dec 2026)
- **Evidence:** every tensor of the copy Theta sees rescaled to a standard deviation of 0.3, undone after decoding, one stored number per tensor. Round-trip validation loss falls from 3.86 ± 0.08 to 2.83 ± 0.07 (standard, 46% of the damage removed), from 3.78 ± 0.09 to 2.68 ± 0.07 (attention-heavy, 51%) and from 4.20 ± 0.13 to 3.20 ± 0.12 (FFN-heavy, 39%); all 30 models improved. Targets from 0.2 to 0.5 give similar results; a target of 0.02 makes every model worse. Scaling only the LayerNorms by 4 removes 8 to 10%. One mean and one scale per row removes 39 to 54% of the damage at the same target, with about 120 times as many stored numbers. After rescaling to 0.2, collapsed weight rows fall from 2,036 to 460 of 18,780 (3 models). In the standard layout the rescaling reaches 46%, close to the 53% from restoring the collapsed rows exactly (F2).
- **Files:** `exp/normscale.csv`, `exp/normscale2.csv`, `exp/scale_check_std.csv`, `exp/fig_rescale.png`
- **Scripts:** `normscale.py`, `normscale2.py`, `scale_check.py`, `theta_rescale.py`
- **Limits:** small GPTs with LayerNorm. It lowers accuracy on Theta's ViT benchmark (F5). Rescaling the embeddings down to 0.2 makes 37 of their 1,884 rows collapse (3 models).

### F4. Rescaling and latent refinement add up

- **Status:** confirmed (17 Dec 2026)
- **Evidence:** standard layout, 10 models, every tensor rescaled to 0.3, validation loss on 100 batches, rescaled against not rescaled on the same models: 2.83 ± 0.07 against 3.86 ± 0.08 after the round trip, 2.43 ± 0.04 against 3.44 ± 0.10 after 10 refinement steps, 2.11 ± 0.04 against 2.83 ± 0.07 after 100. All 10 models better at every stage. An earlier run at 0.2 (5 models) gave the same picture: 2.13 against 2.87 after 100 steps.
- **Files:** `exp/recipe_std.csv`
- **Scripts:** `recipe.py`
- **Limits:** standard layout only. The difference shrinks with more refinement steps, from 1.03 to 0.71; whether it closes is not known.

### F5. On Theta's ViT benchmark, collapse is a smaller part of the damage, and rescaling hurts

- **Status:** confirmed (17 Dec 2026)
- **Evidence:** five ViT-S models from Theta's CIFAR-10 evaluation set. A plain round trip lowers test accuracy from 85.3% to 34.7%, and about 15% of the rows collapse. Putting back the collapsed rows (14% of the weights) raises accuracy to 47.1 ± 4.1%, against 41.7 ± 3.9% for the same number of random rows (15% of the weights): 24% and 14% of the lost accuracy. Collapsed rows better in 4 of 5 models, the fifth about equal. Every rescaling lowers accuracy further: one scale per tensor to 0.2, 0.3 or 0.5 gives 14.9 to 16.1%, one scale per row 14.0%, a target of 0.03 close to the ViT's own median spread 14.7% and the scale Theta's prior decodes 16.9% (both on 3 models whose plain round trip gives 34.0%), and scaling up only the collapsed rows by 2, 4 or 8 gives 29.8%, 25.7% and 18.1%.
- **Files:** `exp/zoo_vit.csv`, `exp/putback_flat.csv`, `exp/prior_scale.csv`, `exp/lift_scale.csv`, `exp/vit_spread.csv`
- **Scripts:** `zoo_test.py`, `putback_flat.py`, `prior_scale.py`, `lift_scale.py`, `vit_spread.py`
- **Limits:** one ViT family on one dataset. Why rescaling hurts here is open (O2).

## Supporting

### F6. One round trip loses about half of what training gained

- **Status:** confirmed (10 Dec 2026)
- **Evidence:** 48% (standard), 47% (attention-heavy) and 56% (FFN-heavy) of the drop from an untrained model to the trained one is lost, 10 models each. Theta's own small GPT-2 test loses a similar share.
- **Files:** `exp/theta_zoo.csv`
- **Scripts:** `theta_zoo.py`

### F7. LayerNorms are 0.25% of the weights but carry 12 to 15% of the damage

- **Status:** confirmed (11 Dec 2026)
- **Evidence:** keeping LayerNorms exact lowers the round-trip validation loss by 0.27 to 0.32 across the three layouts (standard: from 3.86 to 3.58); all 30 models improved. Keeping the same number of random weights exact lowers it by about 0.01.
- **Files:** `exp/theta_ln_test.csv`, `exp/fig_damage_share.png`
- **Scripts:** `ln_test.py`

### F8. The LayerNorm damage comes from both gains and biases

- **Status:** confirmed (15 Dec 2026)
- **Evidence:** putting back only the gains lowers the round-trip validation loss by 0.09 to 0.13, only the biases by 0.15 to 0.21, only the collapsed biases by 0.12 to 0.18; gains plus biases roughly add up to putting back everything (0.27 to 0.32). Gains come back noisy, small biases come back collapsed (F1).
- **Files:** `exp/ln_split.csv`
- **Scripts:** `ln_split.py`

### F9. Theta's accuracy depends on the absolute size of values, not only their pattern

- **Status:** confirmed (15 Dec 2026)
- **Evidence:** in the causal test of F1 the round trip got worse overall: validation loss rose from 3.86 at the original size to 4.93 at 2 times and 6.35 at 4 times, because the layers reading the LayerNorms became smaller and their relative weight error rose from 0.27 to 0.52 and 0.65. This is why the rescaling in F3 changes only the copy Theta sees and undoes the change after decoding.
- **Files:** `exp/ln_rescale.csv`
- **Scripts:** `ln_rescale.py`

### F10. Latent refinement repairs weight groups at very different speeds

- **Status:** confirmed (15 Dec 2026; revised 16 Dec 2026, see R1; 100 steps added 17 Dec 2026)
- **Evidence:** after 10 refinement steps, the damage from FFN up falls from 0.21, 0.17 and 0.36 to about 0.05 in every layout (30 models), and the embeddings' damage almost disappears, while FFN down falls only from 0.86 to 0.70 (standard layout) and LayerNorms not at all (0.19 to 0.20). After 100 steps both keep falling: FFN down to 0.46 and LayerNorms to 0.13, while FFN up (0.02) and the embeddings (0.00) are almost fully repaired (standard layout, 10 models). FFN down is then the largest group by far: 0.46 of the 1.19 left.
- **Files:** `exp/theta_tensors.csv`, `exp/fig_refine_groups.png`
- **Scripts:** `per_tensor.py`
- **Limits:** why some groups are slow is not known. FFN down is the only group whose rows (512 numbers) fill whole Theta tokens, which may matter.

### F11. Layer types with fewer copies take more damage

- **Status:** tentative (11 Dec 2026)
- **Evidence:** attention q/k/v damage is 0.54 with 3 attention layers (FFN-heavy), 0.45 with 5 (standard) and 0.31 with 7 (attention-heavy).
- **Files:** `exp/theta_tensors.csv`
- **Scripts:** `per_tensor.py`
- **Limits:** another explanation fits too: with fewer attention layers, each one matters more to what the model computes, so the same weight error costs more.

### F12. Refinement keeps improving through 1,000 steps, but slowly

- **Status:** tentative, 3 models (18 Dec 2026)
- **Evidence:** standard layout. Plain refinement takes the share of training lost from 48% after the round trip to 26% after 100 steps, 15% after 400 and 12% after 1,000; the last 300 steps lower validation loss by 0.03. During refinement the latent tokens grow longer, from 11.44 to 12.46 on average, away from the length of tokens sampled from Theta's prior (√128 ≈ 11.31). Keeping every token at that length is worse at every checkpoint in all 3 models: 2.35 against 2.21 after 1,000 steps.
- **Files:** `exp/theta_refine_curve.csv`
- **Scripts:** `refine_curve.py`
- **Limits:** 3 models, one layout, one refinement learning rate (0.05). Whether rescaling before Theta still helps after 1,000 steps is not tested.

## Negative results

### D1. Picking each tensor's target by its own weight error makes the round trip worse

- **Status:** confirmed (16 Dec 2026)
- **Evidence:** each tensor's target chosen from a grid by the relative weight error it gets back. The damage grows by 53 to 61% in the three layouts (standard: validation loss 5.20 against 3.86), every model worse, and collapsed rows double (1,322 against 694, standard layout). Weight error is not damage.
- **Files:** `exp/normscale2.csv`. **Script:** `normscale2.py`

### D2. Rescaling to the scale Theta's prior decodes makes the round trip worse

- **Status:** confirmed for the GPTs, 10 models; 3 ViT models (16 Dec 2026)
- **Evidence:** decoded from random latents, Theta's prior gives these GPTs' tensors a median 0.13 times their own spread. Rescaling each tensor to that scale adds 49% to the damage (validation loss 4.94 against 3.86), every model worse. On the ViT (prior about 0.75 times the ViT's own spread), accuracy is 16.9% against 34.0% for the plain round trip of the same 3 models.
- **Files:** `exp/prior_scale.csv`. **Script:** `prior_scale.py`

### D3. Scaling up only the rows that collapse barely helps the GPTs and hurts the ViT

- **Status:** confirmed (17 Dec 2026)
- **Evidence:** rows that collapsed in a first round trip are scaled up by 2, 4 or 8 before a second one. GPTs (10 models, plain round trip 3.86): validation loss 3.67 at 2 times (8% of the damage removed, 8 of 10 better), 3.80 at 4 times (2%), 4.08 at 8 times (10% more damage); collapsed rows fall from 694 to 571 at 2 times and are back at 691 at 8 times. ViT (5 models): accuracy 29.8%, 25.7% and 18.1% against 34.7%, and collapsed rows rise from 6,475 to 8,956, 10,916 and 16,160.
- **Files:** `exp/lift_scale.csv`. **Script:** `lift_scale.py`

### D4. Scaling only up, never down, removes much less damage

- **Status:** confirmed (16 Dec 2026)
- **Evidence:** with target 0.3, scaling up small tensors but leaving larger ones unchanged removes 12%, 14% and 8% of the damage, against 46%, 49% and 38% when larger tensors are also scaled down (same run; standard layout: validation loss 3.57 against 2.83, and 3.86 without rescaling). It leaves 460 rows collapsed, against 161 (standard layout).
- **Files:** `exp/normscale2.csv`. **Script:** `normscale2.py`

## Open

### O1. Is collapse relative to the other values Theta sees at the same time?

- **Status:** open (17 Dec 2026)
- **So far:** several results fit "small relative to the rest" better than "small in absolute terms". Scaling small tensors up without scaling large ones down leaves more rows collapsed (D4). On the ViT, scaling up the collapsed rows makes many other rows collapse (D3). Shrinking every GPT tensor about 7 times, to the prior's scale, leaves fewer rows collapsed than the plain round trip (356 against 694), not more (D2). LayerNorm gains, which sit around 1, never collapse (F1).
- **Why not a claim:** these counts come from experiments designed for other questions. A direct test, changing the scale of one group of tensors while the rest stay fixed and the reverse, has not been run.

### O2. Why does rescaling hurt the ViT?

- **Status:** open (17 Dec 2026)
- **So far:** every scheme tried lowers ViT accuracy, including targets close to the ViT's own spread (F5). One possible explanation is that Theta, trained on many ViTs, relies on the usual scale of each ViT layer, so any change makes the input look unfamiliar.
- **Next test:** rescale one kind of ViT tensor at a time (attention, MLP, LayerNorm, embeddings) and see which one does the harm.

## Retracted

### R1. "What refinement cannot fix is the decoder's limit" (part of F10, 15 Dec 2026)

- **Retracted:** 16 Dec 2026
- **Claimed:** after 10 refinement steps FFN down barely moved and LayerNorms did not move at all, read as damage outside what the decoder can produce.
- **Why it was wrong:** with more refinement both groups keep improving. After 100 steps FFN down falls from 0.70 to 0.46 and LayerNorms from 0.20 to 0.13 (standard layout, 10 models). After 10 steps they were slow, not stuck.
- **Files:** `exp/theta_tensors.csv`

## Predictions

Written before each run.

| Question | Prediction | Outcome |
| --- | --- | --- |
| Single round trip | 80 to 90% of weights accurate (relative error 0.1 to 0.2) | Relative error 0.26, and 46% of training lost |
| Which group does the most damage | Attention q/k/v | Wrong: FFN down, by far |
| 100 refinement steps | Keeps improving | Right: damage 1.79 after 10 steps, 1.19 after 100 (10 models), and still falling slowly at 1,000 (F12) |
| LayerNorms kept exact | Removes about 9% of the damage | Right direction: 12% |
| LayerNorms special in every layout | Yes | Right: all 30 models |
| Where the FFN-heavy layout's extra damage sits | FFN down | Wrong: attention q/k/v and FFN up |
| What kind of LayerNorm error | Shrinking | Partly: small biases collapse, gains only noisy |
| Larger LayerNorms (same function) | Stop the collapse | Right, but the round trip got worse: the layers reading them shrank and were rebuilt worse |
| FFN down and LayerNorm damage after 100 refinement steps | About the same as after 10 (decoder limit) | Wrong: FFN down 0.70 to 0.46, LayerNorms 0.20 to 0.13 (R1) |
| Do other small-spread vectors collapse too? | Yes, if the spread is the cause | Right: weight rows below 0.10 collapse 99% of the time |
| Rescaling every tensor before Theta | Helps beyond LayerNorms | Right: 39 to 51% of the damage, against 8 to 10% for LayerNorms only |
| One scale per row against one per tensor | Per row is better | Barely: one mean and one scale per row gives 2.76 against 2.83 (standard layout) with about 120 times the stored numbers; one scale per row alone is slightly worse |
| Rescaling to what Theta's prior decodes | Works on both GPT and ViT | Wrong: worse on both |
| Rescaling on Theta's ViT benchmark | Helps a little | Wrong: accuracy falls from 34.7% to 13 to 17% |
| Collapsed rows put back, ViT | Clearly more than random rows, but less than half of the damage | Right: 24% against 14% |
| Scaling up only the collapsed rows | GPT: helps, less than rescaling every tensor. ViT: neutral or slightly better | GPT right (8%); ViT wrong (accuracy falls) |
