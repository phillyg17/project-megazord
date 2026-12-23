# Transferring instruction following from Bolt to Gemma

**Replacing the active weights in decoder layers 14–27 raised IFBench accuracy from 50% to 65% on 100 prompts reserved before testing.** The transfer solved 16 prompts Gemma-IT missed and lost one that Gemma-IT solved. A second comparison using the same prompt queues gave a 16-point gain. No training was required.

We kept Gemma-IT's tokenizer, chat template, configuration, embeddings, and multimodal components. The transfer covers 226 tensors with 1,318,770,702 stored values, or 16.49% of the checkpoint. Of those, 514,242,104 values differ between the two models. That changes **6.43% of all stored values**. Both original checkpoints remain intact.

![Discovery comparisons and the result on the 100 reserved IFBench prompts](transfer.png)

## 1. Find a measurable skill gap

The first MEGAZORD experiment chose four feed-forward matrices by the size of their weight changes. [Those edits](../phase2/README.md) gave mixed results across math, science and coding. For this experiment we first measured where the donor had a clear advantage. We then selected weights using actual generated answers.

Bolt beat Gemma-IT by 25 points on IFBench and 3.51 points on IFEval. Only IFBench met both prespecified thresholds, a gain of at least 10 percentage points and a paired p-value below 0.01. See the [two-model comparison](gate.md) for strict and loose scores and the [protocol](../../protocols/phase3.md) for the selection rules.

## 2. Compare nine transfers and split the strongest block group

Among 200 discovery prompts, we selected 62 that only Bolt passed, six that only Gemma-IT passed, and 61 that both passed. The 71 shared failures were left out of this stage. Rebatching the original Gemma-IT model raised its score from 67 to 76 on this set. We required each candidate to beat both controls.

| Transferred weights | Correct / 129 | Recovered / 62 Bolt-only passes | Lost / 67 Gemma passes |
|---|---:|---:|---:|
| Gemma-IT with the discovery queue | 76 | 16 | 7 |
| Attention projections and local norms | 84 | 22 | 5 |
| MLP projections | 94 | 32 | 5 |
| Seven global-attention blocks | 84 | 24 | 7 |
| 35 sliding-attention blocks | 106 | 44 | 5 |
| Layers 0–13 | 77 | 16 | 6 |
| **Layers 14–27** | **107** | **47** | **7** |
| Layers 28–41 | 80 | 22 | 9 |
| Rank-8 approximation | 84 | 28 | 11 |
| Rank-16 approximation | 89 | 28 | 6 |
| Layers 14–20 | 94 | 34 | 7 |
| Layers 21–27 | 80 | 23 | 10 |

Layers 14–27 finished one prompt ahead of the 35 sliding-attention blocks while covering less than half as many stored values. The one-prompt margin gives little evidence that the larger edit is worse. Neither seven-layer half retained the performance of the full 14-layer group, so bisection stopped. This establishes a useful transfer in this model family. It leaves open how the layers interact and whether a smaller combination could work.

## 3. Check the locked transfer

| Measure | Gemma-IT | Layers 14–27 | Full Bolt | Change vs Gemma |
|---|---:|---:|---:|---:|
| IFBench loose, reserved 100 | 50/100 | **65/100** | 69/100 | +15.00 pp |
| IFBench loose, all 300 | 117/300 | **183/300** | 192/300 | +22.00 pp |
| IFBench strict, all 300 | 91/300 | **173/300** | 182/300 | +27.33 pp |
| IFEval strict, all 541 | 475/541 | **491/541** | 494/541 | +2.96 pp |
| HumanEval pass@1, all 164 | 139/164 | **135/164** | 134/164 | −2.44 pp |

**The reserved comparison is the primary evidence.** We locked the layer choice before scoring the transfer on these 100 prompts. The paired exact p-value was 0.000275. The 100 prompts contributed to the earlier aggregate decision to study IFBench. The full 300 also include the prompts used to choose layers, so the full-set gain is descriptive. The transfer recovered 66 of Bolt's 75 net additional correct answers by count, or 88% of the full-set gap. Individual answers differed.

**Batching check.** We repeated unmodified Gemma on the same two prompt queues used for the selected transfer, retaining the original transfer answers. On reserved prompts, the result was 49/100 versus 65/100, with 18 wins, two losses and p = 0.000402. Across all 300 it was 128 versus 183, a gain of 18.33 points. The direction held under both queue arrangements.

**Other capabilities.** On IFEval, the transfer produced 34 wins and 18 losses (p = 0.0365). On HumanEval it produced three wins and seven losses (p = 0.344). The observed coding decline deserves follow-up, but these results do not establish a reliable regression. IFEval used thinking mode. HumanEval retained the earlier thinking-disabled setup for comparison with the existing baseline. Long-context performance remains untested. We did not apply gradient masking.

## Reproduction and results

- [Build the selected transfer and reproduce the runs](reproduce.md) · [Exact tensor list and revisions](selected.json)
- [Two-model results](gate.json) · [Discovery and bisection](transfers.json) · [Selected model per prompt](winner.csv)
- [Matched-queue results](matched_batches.json) · [Per-prompt control](matched_batches.csv)
- [Downstream scores](checks.json) · [Per-prompt checks](checks.csv)
- [Offline verification](../../scripts/verify_gate.py) · [Figure source](../../scripts/plot_gate.py)

All inference ran on a local 64 GB Apple M1 Max. The report includes numerical outcomes only. The [manifest](selected.json) is a recipe for rebuilding the transfer from the two pinned checkpoints.
