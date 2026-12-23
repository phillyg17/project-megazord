# MEGAZORD · First full comparison

**The early-layer transfer was the most promising of the two edits.** Replacing four MLP output matrices in layers 1–4 tied Gemma-IT on HumanEval and solved two more AIME problems with the longer output budget. The middle-layer candidate selected from the weight analysis finished one problem behind Gemma-IT on each of those tests. Neither edit showed a statistically clear advantage.

We ran all 392 items on each of four variants, for **1,568 model–question pairs**. The Apple M1 Max ran the original BF16 weights locally with thinking disabled. All four variants used identical prompt IDs, one greedy attempt per task and the Gemma-IT chat template. No training or cloud inference was involved.

## Results by setting

| Benchmark | Gemma-IT | Middle 19–22 | Early 1–4 | Full Bolt |
|---|---:|---:|---:|---:|
| HumanEval pass@1 | **139/164** | 138/164 | **139/164** | 134/164 |
| AIME 2026, 1,024 tokens | 3/30 | 4/30 | 3/30 | **7/30** |
| AIME 2026, extended to 3,072 | 9/30 | 8/30 | **11/30** | 10/30 |
| GPQA Diamond, batched | 44/198 | 45/198 | 45/198 | **50/198** |
| GPQA Diamond, individual | 46/198 | 47/198 | **50/198** | 49/198 |

The extra rows measure sensitivity to the evaluation settings. They use the same questions. Each benchmark stands on its own.

### Coding

Gemma-IT and the early transfer both passed **84.76%** of HumanEval. The early edit fixed two tasks and lost two others. The middle transfer passed 84.15% and Bolt passed 81.71%. The sandboxed grader passed all 164 reference solutions. Each model had 512 tokens per task. Five Gemma-IT, eight middle, five early and five Bolt submissions reached the limit. We scored the code as submitted.

### Competition math

The initial limit cut off **94 of 120** responses. We continued every incomplete answer from its saved text for up to 2,048 additional tokens. Six answers still reached the extended limit, two each for the three Gemma variants. Those answers count as incorrect. The results include every problem on both 2026 exams.

With the extension, the early edit solved four problems Gemma-IT missed and lost two that Gemma-IT solved. That raised accuracy from **30.00% to 36.67%**. Two net problems on a 30-question benchmark leave considerable uncertainty. The initial ranking also changed when more tokens were available.

### Science

We scored the highest of the four possible next-token answer letters without a generated explanation. Every variant scored close to the 25% random-choice reference. Gemma-IT picked B on 96 of 198 batched questions, while B was correct on 39. This direct-choice protocol gives weak evidence about science reasoning.

Running all prompts individually changed 4 Gemma-IT choices, 8 middle choices, 6 early choices and 7 Bolt choices. The leader changed from Bolt to the early transfer. Small GPQA differences here are sensitive to batching.

## Which answers changed?

Each cell gives **wins / losses** relative to Gemma-IT. A win means the variant solved an item Gemma-IT missed. A loss means the reverse.

| Variant | HumanEval | AIME extended | GPQA batched | GPQA individual |
|---|---:|---:|---:|---:|
| Middle 19–22 | 2 / 3 | 2 / 3 | 5 / 4 | 5 / 4 |
| Early 1–4 | 2 / 2 | 4 / 2 | 1 / 0 | 4 / 0 |
| Full Bolt | 2 / 7 | 3 / 2 | 21 / 15 | 21 / 18 |

All two-sided exact paired comparisons against Gemma-IT gave p ≥ 0.125. These results support keeping the early transfer as a candidate for independent evaluation. They do not establish a general improvement or identify where a skill is stored.

## Data and reproduction

- [Methods, datasets and commands](methods.md)
- [Scores, source hashes, output limits and paired tests](final.json) · [Per-item correctness](final_paired.csv)
- [First-pass scores](initial.json) · [First-pass correctness](initial_paired.csv)
- [Weight comparison and patch selection](../../README.md)

The initial four-model inference run took **22 minutes 10 seconds**. The AIME continuations, sandboxed grading and full GPQA repeat brought elapsed runtime from first model load to final prediction to **41 minutes 54 seconds**. The test runs took place on December 18, 2026.
