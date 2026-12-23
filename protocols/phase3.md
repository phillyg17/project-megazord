# MEGAZORD · Instruction following gate and transfer protocol

Freeze before generating. Compare Gemma 4 E4B-IT with full Nemotron 3.5 Bolt BF16 on all 300 IFBench prompts and 541 IFEval prompts. Use identical Gemma-IT prompt IDs, thinking enabled for both, a single greedy generation with 4,096 output tokens, no tools and no sampling. This isolates the weight difference under one local inference policy. It is a separate test from NVIDIA's published scores. Use continuous batching of up to 64 requests sorted by input length. Stop at Gemma's EOS, end of turn or tool response marker. Score only text outside the thinking channel. Empty responses, unclosed reasoning and length stops count as failures and stay in the denominator.

## Decision

Use the official IFBench loose prompt and IFEval strict prompt scores. Report both strict and loose prompt and instruction-level accuracy. Compute paired wins and losses, percentage-point differences and the two-sided exact McNemar p-value on discordant pairs. Require a Bolt gain of at least 10 percentage points with p < 0.01 on a complete benchmark. IFBench takes precedence if both qualify. If neither qualifies, end after the gate. This is a decision for this setting only.

## Transfer study if the gate passes

Before inference, order each suite by SHA-256 of "mz3-v1|" followed by the exact original prompt. Reserve the first floor(n/3) for confirmation. Do not use any reserved item for choosing edits, tuning or selection. The gate uses aggregate full-set results, so the reserved set is independent of edit selection but contributes to the decision to start the study.

On the discovery portion of the qualifying suite, include all Bolt-pass/Gemma-fail prompts, all reverse discordances and an equally sized sample of shared successes as the Bolt-only wins, in hash order or all available. Score actual generations using the original settings. Count gains and losses separately. Rank by net wins relative to Gemma, then fewer losses, then list order. Also run unmodified Gemma on this smaller batch to measure batch sensitivity. A comparison on selected prompts is diagnostic only.

Transplant Bolt weights into Gemma-IT in this order. (1) attention projections and attention-local norms, (2) all MLP projections, (3) complete global blocks, (4) complete sliding blocks, (5–7) complete blocks 0–13, 14–27 and 28–41, (8–9) rank-8 and rank-16 approximations of the changes to active attention and MLP matrices, using reproducible randomized SVD. Leave shared-tail unused K/V, external embeddings, input tables and other modalities intact. Keep Gemma's configuration.

If a coarse block or module edit has positive net wins above both original and rebatched Gemma, bisect the best such edit by layer index, retaining a smaller positive child when its net wins are at least the parent's. Stop on no improvement or a single layer. Compare the best remaining candidate across all edits on the untouched portion once. Complete the qualifying benchmark on the selected variant and report the confirmation and discovery outcomes separately. If no edit improves upon the two Gemma controls, stop. No training, gradient edits or cloud jobs.
