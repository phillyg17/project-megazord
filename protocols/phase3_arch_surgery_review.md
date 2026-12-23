# Review of Neon's architectural surgery proposal

**Recommendation.** Keep the two teachers and the E4B-first design. Resolve the training graph, comparison budget and evaluation rules before generating the full dataset. Keep the [original proposal](phase3_arch_surgery.md) as a draft. Use a separate Phase 4 directory for this work so the [completed Phase 3 study](../reports/phase3/README.md) stays reproducible.

## What the evidence supports

The reported headline counts agree with the [gate](../reports/phase3/gate.json), [transfer](../reports/phase3/transfers.json), [batching control](../reports/phase3/matched_batches.json) and [downstream checks](../reports/phase3/checks.json). The middle transfer replaced tensors spanning 16.49% of the checkpoint, changing 6.43% of stored values. On the 100 reserved IFBench prompts it recovered 15 of Bolt's 19 additional correct answers by count, about 79%. The 88% figure is descriptive across all 300 prompts and includes selection data.

**Lines 15–17 and 59.** Layers 14–27 were sufficient to transfer a substantial instruction-following gain. The study did not isolate coding ability, demonstrate that attention and MLP changes are jointly necessary, or establish that early and late layers are inactive. The attention-only and MLP-only interventions spanned the decoder. The global and sliding comparisons changed seven and 35 blocks respectively. Keep the middle band as a placement hypothesis. Remove the stronger mechanistic claims.

**Lines 56–57 and 90–91.** In [E4B](https://huggingface.co/google/gemma-4-E4B-it/blob/main/config.json), layers 24–41 reuse keys and values from the final earlier layer of each attention type. The installed MLX implementation maps sliding layers to 22 and global layers to 23. The winning transfer includes both. This gives the middle band a direct path into the entire tail and offers an alternative explanation for the result. [Gemma 4 12B](https://huggingface.co/google/gemma-4-12B-it/blob/main/config.json) has 48 layers, zero shared K/V layers, and no per-layer input embeddings. Layers 16–31 on 12B are a proposed placement. Revalidate on that architecture before making any claim about scaling.

## Fix before training

### 1. Match actual trainable parameters and preserve the original graph

Lines 46–57 leave the LoRA placement and budget open. Using the [actual tensor shapes](../reports/phase1/tensors.csv), two full-width copies of blocks 16 and 24 would have 180,879,360 active projection parameters before norms, routers or per-layer input branches, if fully trainable. A rank-16 LoRA across all active attention and MLP matrices in layers 14–27 has 11,812,864. That is a roughly 15-fold mismatch. The following is one concrete comparison with a frozen E4B-IT backbone. Counts assume no biases, no trainable normalization, and no extra parameters.

| Arm | Proposed definition | Trainable count |
|---|---|---:|
| B0 | Unmodified E4B-IT | 0 |
| C0 | Rank 16 on every active Q, K, V, O, gate, up and down projection in layers 14–27. Omit unused K/V. | 11,812,864 |
| A1 | Fourteen token-local routers, each mapping width 2,560 to 14 early-state scores. Mix the corresponding same-token hidden states and apply a 2,560 → 160 → 2,560 residual branch at each target layer. | 11,970,560 |
| A2 | Two gated SwiGLU residual branches, width 768, after 16 and 24. Include one 2,560 → 1 router per branch. | 11,801,600 |

A2 here is a proposed lightweight redesign. Full transformer blocks would need a separate matched budget. Add branches without renumbering original layers, changing K/V producers or inserting new per-layer embedding slots. A continuous gate with dense execution does not save compute. Measure actual dispatch before claiming sparse inference.

Initialize one output transformation to zero in each new branch, keep the input side nonzero and use a finite, open gate. A zero gate multiplied by a zero-output branch can prevent either path from learning. Ordinary finite softmax logits cannot give exact one-hot routing. Keep the original residual path intact. Require exact step-zero parity under identical kernels on prefill and cached decoding, a nonzero output-projection gradient at step one, and nonzero upstream and router gradients after the branch opens. A full cloned E4B block also has a per-layer input branch and scalar, so zeroing only O and down does not guarantee identity.

### 2. Choose the student and the question

For a portable architecture study, use clean E4B-IT for B0, C0, A1 and A2. For an improved MEGAZORD model, repeat the winner and matched LoRA against the same frozen layers 14–27 transfer, with the untrained transfer as their baseline. Changing the backbone for just one arm confounds the result. Use the same anchor source across arms. Measure retention against the actual starting model.

### 3. Make teacher data verifiable

Lines 30–40. [NVIDIA Cascade-3](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) and [Meta Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) are reasonable complementary candidates. Use each teacher's native template. Keep assistant answers and verified tool calls, translate calls to Gemma format and mask prompt, tool-result and private reasoning tokens from the loss. Cascade retains previous reasoning by default and Glimmer defaults to xhigh effort. Record those settings explicitly. Throughput and quality at the downloaded quantizations are unknown. Run the teachers sequentially and measure accepted examples per hour, peak memory, retries, format validity and successful replay on disjoint training tasks before committing to thousands of examples. Pin quantization, hashes, runtime, template and data rights.

The [existing grader](../scripts/isolated_check.py) denies file writes and subprocess creation. Multi-file tasks require an isolated disposable workspace with controlled writes and a trusted test runner. Preserve the host sandbox. Replay actions against clean snapshots, regenerate tool observations, keep tests immutable, and verify that the unpatched project fails the target test while the patch passes it and the regression suite. A passing final file alone cannot validate the trace.

Split by repository, problem family and near-duplicate cluster before creating variants or teacher retries. Scan statements, code, tests and generated trajectories against the locked benchmark versions. Record what was checked and which overlaps were removed. Exact and normalized matching alone cannot certify zero semantic overlap. Keep a separate held-out repository repair set if claiming a gain in agentic coding. [AutomationBench Public 1.5](https://github.com/zapier/AutomationBench) tests business workflows and is useful as a tool-use guard.

### 4. Make the promotion decision unambiguous

Lines 65–82. Choose one primary coding endpoint now. The [257-item sanitized MBPP test split](https://huggingface.co/datasets/google-research-datasets/mbpp/blob/main/README.md) is a reasonable option. Choose one architecture on grouped development data, then compare that locked arm against B0 and C0 on the full test. If both arms are tested for promotion, correct for the two comparisons. Keep every arm's full scores visible.

- Retain the proposed +3 percentage points and paired two-sided p < 0.05 against B0. On 257 tasks, eight net wins clear the effect-size bar. An 8–0 split gives p = 0.0078, while 12–4 gives p = 0.0768. Report both wins and losses.
- Require evidence against C0 as well. One extra solved problem is too weak for promotion. For a retention-based win, predeclare a coding noninferiority margin and a specific retention endpoint with a paired confidence bound. A tied point estimate alone cannot establish equivalence.
- Define maximum acceptable regressions for IFBench, IFEval, AIME and AutomationBench before training. Apply a latency and memory limit to both promotion paths. Keep comparisons on the same inference precision, prompt ordering, token caps and seed policy. Freeze the number of training seeds and model-selection rule.
- For context preservation, compare all three models at total lengths up to 65,536, then compare E4B-IT and the transfer at 98,304 and near 131,072 with output room reserved. Full Bolt's configured limit is 65,536. Use matched retrieval and multi-query tasks at several depths. A single successful prompt beyond 65K cannot establish preservation.

## Recommended sequence

Finish the two baseline checks in the proposal, lock the student and endpoints, then validate one teacher-to-Gemma trajectory and a complete optimizer step for each design on nonbenchmark examples. Measure peak memory and throughput at the proposed maximum sequence length. Only then freeze large-scale generation and training. The claimed threefold speedup and 12B training fit remain estimates. No training, inference or downloads were performed for this review.
