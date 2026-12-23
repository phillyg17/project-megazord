# Instruction following · Gemma-IT and Nemotron Bolt

**IFBench qualifies for the transfer study.** Bolt solved 75 more of the 300 prompts than its Gemma-IT parent. The improvement was also visible under strict checking. On IFEval, Bolt solved 19 more prompts out of 541.

| Benchmark and scorer | Gemma-IT | Bolt | Change | Bolt wins / losses | Paired p |
|---|---:|---:|---:|---:|---:|
| **IFBench loose** | 117/300 (39.00%) | 192/300 (64.00%) | +25.00 pp | 83 / 8 | 7.58 × 10⁻¹⁷ |
| IFBench strict | 91/300 (30.33%) | 182/300 (60.67%) | +30.33 pp | 97 / 6 | 3.00 × 10⁻²² |
| **IFEval strict** | 475/541 (87.80%) | 494/541 (91.31%) | +3.51 pp | 35 / 16 | 0.01097 |
| IFEval loose | 490/541 (90.57%) | 502/541 (92.79%) | +2.22 pp | 30 / 18 | 0.1114 |

Bold rows are the prespecified measures. A prompt passes only if the response satisfies all its instructions. A win means that Bolt passed and Gemma-IT failed, and a loss means the reverse. We required at least ten percentage points of improvement and a two-sided exact McNemar p-value below 0.01 on a primary measure. IFEval did not meet this threshold.

## How the models were compared

We ran the [pinned BF16 weights](../../checkpoints.json) on an Apple M1 Max with 64 GB of unified memory. Both models received the same input token IDs, with one user message, the Gemma-IT template, thinking enabled, greedy decoding and no tools. We used continuous batching with up to 64 live sequences. The two-model run produced 1,682 responses in about 68 minutes. No cloud compute was used.

We removed the model's thinking channel before scoring and included length stops as misses. The 4,096-token limit includes both reasoning and answer tokens. Gemma-IT reached it twice on IFBench and never on IFEval. Bolt reached it once on each suite. We used [AllenAI's IFBench](https://github.com/allenai/IFBench/tree/36e538d6c7fd293a810c662db36f2e359f87855d) and [Google's IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval) graders. This local protocol uses a single deterministic decoding policy. NVIDIA's [published comparison](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16) used its own evaluation harness.

| Mean generated tokens, including thinking | Gemma-IT | Bolt |
|---|---:|---:|
| IFBench | 1,025 | 653 |
| IFEval | 771 | 514 |

## How we selected discovery prompts

We assigned the split by prompt hash before generation. From 200 discovery prompts on IFBench, we included all 62 Bolt-only successes, all six Gemma-only successes, and all 61 shared successes. This leaves out 71 shared failures. The resulting 129 prompts intentionally emphasize differences between the models. A score on this subset cannot estimate accuracy on the full benchmark.

The other 100 IFBench prompts are reserved for one comparison after edit selection. These prompts contributed to the overall decision to study IFBench, so the confirmation set is independent of weight selection but the benchmark itself was selected using aggregate results.

[Protocol](../../protocols/phase3.md) · [Aggregate scores and hashes](gate.json) · [IFBench per-item results](IFBench.csv) · [IFEval per-item results](IFEval.csv) · [Split manifest](split.json)
