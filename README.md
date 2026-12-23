# Project MEGAZORD - Phase 1

Can a small change to Gemma 4 make it better at following instructions and fixing code?

MEGAZORD starts with **Gemma 4 E4B-IT**, copies weights from NVIDIA’s Nemotron 3.5 Bolt E4B into the middle of the model, then trains two small add-ons. We call the result **STACK_A2**. Only the add-ons need training.

**What changed?** STACK_A2 followed every instruction on 150 of 300 IFBench prompts, up from 91 for Gemma. It also fixed 28 of 30 bugs in our development set, up from 22. Gemma still solved more standalone coding problems on both HumanEval and MBPP.

[Try it on a Mac](#try-it-on-a-mac) · [Compare models](#model-comparison) · [Explore the experiments](#how-it-works)

## What we measured

Each score is the percentage of tasks the model passed. **Transfer only** shows what happened when we copied the Bolt weights into Gemma before training the add-ons. **Full Bolt** is NVIDIA’s original model. A blank cell means we couldn’t verify a score for that test and setting.

| Test | STACK_A2 | Gemma 4 E4B-IT | Transfer only | Full Bolt |
|---|---:|---:|---:|---:|
| IFBench, strict | **50.0%** | 30.3% | 57.7% | 60.7% |
| IFBench, loose | **54.7%** | 39.0% | 61.0% | 64.0% |
| IFEval, strict | **90.2%** | 87.8% | 90.8% | 91.3% |
| IFEval, loose | **91.9%** | 90.6% | 91.9% | 92.8% |
| Multi-turn bug repair (30 tasks) | **93.3%** | 73.3% | 86.7% | |
| HumanEval (164 tasks) | **93.9%** | 96.3% | | |
| MBPP sanitized (257 tasks) | **62.6%** | 65.4% | | |
| LiveCodeBench v6 (454 tasks) | **54.6%** | | | |
| MATH-500 | **91.2%** | | | |
| AIME 2026 (30 problems, 32K tokens) | **50.0%** | | | |

On **IFBench** and **IFEval**, an answer must satisfy every instruction in the prompt. Strict scoring checks the original answer. Loose scoring allows small formatting changes.

The **transfer alone** scored highest among the Gemma variants on IFBench. Adding the two branches brought the repair count from 26 to 28, while the strict IFBench count fell from 173 to 150.

The repair test lets the model use tools over several turns. The other rows use thinking mode, which gives the model room to reason before answering. We used greedy decoding, choosing the most likely next token at each step.

<details>
<summary>See the counts, token limits and tests with thinking turned off</summary>

- **Instruction following.** With 4,096 tokens per answer, STACK_A2 passed 150 strict and 164 loose checks on 300 IFBench prompts. On 541 IFEval prompts it passed 488 strict and 497 loose. We used some IFBench prompts to choose the layers, so the full set includes examples used during development. See the [reserved 100-prompt comparison](reports/phase3/README.md) and [full results](reports/phase4/stage2/results.md).
- **Writing code.** With 8,192 tokens, STACK_A2 passed 154 of 164 HumanEval tasks and 161 of 257 MBPP tasks. Gemma passed 158 and 168 respectively. See the [side-by-side run](reports/phase4/thinking_probe/summary.json).
- **Competitive programming.** STACK_A2 solved [248 of 454 LiveCodeBench v6 problems](reports/phase4/ext_bench/STACK_A2-LCBv6.json) with 16,384 tokens per problem. It solved 107 of 110 easy, 95 of 141 medium and 46 of 203 hard problems.
- **Math.** STACK_A2 solved [456 of 500 MATH problems](reports/phase4/ext_bench/STACK_A2-MATH500.json) with 8,192 tokens. Increasing the AIME 2026 limit from 4,096 to 32,768 tokens raised its score from 9 to [15 of 30](reports/phase4/ext_bench/STACK_A2-AIME32K-gen.json).
- **Repair.** The 30 development tasks are separate from the 12 held-out NetworkX and SymPy tasks. STACK_A2 and Gemma each solved 5 of those 12. See the [evaluation records](reports/phase4/stage2/decision.json).

The original study used shorter answers for coding and a shorter reasoning budget for AIME.

| Test | STACK_A2 | Gemma 4 E4B-IT | Transfer only | Full Bolt |
|---|---:|---:|---:|---:|
| HumanEval, thinking off (512 tokens) | 70.7% | 84.8% | 82.3% | 81.7% |
| MBPP sanitized, thinking off (1,024 tokens) | 58.8% | 64.6% | 59.1% | 58.0% |
| AIME 2026, thinking on (4,096 tokens) | 30.0% | 26.7% | 36.7% | 33.3% |

We reused the [earlier HumanEval](reports/phase2/README.md) and [instruction-following](reports/phase3/gate.md) runs for some baselines. Hardware and batching varied across runs. The [study report](reports/phase4/stage2/results.md) lists the individual runs and paired statistical tests.

</details>

## Model comparison

**STACK_A2** shows our results with thinking enabled. The other columns show published scores. Prompts, token limits and grading rules vary across sources. For a direct comparison with Gemma under the same settings, see [what we measured](#what-we-measured).

Click any score to see its source. Blank cells mean we couldn’t verify a matching score.

| Benchmark | STACK_A2 (ours) | Gemma 4 E4B-IT | Bolt E4B | Qwen3.5-4B | Ling 3.0 Tiny | Qwen3.5-9B | Gemma 4 12B-IT |
|---|---:|---:|---:|---:|---:|---:|---:|
| IFBench | **[50.0%][stack-if]** strict<br>**[54.7%][stack-if]** loose | [44.0%][gemma] | [63.79%][bolt] | [59.2%][qwen] | [63.61%][ling] | [64.5%][qwen] | [74.0%][gemma] |
| IFEval | **[90.2%][stack-if]** strict<br>**[91.9%][stack-if]** loose | [96.7%][gemma] | | [89.8%][qwen] | | [91.5%][qwen] | [97.2%][gemma] |
| HumanEval | **[93.9%][stack-code]** | [93.9%][edgerock] | | [86.0%][edgerock] | [92.7%][edge0] | [87.2%][qwable] | |
| MBPP sanitized (257 tasks) | **[62.6%][stack-code]** | | | | | [82.5%][qwable] | |
| LiveCodeBench v6 | **[54.6%][stack-lcb]** | [52.0%][gemma] | | [55.8%][qwen] | | [65.6%][qwen] | [72.0%][gemma] |
| MATH-500 | **[91.2%][stack-math]** | [88.2%][edgerock] | | [82.3%][occ4] | | [82.8%][occ9] | [96.4%][enggpt] |
| AIME 2026 | **[50.0%][stack-aime]** | [42.5%][gemma] | | [85.3%][occ4] | [73.3%][edge0] | [88.7%][occ9] | [77.5%][gemma] |

We used the developers’ figures where available. Independent evaluations fill gaps using the original models’ scores. For example, the Qwen math results are five-run averages from OCC AI’s **Base** columns. The instruction-following rows use each publisher’s reported metric. We excluded HumanEval+ and other MBPP splits because their tests differ.

[stack-if]: reports/phase4/stage2/results.md
[stack-code]: reports/phase4/thinking_probe/summary.json
[stack-lcb]: reports/phase4/ext_bench/STACK_A2-LCBv6.json
[stack-math]: reports/phase4/ext_bench/STACK_A2-MATH500.json
[stack-aime]: reports/phase4/ext_bench/STACK_A2-AIME32K-gen.json
[gemma]: https://arxiv.org/pdf/2607.02770#page=5
[bolt]: https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16#benchmarks
[qwen]: https://huggingface.co/Qwen/Qwen3.5-4B#benchmark-results
[ling]: https://huggingface.co/inclusionAI/Ling-3.0-tiny
[edge0]: https://huggingface.co/Edge0/Edge0-8B-A1B-preview#quality
[edgerock]: https://huggingface.co/rockmatrix-ai/EdgeRock/blob/main/docs/results.md#growing-history-models
[qwable]: https://huggingface.co/CRAAAAAAAAAA/Qwable3.5-9B#evaluation
[occ4]: https://huggingface.co/occ-ai/Qwen3.5-4B-Unloop#benchmarks
[occ9]: https://huggingface.co/occ-ai/Qwen3.5-9B-Unloop#benchmarks
[enggpt]: https://www.eng.it/en/solutions/platforms/enggpt/enggpt2-1

## Try it on a Mac

We tested this setup on Apple Silicon with Python 3.11 and [oMLX 0.8.3](https://github.com/jundot/omlx/releases/tag/v0.8.3) in `/Applications`. You’ll also need the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) (`hf`) and about 32 GB of disk space for the two models. The [trained adapter](weights/STACK_A2.safetensors) is included in the repository.

**1. Get the project.** If you already have a copy, open its folder in Terminal and skip this step.

```sh
git clone https://github.com/phillyg17/project-megazord.git
cd project-megazord
```

**2. Download Gemma and Bolt.** Run these commands from the project folder. They use the versions listed in [checkpoints.json](checkpoints.json).

```sh
hf download google/gemma-4-E4B-it \
  --revision 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c --local-dir models/it
hf download nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 \
  --revision 45cdd367821cb229f1484dfa665954f738f710dc --local-dir models/bolt
```

**3. Start chatting.** The first line selects the MLX libraries bundled with oMLX. The script combines the models in memory and leaves the downloaded files unchanged.

```sh
PYTHONPATH=/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages \
  python3.11 -B scripts/chat_megazord.py --model STACK_A2 --temp 0.6
```

Use `/think` to toggle thinking, `/show` to show or hide the reasoning trace, `/clear` to reset the conversation and `/exit` to quit. To try the same prompt with unmodified Gemma, replace `STACK_A2` with `B0`. Use `--temp 0` for greedy decoding.

## How it works

1. **Start with Gemma.** We use the instruction-tuned [Gemma 4 E4B-IT](https://huggingface.co/google/gemma-4-E4B-it), which has 42 text decoder layers.
2. **Copy the middle layers.** We replace [226 groups of weights](reports/phase3/selected.json) in layers 14 through 27 with their counterparts from [Nemotron 3.5 Bolt E4B][bolt]. This step requires no training.
3. **Train two branches.** After layers 16 and 24, a small network learns how much to adjust the output for each token. We train only these [gated SwiGLU branches](scripts/phase4_arch.py) for one pass over 2,500 examples. Together they have [11,801,600 trainable parameters](reports/phase4/stage2/STACK_A2-training.json).

### Did the new design beat the alternatives?

With thinking off, STACK_A2 solved **151 of 257** MBPP problems. A similarly sized LoRA adapter on the same transferred model solved **140**. The transfer alone solved **152**, and unmodified Gemma solved **166**.

The [study plan](protocols/phase4_override_directive.md) required at least eight additional MBPP solves over Gemma and a statistically significant improvement. No trained variant met that bar, so the study retained Gemma as the baseline.

For the full experiment, follow the [weight analysis](reports/phase1/methods.md), [first layer swaps](reports/phase2/README.md), [layer selection](reports/phase3/README.md) and [final comparison](reports/phase4/stage2/results.md). The repository also includes the [PyTorch implementation](scripts/colab_arch_torch.py) and [CUDA training and evaluation script](scripts/colab_train_eval.py).

See the model cards for the terms that apply to the original [Gemma](https://huggingface.co/google/gemma-4-E4B-it) and [Bolt](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16#licenseterms-of-use) weights.
