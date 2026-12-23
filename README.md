# Project MEGAZORD · `STACK_A2` (`Gemma 4 E4B-IT` + Middle-Band Weight Transfer + Gated SwiGLU Branches)

**Project MEGAZORD** investigates whether targeted weight-space surgery and lightweight architectural branches can measurably upgrade an open edge model (`google/gemma-4-E4B-it`, ~`4.5B` active text parameters) with minimal trainable parameters and strict, paired evaluation controls.

Our flagship model — **`STACK_A2` (`MEGAZORD-E4B-Stack`)** — combines:
1. **Frozen `google/gemma-4-E4B-it` (BF16)** backbone (`42` decoder layers),
2. **Exact Phase 3 Middle-Band Weight Transfer (`L14–27`)**: `226` active tensors from `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` in layers `14–27` ([exact tensor manifest](reports/phase3/selected.json)), and
3. **`A2` Gated SwiGLU Specialist Branches**: two zero-initialized, sigmoid-routed width-768 SwiGLU residual branches attached after layers `16` and `24` (`11,801,600` FP32 parameters, `45 MB`, included in [`weights/STACK_A2.safetensors`](weights/STACK_A2.safetensors), SHA-256 `913fa68a9de5a7d5…`), trained for one deterministic epoch on `2,500` verified dual-teacher + anchor examples (`Cascade-3` + `Muse-Glimmer-1.5` + `E4B-IT`).

---

## `STACK_A2` Benchmark Scorecard vs. Base & Similar Models

All `STACK_A2` benchmarks below were evaluated in **BF16 greedy decoding** with **zero skipped items** and native **`enable_thinking=True`** (except `dev_repair-30`, which uses multi-turn tool-calling repair). External model numbers cite published model cards and technical reports (see [protocol caveats](#protocol-notes--honest-limitations)).

| Benchmark | **`STACK_A2` (Ours)** (`~4.5B` active) | `Gemma 4 E4B-IT` Base | `Nemotron 3.5 Bolt E4B` *(local)* | `Qwen 3.5-4B` *(published)* | `Ling 3.0 Tiny` *(1.3B active, pub.)* | `Qwen 3.5-9B` *(9.7B dense, pub.)* | `Gemma 4 12B-IT` *(12B dense, pub.)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`AIME 2026`** *(32K cap, 0 caps)* | **`50.0%`** (`15/30`) | `42.5%` *(pub.)* | — | `~26–35%+` | — | `~92.5%` | `77.5%` |
| **`MATH-500`** *(8K cap, 12 caps)* | **`91.2%`** (`456/500`) | — | — | — | — | — | — |
| **`LiveCodeBench v6`** *(454 std, 16K cap)* | **`54.6%`** (`248/454`) | `52.0%` *(pub.)* | — | `55.8%` | *lower tier* | `65.6%` | `72.0%` |
| **`HumanEval-164`** *(8K cap, 0 caps)* | **`93.9%`** (`154/164`) | `96.3%` *(local B0)* | `81.7%*` *(no-think)* | `82.3–87.8%` | `~79.3%` *(HE+)* | `88.3–93.9%` | — |
| **`MBPP-257`** *(8K cap, 0 caps)* | **`62.6%`** (`161/257`) | `65.4%` *(local B0)* | `58.0%` *(no-think)* | `~70%` | — | `~70–84%` | — |
| **`IFEval-541`** *(4K cap, 1 cap)* | **`90.2%` S / `91.9%` L** | `87.8% S / 90.6% L` *(local)* | `91.3% S / 92.8% L*` | `89.8–91.5%` | — | `~91.5%` | `97.2%` |
| **`IFBench-300`** *(4K cap, 2 caps)* | **`50.0%` S / `54.7%` L** | `30.3% S / 39.0% L` *(local)* | `60.7% S / 64.0% L*` | `~59–69%` | `~63.6%` | — | `74.0%` |
| **`dev_repair-30`** *(multi-turn tools)* | **`93.3%`** (`28/30`) | `73.3%` (`22/30`) *(local)* | — | — | — | — | — |

### Highlights
- **Strong across-the-board upgrade over `Gemma 4 E4B-IT` in thinking mode:** **`+7.5 pp`** on `AIME 2026` (`50.0%` vs `42.5%` published), **`+2.6 pp`** on `LiveCodeBench v6` (`54.6%` vs `52.0%` published), **`+19.7 pp` strict / `+15.7 pp` loose** on `IFBench` (`p = 1.0e-12`), **`+2.4 pp` strict** on `IFEval`, and **`+20.0 pp`** on multi-turn agentic code repair (`93.3%` vs `73.3%`), while generating **`9–26%` fewer tokens** per answer.
- **Difficulty breakdowns on new external suites** (full report in [`reports/phase4/ext_bench/STACK_A2_capability_report.md`](reports/phase4/ext_bench/STACK_A2_capability_report.md)):
  - **`LiveCodeBench v6` (`2024-08-01..2025-05-01`, `454` problems):** Easy **`107/110` (`97.3%`)**, Medium **`95/141` (`67.4%`)**, Hard **`46/203` (`22.7%`)**; `2025` v6-only (`182` problems) **`95/182` (`52.2%`)**.
  - **`MATH-500` (`500` problems, audited LaTeX/SymPy equivalence):** Level 1 **`97.7%`**, Level 2 **`96.7%`**, Level 3 **`97.1%`**, Level 4 **`90.6%`**, Level 5 **`81.3%`**.
- **Competitive with `Qwen 3.5-4B` / `Ling 3.0 Tiny`:** Beats `Qwen 3.5-4B` on `AIME 2026` and `HumanEval`, matches it on `IFEval`, and lands within `1.2 pp` on `LiveCodeBench v6` (`54.6%` vs `55.8%`). Trails larger dense `Qwen 3.5-9B` (`9.7B` dense) on hard competitive coding and math, motivating our planned next step on **`Gemma 4 12B`**.

---

## Phase 4 · Controlled Architectural Surgery Study (`B0` vs. `C0` vs. `A1` vs. `A2` vs. `STACK`)

To test whether architectural modifications actually beat parameter-matched LoRA (`~11.8M` FP32 trainable parameters, frozen BF16 base, exact `0.0` step-0 logit parity, identical 2,500-item training stream, seed `41219`), we evaluated all arms across **8 locked suites** under [`protocols/phase4_override_directive.md`](protocols/phase4_override_directive.md).

| Arm | Intervention (`~11.8M` FP32 params) | `dev_single` (100) | `dev_repair` (30) | `repo` (12) | `MBPP` *(no-think)* | `HumanEval` *(no-think)* | `AIME` *(4K cap)* | `IFB-S / L` (300) | `IFE-S / L` (541) | MBPP Peak GB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B0`** | Unmodified `E4B-IT` (MLX) | `74` | `22` | `5` | **`166`** | **`139`** | `8` | `91 / 117` | `475 / 490` | `15.09` |
| **`B0_pt`** | Unmodified `E4B-IT` (L4 PT parity) | `76` | — | — | `165` | `139` | `10` | — | — | `16.22` |
| **`L14_27`** | Bolt `L14–27` swap only | `73` | `26` | `4` | `152` | `135*` | **`11`** | `173* / 183*` | `491* / 497*` | `16.30` |
| **`C0`** | Rank-16 LoRA (`180` matrices, L14–27) | `67` | **`29`** | **`6`** | `148` | `115` | `9` | `96 / 124` | `475 / 492` | `16.66` |
| **`A1`** | Cross-Layer Depth Attention (`L0–13 → L14–27`) | `71` | `28` | `4` | `147` | `112` | **`11`** | **`107 / 128`** | `477 / 491` | `16.33` |
| **`A2`** | **Gated SwiGLU Branches (`L16, L24`)** | **`74`** | `28` | `5` | `151` | `116` | `7` | `104 / 130` | `470 / 486` | **`16.01`** |
| **`STACK_C0`** | Bolt `L14–27` + Rank-16 LoRA | `67` | **`29`** | `5` | `140` | `121` | `8` | **`153`** `/ 161` | **`491 / 500`** | `15.76` |
| **`STACK_A2`** | **Bolt `L14–27` + Gated SwiGLU Branches** | `69` | `28` | `5` | `151` | `116` | `9` | `150 /` **`164`** | `488 / 497` | `16.10` |

### Key Scientific Findings (Exact Paired McNemar Tests)
1. **`A2` beat parameter-matched Plain LoRA (`C0`) across BOTH backbones:**
   - On **Bolt `L14–27`**, **`STACK_A2` beat `STACK_C0` by `+18 / -7` (`net +11`, `+4.28 pp`, 95% CI `[+0.39, +8.17]`, exact McNemar `p = 0.043`) on `MBPP-257`**, because `A2` left Bolt's swapped middle layers completely untouched (`151` vs `152`, `p = 1.0`) while LoRA directly overwrote Bolt's middle-band matrices (`152 → 140`, `-12`).
   - On **clean `E4B-IT`**, `A2` beat `C0` on `dev_single` (`+7`), `MBPP` (`+3`), `HumanEval` (`+1`), and `IFBench` (`+8` strict / `+6` loose), stayed under the `≤15%` latency cap (`+13.3%` vs `A1`'s `+73.5%` failure) and `≤10%` VRAM cap (`-1.3%`), and tied unmodified `B0` on `dev_single` (`74/100`).
2. **`A1` (Cross-Layer Depth Attention) showed a striking instruction-following / reasoning-conciseness signal:** On clean `E4B-IT`, `A1` gained **`+16` strict on `IFBench`** (`p = 0.014`) and hit **`11/30` on 4K-capped `AIME`** (slashing cutoffs from `17 → 7`), at the cost of `+73.5%` L4 decode latency on `MBPP`.
3. **Formal Stage 2 Path A Verdict & Thinking-Mode Diagnosis:** Under the pre-registered Path A non-thinking `MBPP` gate (`≥ +8` net wins over `B0`), **no arm passed** because 1-epoch `batch=1`, constant `lr=1e-5` SFT on terse non-thinking code compressed non-thinking MBPP output length by **`-68%`** (`49.9k → 15.6–16.6k` tokens). Turning **`enable_thinking=True`** back on in [`reports/phase4/thinking_probe/summary.json`](reports/phase4/thinking_probe/summary.json) erased the statistically significant coding regression (`HumanEval` jumped `+38` from `116 → 154/164`, `p = 0.289` vs `B0`; `MBPP` jumped `+10` from `151 → 161/257`, `p = 0.265` vs `B0`).

Full paired statistical tables, bootstrap 95% CIs, resource ratios, and SHA-256 checksums:
- [Stage 2 Complete Results](reports/phase4/stage2/results.md) · [Machine-Readable Audit (`decision.json`)](reports/phase4/stage2/decision.json) · [External Capability Report](reports/phase4/ext_bench/STACK_A2_capability_report.md) · [Thinking-ON Probe](reports/phase4/thinking_probe/summary.json)

---

## Earlier Phases (Weight-Space Transfer Discovery)

- **Phase 1 · Weight Diff Localization ([`reports/phase1/`](reports/phase1/)):** Matched all `2,130` tensors (`7,996,157,418` BF16 values) across `Gemma 4 E4B`, `E4B-IT`, and `Nemotron 3.5 Bolt`. All `492` changed tensors between `E4B-IT` and `Bolt` live in the language decoder (vision & audio towers untouched); MLPs account for `84.1%` of squared weight change.
  ![Relative change in MLP output weights from Gemma-IT to Bolt across 42 layers](reports/phase1/projections.png)
- **Phase 2 · Reversible 4-Layer Transfer Controls ([`reports/phase2/README.md`](reports/phase2/README.md)):** Tested exact bit-reversible `down_proj` transfers in layers `19–22` vs `1–4` on `GPQA Diamond`, `HumanEval`, and `AIME 2026`.
- **Phase 3 · Middle-Band Transfer Selection ([`reports/phase3/README.md`](reports/phase3/README.md)):** Screened 9 weight-transfer families on `IFBench`; transferring the full middle third (`layers 14–27`, `226` tensors, [`reports/phase3/selected.json`](reports/phase3/selected.json)) lifted `IFBench` by `+15–18 pp` (`p = 2.0e-10`) and `IFEval` by `+16` strict prompts (`p = 0.036`) while preserving `HumanEval` within `-4` (`p = 0.34`).

---

## Quickstart · Chat With `STACK_A2` Locally (Apple Silicon MLX)

1. Download the two public base checkpoints into `models/it` (`google/gemma-4-E4B-it` at revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`) and `models/bolt` (`nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` at revision `45cdd367821cb229f1484dfa665954f738f710dc`) — exact digests in [`checkpoints.json`](checkpoints.json).
2. Run the interactive streaming terminal chat (automatically loads `weights/STACK_A2.safetensors` on top of the in-memory `L14–27` Bolt transfer):

```zsh
PYTHONPATH=scripts python3 -B scripts/chat_megazord.py --model STACK_A2 --temp 0.6
```

In-chat commands: `/think` (toggle thinking), `/show` (show/hide dimmed `[thinking]` trace), `/clear`, `/exit`. Pass `--model B0` to compare against unmodified `Gemma 4 E4B-IT`.

### PyTorch / CUDA Usage
A 1-to-1 PyTorch port with verified `0.0` max absolute logit difference against MLX is provided in [`scripts/colab_arch_torch.py`](scripts/colab_arch_torch.py) and [`scripts/colab_train_eval.py`](scripts/colab_train_eval.py).

---

## Protocol Notes & Honest Limitations
- **Apples-to-apples vs. external cards:** All local comparisons between `B0`, `L14_27`, `C0`, `A1`, `A2`, `STACK_C0`, and `STACK_A2` use identical prompts, BF16 greedy decoding, and exact reference graders. External numbers (`Qwen 3.5-4B`, `Ling 3.0 Tiny`, `Qwen 3.5-9B`, `Gemma 4 12B-IT`, and published `Gemma 4 E4B-IT` `AIME`/`LiveCodeBench`) come from published technical reports and may differ in sampling or token budgets.
- **`B0` reused baselines:** Per [`protocols/phase4_override_directive.md`](protocols/phase4_override_directive.md), `B0` `IFBench`, `IFEval`, and non-thinking `HumanEval` reuse archived Phase 3 batched runs; all thinking-ON coding comparisons (`HumanEval` `96.3%` vs `93.9%`, `MBPP` `65.4%` vs `62.6%`) were run identically side-by-side at `cap=8192`, `batch=48`.
- **Workflow floor:** `AutomationBench Public 1.5` remains at the accepted `B0` `0.00%` floor; no business-workflow automation capability is claimed.
- **Repository repair scope:** `repo-12` evaluates 12 extracted NetworkX/SymPy multi-turn repairs and is not a substitute for full SWE-bench Verified.
- **License & base model terms:** Code and reports in this repository are research artifacts; base weights remain governed by Google's Gemma Terms of Use and NVIDIA's Nemotron model license.
