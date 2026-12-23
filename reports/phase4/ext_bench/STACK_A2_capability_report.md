# `STACK_A2` (`MEGAZORD-E4B-Stack`) Full Capability Report

**Model:** Frozen `google/gemma-4-E4B-it` (BF16) + 226 active `NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` tensors in layers `14–27` (`reports/phase3/selected.json`) + `A2` Gated SwiGLU Specialist Branches at layers `16` and `24` (`11,801,600` FP32 params, `models/phase4/stage2/STACK_A2.safetensors`, SHA-256 `913fa68a9de5a7d5…`).

**Evaluation Policy:** BF16 greedy decoding, native `enable_thinking=True` (except `dev_repair`/`repo` multi-turn tool repair), zero skipped problems, zero post-hoc cherry-picking.

---

## Complete Capability Scorecard vs. Base & Competition

| Benchmark | `STACK_A2` (Ours, `~4.5B` active) | `Gemma 4 E4B-IT` Base | `Qwen 3.5-4B` *(pub.)* | `Ling 3.0 Tiny` *(pub.)* | `Qwen 3.5-9B` *(pub.)* | `Gemma 4 12B-IT` *(pub., next target)* |
|---|---:|---:|---:|---:|---:|---:|
| **`AIME 2026`** *(32K cap, 0 caps)* | **`50.0%`** (`15/30`) | `42.5%` *(pub.)* | `~26–35%+` | — | `~92.5%` | `77.5%` |
| **`MATH-500`** *(8K cap, 12 caps)* | **`91.2%`** (`456/500`) | — | — | — | — | — |
| **`LiveCodeBench v6`** *(454 std, 16K cap)* | **`54.6%`** (`248/454`) | `52.0%` *(pub.)* | `55.8%` | *lower tier* | `65.6%` | `72.0%` |
| **`HumanEval-164`** *(8K cap, 0 caps)* | **`93.9%`** (`154/164`) | `96.3%` *(local B0)* | `82.3–87.8%` | `~79.3%` *(HE+)* | `88.3–93.9%` | — |
| **`MBPP-257`** *(8K cap, 0 caps)* | **`62.6%`** (`161/257`) | `65.4%` *(local B0)* | `~70%` | — | `~70–84%` | — |
| **`IFEval-541`** *(4K cap, 1 cap)* | **`90.2%` S / `91.9%` L** | `87.8% S / 90.6% L` *(local)* | `89.8–91.5%` | — | `~91.5%` | `97.2%` |
| **`IFBench-300`** *(4K cap, 2 caps)* | **`50.0%` S / `54.7%` L** | `30.3% S / 39.0% L` *(local)* | `~59–69%` | `~63.6%` | — | `74.0%` |
| **`dev_repair-30`** *(multi-turn tools)* | **`93.3%`** (`28/30`) | `73.3%` (`22/30`) *(local)* | — | — | — | — |

---

## Detailed Breakdown of New External Benchmarks

### 1. `AIME 2026` (`30` problems, `cap=32,768`, M1 Max `0 CU`)
- **Result:** **`15 / 30` (`50.0%`)** — `+7.5 pp` above Google's published `Gemma 4 E4B-IT` card (`42.5%`) and `+20.0 pp` above the 4K-capped run (`9/30`).
- **Efficiency:** `0` capped, `0` empty stops, `4,288` avg tokens, `99.8 tok/s` (`21.5 min`), `18.97 GB` peak RAM.
- **Artifact:** [STACK_A2-AIME32K-gen.json](STACK_A2-AIME32K-gen.json)

### 2. `MATH-500` (`500` problems, `cap=8,192`, Colab L4 `14.32 CU`)
- **Result:** **`456 / 500` (`91.2%`)** (`avg_tok = 2,066`, `12` capped, `0` missing `\boxed{}` — audited with full LaTeX/SymPy equivalence).
- **By Difficulty Level:**
  - Level 1: `42/43` (`97.7%`)
  - Level 2: `87/90` (`96.7%`)
  - Level 3: `102/105` (`97.1%`)
  - Level 4: `116/128` (`90.6%`)
  - Level 5: `109/134` (`81.3%`)
- **Artifact:** [STACK_A2-MATH500.json](STACK_A2-MATH500.json)

### 3. `LiveCodeBench v6` (`2024-08-01..2025-05-01`, `454` problems, `cap=16,384`, M1 Max `0 CU`)
- **Result:** **`248 / 454` (`54.6%`)** — `+2.6 pp` above published `Gemma 4 E4B-IT` (`52.0%`), within `1.2 pp` of `Qwen 3.5-4B` (`55.8%`).
- **2025 v6-only subset (`182` problems, `≥2025-01-04`):** `95 / 182` (`52.2%`).
- **By Difficulty:**
  - Easy: **`107 / 110` (`97.3%`)**
  - Medium: **`95 / 141` (`67.4%`)**
  - Hard: **`46 / 203` (`22.7%`)**
- **Efficiency:** `3,334,590` tokens (`avg_tok = 7,345`), `44` capped at `16,384`, `140.7 tok/s`, `37.50 GB` peak RAM.
- **Artifact:** [STACK_A2-LCBv6.json](STACK_A2-LCBv6.json)

---

## Compute Accounting
- **Colab Pro remaining balance:** **`160.75 / 199.99 CU`** (`Active assignments: 0`, `Usage rate: 0.00/hr`).
- **Total spend across all of Phase 4 + `STACK_A2` external benchmarking:** `39.24 CU` (`24.92 CU` Phase 4 + `14.32 CU` `MATH-500`), preserving **>80% of your compute pool** for `Gemma 4 12B`.
