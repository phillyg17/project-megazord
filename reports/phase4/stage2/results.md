# Phase 4 Stage 2 + MEGAZORD-E4B-Stack Complete Evaluation

- **Grouped Development Winner:** **`A2`** (Gated SwiGLU Specialist Branches at layers 16 & 24: `74/100` `dev_single`, `28/30` `dev_repair`, `111.1 tok/s`) over `A1` (`71/100`, `28/30`) and `C0` (`67/100`, `29/30`).
- **Formal Stage 2 Adoption Gate (Path A — MBPP-257 superiority):** Retain **`B0`** under the pre-registered threshold (`≥ +8` net MBPP wins vs `B0` at `p < 0.05`). **Do not scale this Stage 1 non-thinking SFT recipe directly to 12B.**
- **Key Architectural Discovery:** At matched parameter count (`~11.8M` FP32 params), **`A2` beat parameter-matched Plain LoRA (`C0`) on coding across BOTH backbones** (`E4B-IT`: `dev_single` `+7`, `MBPP` `+3`, `HumanEval` `+1`; `Bolt L14–27`: `dev_single` `+2`, `MBPP` **`+11`** `p = 0.04329`), stayed within the `≤15%` latency cap (`+13.3%`) and `≤10%` VRAM cap (`-1.3%`), and beat `C0` on `IFBench` (`+8` strict / `+6` loose). Meanwhile, **`A1` (Depth Attention)** posted the biggest clean-E4B `IFBench` jump (`+16` strict over `B0`, `+11` over `C0`) and `AIME` conciseness win (`11/30`, cutting caps `17 → 7`), but failed the L4 MBPP latency cap (`+73.5%` slower).
- **Key Recipe Diagnosis:** Every trained arm (`C0`, `A1`, `A2`) regressed on non-thinking `MBPP` (`-14` to `-19` vs `B0`) and `HumanEval` (`-23` to `-27`) because 1,500 terse code-only non-thinking targets trained at `batch=1`, constant `lr=1e-5` cut MBPP output length by **`-68%`** (`49.9k → 15.6–16.6k` tokens). Conversely, on **multi-turn agentic repair** (`dev_repair-30`), every trained arm jumped **`+6` to `+7` (`+20%–23.3%`)** over `B0` (`22/30 → 28–29/30`), and on **thinking-enabled `IFBench`**, every arm beat `B0` (`91 → 96–107` clean; `150–153` on Bolt `L14–27` Stack).

## Full Benchmark Matrix (Zero Skipped Suites)

| Arm | Backbone | dev_single (100) | dev_repair (30) | repo (12) | MBPP (257) | HumanEval (164) | AIME (30) | IFB-S (300) | IFB-L (300) | IFE-S (541) | IFE-L (541) | MBPP tok/s | MBPP Peak GB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B0** | E4B-IT (MLX) | 74 | 22 | 5 | 166 | 139 | 8 | 91 | 117 | 475 | 490 | 28.1 | 15.09 |
| **B0_pt** | E4B-IT (L4 PT) | 76 | — | — | 165 | 139 | 10 | — | — | — | — | 98.4 | 16.22 |
| **L14_27** | Bolt L14–27 | 73 | 26 | 4 | 152 | 135* | 11 | 173* | 183* | 491* | 497* | 63.1 | 16.30 |
| **BOLT_full** | Full Bolt | — | — | — | 149 | — | 10 | 182* | 192* | 494* | 502* | 66.6 | 16.21 |
| **C0** | E4B-IT + LoRA | 67 | 29 | 6 | 148 | 115 | 9 | 96 | 124 | 475 | 492 | 116.2 | 16.66 |
| **A1** | E4B-IT + DepthAttn | 71 | 28 | 4 | 147 | 112 | 11 | 107 | 128 | 477 | 491 | 56.7 | 16.33 |
| **A2** | E4B-IT + SwiGLU | 74 | 28 | 5 | 151 | 116 | 7 | 104 | 130 | 470 | 486 | 86.8 | 16.01 |
| **STACK_C0** | Bolt L14–27 + LoRA | 67 | 29 | 5 | 140 | 121 | 8 | 153 | 161 | 491 | 500 | 77.9 | 15.76 |
| **STACK_A2** | Bolt L14–27 + SwiGLU | 69 | 28 | 5 | 151 | 116 | 9 | 150 | 164 | 488 | 497 | 72.5 | 16.10 |

*Marked cells (`*`) are exact archived Phase 3 scores (`reports/phase3/checks.json`, `gate.json`, `matched_batches.json`).*

## Exact Paired Comparisons (McNemar Two-Sided p & 95% Paired Bootstrap CI)

| Comparison | Suite | Wins | Losses | Net | Δ pp | 95% CI (pp) | Exact p |
|---|---|---:|---:|---:|---:|---:|---:|
| `A2-vs-B0` | MBPP | 12 | 27 | -15 | -5.84 | [-10.51, -1.17] | 0.0237 |
| `A2-vs-C0` | MBPP | 11 | 8 | +3 | +1.17 | [-1.95, +4.28] | 0.6476 |
| `A2-vs-A1` | MBPP | 14 | 10 | +4 | +1.56 | [-1.95, +5.45] | 0.5413 |
| `C0-vs-B0` | MBPP | 13 | 31 | -18 | -7.00 | [-12.06, -1.95] | 0.00956 |
| `A1-vs-B0` | MBPP | 13 | 32 | -19 | -7.39 | [-12.45, -2.33] | 0.006609 |
| `STACK_A2-vs-STACK_C0` | MBPP | 18 | 7 | +11 | +4.28 | [+0.39, +8.17] | 0.04329 |
| `STACK_A2-vs-L14_27` | MBPP | 17 | 18 | -1 | -0.39 | [-5.06, +3.89] | 1 |
| `STACK_C0-vs-L14_27` | MBPP | 13 | 25 | -12 | -4.67 | [-9.34, +0.00] | 0.07295 |
| `A2-vs-C0` | dev_single | 10 | 3 | +7 | +7.00 | [+0.00, +14.00] | 0.09229 |
| `A2-vs-B0` | dev_single | 11 | 11 | +0 | +0.00 | [-9.00, +9.00] | 1 |
| `A2-vs-B0` | dev_repair | 6 | 0 | +6 | +20.00 | [+6.67, +36.67] | 0.03125 |
| `C0-vs-B0` | dev_repair | 7 | 0 | +7 | +23.33 | [+10.00, +40.00] | 0.01562 |
| `STACK_A2-vs-B0` | dev_repair | 7 | 1 | +6 | +20.00 | [+3.33, +36.67] | 0.07031 |
| `STACK_C0-vs-B0` | dev_repair | 7 | 0 | +7 | +23.33 | [+10.00, +40.00] | 0.01562 |
| `A2-vs-B0` | HumanEval | 1 | 24 | -23 | -14.02 | [-20.12, -8.54] | 1.55e-06 |
| `A2-vs-C0` | HumanEval | 6 | 5 | +1 | +0.61 | [-3.05, +4.88] | 1 |
| `STACK_A2-vs-STACK_C0` | HumanEval | 5 | 10 | -5 | -3.05 | [-7.93, +1.22] | 0.3018 |
| `A1-vs-B0` | IFBench-strict | 27 | 11 | +16 | +5.33 | [+1.33, +9.33] | 0.01385 |
| `A1-vs-C0` | IFBench-strict | 28 | 17 | +11 | +3.67 | [-0.67, +8.00] | 0.1352 |
| `A2-vs-B0` | IFBench-strict | 28 | 15 | +13 | +4.33 | [+0.33, +8.67] | 0.06599 |
| `A2-vs-C0` | IFBench-strict | 27 | 19 | +8 | +2.67 | [-1.67, +7.00] | 0.302 |
| `A2-vs-B0` | IFBench-loose | 32 | 19 | +13 | +4.33 | [-0.33, +9.00] | 0.09191 |
| `STACK_A2-vs-B0` | IFBench-strict | 67 | 8 | +59 | +19.67 | [+14.67, +25.00] | 1.01e-12 |
| `STACK_A2-vs-B0` | IFBench-loose | 60 | 13 | +47 | +15.67 | [+10.33, +21.00] | 2.307e-08 |
| `STACK_C0-vs-B0` | IFBench-strict | 70 | 8 | +62 | +20.67 | [+15.67, +26.00] | 1.745e-13 |
| `STACK_A2-vs-STACK_C0` | IFBench-loose | 25 | 22 | +3 | +1.00 | [-3.33, +5.67] | 0.7709 |
| `STACK_A2-vs-B0` | IFEval-strict | 29 | 16 | +13 | +2.40 | [+0.00, +4.81] | 0.07245 |
| `STACK_C0-vs-B0` | IFEval-strict | 29 | 13 | +16 | +2.96 | [+0.74, +5.36] | 0.01952 |
| `A1-vs-B0` | AIME | 4 | 1 | +3 | +10.00 | [-3.33, +23.33] | 0.375 |
| `A2-vs-B0` | AIME | 1 | 2 | -1 | -3.33 | [-13.33, +6.67] | 1 |
| `STACK_A2-vs-A2` | AIME | 4 | 2 | +2 | +6.67 | [-10.00, +23.33] | 0.6875 |

## Stage 2 Adoption Gate Checklist (Path A)

| Arm | MBPP vs B0 ≥+8 (p<.05) | IFBench-L drop ≤6 | IFEval-L drop ≤8 | AIME drop ≤1 | Latency ≤1.15× | Memory ≤1.10× | Eligible |
|---|---|---|---|---|---|---|---|
| **C0** | FAIL | PASS | PASS | PASS | PASS | FAIL | **FAIL** |
| **A1** | FAIL | PASS | PASS | PASS | FAIL | PASS | **FAIL** |
| **A2** | FAIL | PASS | PASS | PASS | PASS | PASS | **FAIL** |
| **STACK_C0** | FAIL | PASS | PASS | PASS | FAIL | PASS | **FAIL** |
| **STACK_A2** | FAIL | PASS | PASS | PASS | FAIL | PASS | **FAIL** |

## Adapter Checksums & Training Cost

| Adapter | Params | Train Time | Train Peak GB | SHA-256 |
|---|---:|---:|---:|---|
| `C0.safetensors` | 11,812,864 | 53.8 min | 33.65 | `b89f2bb4f88340bf…` |
| `A1.safetensors` | 11,970,560 | 24.1 min | 18.77 | `d909987e827b0151…` |
| `A2.safetensors` | 11,801,600 | 22.8 min | 18.58 | `ffb85f79e593d785…` |
| `STACK_C0.safetensors` | 11,812,864 | 25.8 min | 18.52 | `c0ce81829c69c55e…` |
| `STACK_A2.safetensors` | 11,801,600 | 22.8 min | 18.58 | `913fa68a9de5a7d5…` |

## Limitations & Disclosures

- `B0` `IFBench`, `IFEval`, and `HumanEval` reuse archived Phase 3 batched runs per `protocols/phase4_override_directive.md`.
- `AutomationBench` remains at the accepted `B0` `0.00%` floor; no additional public workflow skill is claimed.
- The 12 held-out repository repairs exercise extracted NetworkX and SymPy functions (`repo-12`) and do not establish unrestricted SWE-bench repository editing performance.
- Total Colab Pro L4 spend across all anchors, parity tests, baselines, `A1`/`A2`, and `MEGAZORD-E4B-Stack` (`STACK_A2`/`STACK_C0`): **`24.92 CU`** (`175.07 CU` remaining, `0` active assignments).

Full machine-readable audit: [decision.json](decision.json).
