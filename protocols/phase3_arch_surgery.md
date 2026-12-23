# Phase 4 Execution Plan · Targeted Architectural Surgery & Cross-Family Distillation (E4B Prototype → Gemma 4 12B-IT)

> **Status:** Locked execution specification (updated after incorporating Astra’s architectural, statistical, and verification review in [phase3_arch_surgery_review.md](phase3_arch_surgery_review.md)).  
> **Active Override (2026-12-20):** See [phase4_override_directive.md](phase4_override_directive.md) — Step 0 checks are PASSED, AutomationBench Public 1.5 is closed at its documented `0.00%` baseline floor, and execution proceeds directly to single-pass `B0` `MBPP-257` baseline → Stage 1 dataset generation → Stage 2 training (`C0` vs `A1` vs `A2`).  
> **Directory isolation:** All new manifests, training runs, and evaluation reports from this plan live under **`reports/phase4/`** so the completed Phase 3 bisection study in [`reports/phase3/`](../reports/phase3/README.md) remains untouched and reproducible.

---

## Goal

Go beyond commodity LoRA fine-tuning by making a **verifiable architectural modification** to a pretrained model’s forward computational graph—using **function-preserving (identity) initialization** and **frozen-backbone execution-verified distillation** from complementary coding/agentic teachers—and proving it **beats or strictly Pareto-dominates a parameter-matched plain LoRA trained on the exact same data**.

**Strategy (E4B Prototype → 12B Scale):** Prototype and validate the architecture first on **`google/gemma-4-E4B-it`** (already local in `models/it`), enforce an unambiguous promotion gate, and port **only the winning architecture** onto **`google/gemma-4-12B-it`** (`48` layers, `0` shared K/V layers, no per-layer input embeddings). Everything runs locally on the **64 GB Apple M1 Max (`$0` cloud spend)**. *(Note: E4B speedup and 12B training-memory fit are working estimates to be measured directly before committing to full runs.)*

---

## Evidence Base from Completed Phase 3 (`reports/phase3/`)

- **Stage 0 Gate — PASSED (`reports/phase3/gate.json`):** Full Bolt beat `Gemma 4 E4B-IT` on thinking-mode **IFBench** by **`+25.00 pp` loose** (`39.0% → 64.0%`, `p = 7.58e-17`) and **`+30.33 pp` strict** (`30.3% → 60.7%`, `p = 3.00e-22`), plus **`+3.51 pp`** on IFEval strict.
- **Stage 1A Bisection — COMPLETED (`reports/phase3/transfers.json`, `matched_batches.json`, `checks.json`):**
  - Replacing active weights in **`layers 14–27`** (tensors spanning `16.49%` of the checkpoint; `6.43%` of stored values) raised locked 100-prompt IFBench holdout from **`50/100 → 65/100` (`+15.00 pp`, `p = 0.000275`; matched-queue `+16.00 pp`, `p = 0.000402`; strict `38% → 60%`)**, recovering **`15/19` (`79%`)** of Bolt’s additional correct holdout answers (`88%` descriptively across all 300 prompts including selection data). It also generalized to full **IFEval (`+2.96 pp`, `p = 0.0365`)** while cutting output tokens **`-26.6%`**. Non-thinking HumanEval shifted `139/164 → 135/164` (`-2.44 pp`, `p = 0.344` NS).
- **Important Mechanistic Caveats (Placement Hypothesis Only):**
  - Phase 3 showed `layers 14–27` were *sufficient* to transfer a large instruction-following gain; it did **not** isolate coding ability, prove early/late layers are inactive, or prove attention + MLP changes are jointly necessary (attention-only and MLP-only spanned the decoder, and sliding vs. global changed `35` vs. `7` blocks).
  - **E4B K/V-sharing confound:** In `Gemma 4 E4B-IT`, layers `24–41` reuse K/V from layers `22` (sliding) and `23` (global), both inside `14–27`—giving `14–27` a direct path into the entire tail. `Gemma 4 12B-IT` has **`48` layers, `0` shared K/V layers, and no per-layer input embeddings**. Accordingly, `layers 14–27` (E4B) and `layers 16–31` (12B) are treated strictly as a **placement hypothesis** that must be revalidated on `12B` before making any scaling claim.

---

## Step 0 · Pre-Training Baseline Checks & Smoke Validation (`reports/phase4/prechecks/`)

Execute these checks **before** generating bulk teacher data or running full training:

1. **Baseline Check 1 — AutomationBench Public 1.5 (`30` tasks, `toolset=api`, `max_steps=50`):**
   - Compare `Gemma 4 E4B-IT`, `Layers 14–27`, and `Full Bolt` under identical decoding settings using the local harness (`../lfm3_long_context/third_party/AutomationBench`), reporting both mean `partial_credit` and strict `task_completed_correctly`.
2. **Baseline Check 2 — Multi-Depth Long-Context Preservation:**
   - Compare all three models (`E4B-IT`, `Layers 14–27`, `Full Bolt`) on matched retrieval and multi-query tasks across multiple needle depths at total lengths up to **`65,536`** (Full Bolt’s configured context limit).
   - Compare `E4B-IT` vs. `Layers 14–27` at **`98,304`** and near **`131,072`** (with output token room reserved) across multiple depths. Never infer context preservation from a single prompt.
3. **Training-Graph & Memory Smoke Test (`C0`, `A1`, `A2`):**
   - Run automated unit tests verifying exact step-0 parity (`max_abs_logit_diff == 0.0` on **both prefill and KV-cached decode** under identical kernels), nonzero output-projection gradient at step 1, nonzero upstream + router gradients at step 2+, and measured peak unified memory & step latency at the target maximum sequence length on non-benchmark examples.
4. **Teacher Pilot (`~50` disjoint tasks per teacher, sequential):**
   - Run `Cascade-3` and `Muse-Glimmer-1.5` sequentially on ~50 non-benchmark tasks to verify accepted examples/hour, peak RAM, retry rate, Gemma tool-call translation validity, and clean-snapshot replay pass rate before committing to full dataset generation.

---

## Stage 1 · Execution-Verified Dual-Teacher Distillation Dataset (`reports/phase4/dataset_manifest.json`)

### 1. Locked Local Teachers (Stored in git-ignored `models/teachers/`)
Run sequentially on the 64 GB M1 Max (both sit 100% resident in unified memory with headroom for parallel slots):
- **Teacher 1 (Fast bulk agentic/SWE) — `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`** (`30B` MoE / `3B` active, Hybrid Mamba-2 + Transformer; OpenMDW v1.1): target **`Q6_K` (`~25 GB`)** (or verified equivalent MLX/GGUF quant). Explicitly log & pin its reasoning-retention config (note: retains prior-turn reasoning by default).
- **Teacher 2 (Compact-reasoning / Apache 2.0) — `meta-models/Muse-Glimmer-1.5-30B`** (`29.6B` dense, Apache 2.0; DeepSWE v1.1 `74.1%`, Terminal-Bench 4.1 `34.9%`, concise traces): target **`unsloth/Muse-Glimmer-1.5-30B-GGUF` (`UD-Q4_K_XL`, `~18–19 GB`)** or **`ggml-org/Muse-Glimmer-1.5-30B-GGUF` (`Q6_K`, `~25 GB`)**. Explicitly log & pin reasoning effort (note: defaults to `xhigh`; test `high` vs. `xhigh` in Step 0 pilot to keep trajectories compact).
- Pin exact repo IDs, quantizations, file SHA-256 digests, inference runtime build, chat templates, decoding params, and data/license terms in `reports/phase4/dataset_manifest.json`.

### 2. Target Mixture & Format / Loss-Masking Policy
- **Single-turn coding (`1,500–2,000` passing items):** Python algorithmic/engineering tasks (e.g., APPS-train / CodeContests-train / OSS-Instruct).
- **Multi-turn agentic coding trajectories (`500–1,000` passing trajectories, `2–8` turns):** Inspect files → run tests → read traceback → edit/patch → re-run tests.
- **Anchor replay (`500` items):** Self-distilled completions from the **exact starting student model** (`E4B-IT` for the primary study) on general IF/chat prompts disjoint from IFEval/IFBench, preserving formatting and native behavior.
- **Formatting & Loss Masking (Mandatory):**
  - Query each teacher with its own native chat template.
  - Retain verified final assistant answers and verified tool calls; translate tool calls into Gemma-IT’s native tool-call format.
  - **Mask prompt tokens, tool-result tokens, and foreign teacher private-reasoning tokens from the cross-entropy loss** so the student learns verified actions/solutions without inheriting incompatible teacher-specific `<think>` conventions or reasoning bloat.

### 3. Disposable-Workspace Replay Verification (Mandatory)
- Because `scripts/isolated_check.py` denies file writes and subprocesses, single-turn Python tasks may reuse `isolated_check.py`, while multi-file agentic tasks **must** run in a separate disposable-workspace runner (isolated temporary directory per task, controlled writes inside workspace, immutable test files, trusted host-side test runner; host sandbox preserved).
- **Clean-snapshot replay rule:** Never accept a trajectory on the final file alone. Replay every recorded tool action from the clean initial snapshot, regenerate tool observations, and verify **both**:
  1. The unpatched snapshot **fails** the target test, AND
  2. The patched snapshot **passes** the target test and the full regression suite.

### 4. Leakage Prevention & Grouped Splits
- Group and split `train / dev` by **repository, problem family, and near-duplicate cluster** *before* generating variants or teacher retries.
- Scan all prompts, code, tests, and generated trajectories against the locked benchmark suites (`MBPP-sanitized`, `HumanEval`, `LiveCodeBench`, `AutomationBench`, `SWE-bench`, `IFEval`, `IFBench`, `GPQA`, `AIME 2026`, and the held-out repo-repair set). Log exact scan criteria and every removed item in `reports/phase4/dataset_manifest.json` (acknowledging that automated scans cannot mathematically certify zero semantic overlap).
- **Held-out agentic coding split:** Hold out a disjoint repository/problem-family subset of multi-file repair tasks as a dedicated agentic-coding test split (using `AutomationBench Public 1.5` as an independent business-workflow tool-use guard rather than the sole claim of agentic coding).

---

## Stage 2 · Parameter-Matched Architectural Surgery vs. Plain LoRA (`Gemma 4 E4B-IT`)

### 1. Locked Student & Design Rules
- **Primary portable architecture study:** All four arms (`B0`, `C0`, `A1`, `A2`) start from **unmodified `google/gemma-4-E4B-it`**, freeze **100%** of base weights, share the exact same `E4B-IT` anchor replay, and measure retention against `E4B-IT`.
- *(Optional follow-up — never mixed into the primary table:)* To build an upgraded `E4B` MEGAZORD checkpoint, repeat ONLY the winning architecture + matched `C0` on the same frozen `E4B-IT + Bolt layers 14–27` base, using the untrained `layers 14–27` transfer as both baseline and anchor source.
- **Preserve the original graph:** Add architectural branches strictly as parallel residual side-branches without renumbering original layers, modifying K/V producers (`layers 22–23`), or inserting new per-layer input embedding slots.

### 2. Exact Parameter-Matched Arms (~11.8M Trainable Params, Verified Against `reports/phase1/tensors.csv`)
All counts assume no biases, no trainable normalizations, and no extra hidden parameters:

| Arm | Exact Architecture & Placement | Trainable Params | Δ vs `C0` | Initialization & Gradient Rule |
|---|---|---:|---:|---|
| **`B0` (Base)** | Unmodified `google/gemma-4-E4B-it` | `0` | — | Reference |
| **`C0` (Control)** | **Rank-16 Plain LoRA** on every *active* `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` in `layers 14–27` (omitting unused `k_proj`/`v_proj` on layers `24–27`, which reuse K/V from `22`/`23`) | **`11,812,864`** | `0.00%` | Standard LoRA init (`A` nonzero, `B = 0`) |
| **`A1` (Middle-Band Cross-Layer Depth Attention)** | `14` token-local routers (one per target layer `14–27`), each mapping width `2,560 → 14` scores over same-token early hidden states (`layers 0–13`), softmax-mixing those `14` states, and applying a `2,560 → 160 → 2,560` residual bottleneck branch added onto the untouched residual stream | **`11,970,560`** | **`+1.33%`** | Original residual intact; router finite/uniform; down-proj `2,560 → 160` nonzero; **up-proj `160 → 2,560` initialized to `0.0`** |
| **`A2` (Middle-Band Gated SwiGLU Specialist Branches)** | `2` gated SwiGLU residual branches (hidden width `768`) attached as pure residual side-branches **after layers `16` and `24`**, each with a `2,560 → 1` scalar gate router | **`11,801,600`** | **`-0.10%`** | Original residual intact; `gate_proj` & `up_proj` nonzero; router gate initialized **open & finite** (e.g., `sigmoid(0) = 0.5`, NOT `0.0`); **only `down_proj` initialized to `0.0`** |

*(Compute honesty rule: A continuous dense gate in `A2` does **not** save compute; do not claim sparse inference savings unless actual conditional dispatch/skipping is implemented and benchmarked.)*

**Mandatory Pre-Training Verification (`tests/test_phase4_arch.py`):**
1. `max_abs_logit_diff == 0.0` vs. `B0` at step 0 on **both prefill and KV-cached decode** under identical kernels.
2. Nonzero gradient on the zero-initialized output projection at **step 1**.
3. Nonzero gradients on the upstream input projections and router weights at **step 2** (proving no zero×zero dead branch).

### 3. Frozen Training & Evaluation Protocol
- **Training determinism:** Identical locked dataset, token budget, optimizer, LR schedule, single pre-declared training seed, and pre-declared checkpoint selection rule (final locked epoch or lowest grouped-dev loss—never test-set checkpoint picking).
- **Identical inference protocol across all arms:** Same inference precision, prompt ordering, thinking on/off setting, token caps, and seed policy; log end-to-end decode throughput (`tok/s`) and peak inference memory (`GB`).
- **Locked Evaluation Suite:**
  - **Primary Coding Endpoint:** Full **257-item sanitized MBPP test split** (`google-research-datasets/mbpp`).
  - **Secondary Coding & Agentic Endpoints:** Full **HumanEval** (`164`), held-out **multi-file repo-repair split**, and **AutomationBench Public 1.5** (`30` tasks, `partial_credit` + strict `task_completed_correctly` as business-workflow tool-use guard).
  - **Forgetting & Reasoning Guards:** Full **IFBench** (`300` prompts, loose + strict — primary retention endpoint), full **IFEval** (`541` prompts, loose + strict), and full **AIME 2026** (`30` problems, thinking enabled / cap `≥ 4,096`).

### 4. Unambiguous Promotion Gate to Stage 3 (`Gemma 4 12B-IT`)

**Model Selection Rule (No Test-Set Fishing):** Select **one** candidate architecture (`A1` or `A2`) on the grouped development split before running the locked test-set promotion decision. *(If both `A1` and `A2` are formally tested for promotion on the test set, apply Holm–Bonferroni correction for 2 comparisons: `p < 0.025` for the primary test.)* Publish full scores, paired wins, and paired losses for **every** arm (`B0`, `C0`, `A1`, `A2`) regardless of outcome.

The selected architecture advances to **`Gemma 4 12B-IT`** **ONLY IF** it passes **ALL THREE** conditions:

1. **Primary Coding Gain vs. `B0` (`MBPP-sanitized`, `n = 257`):**
   - **`≥ +3.0 pp`** (`≥ +8` net wins) **AND** exact two-sided paired McNemar **`p < 0.05`** (report both wins and losses; e.g., `8–0` passes at `p = 0.0078`, `12–4` fails at `p = 0.0768`).
2. **Statistically Grounded Advantage vs. `C0` (Parameter-Matched Plain LoRA) via ONE Pre-Declared Path:**
   - **Path A (Coding Superiority over `C0`):** `≥ +2.0 pp` (`≥ +5` net wins) over `C0` on `MBPP-sanitized` **AND** exact two-sided paired McNemar **`p < 0.05`** (single-problem point-estimate wins do **not** qualify).
   - **Path B (Retention Superiority at Non-Inferior Coding):** Non-inferior to `C0` on `MBPP-sanitized` (paired 95% bootstrap CI lower bound for `Arch − C0 ≥ -1.5 pp`) **AND** strictly better retention on **`IFBench` (`n = 300`, loose)**: `≥ +2.5 pp` over `C0` with paired two-sided McNemar **`p < 0.05`** and paired 95% CI lower bound `> 0.0 pp`.
3. **Hard Regression, Latency, & Memory Caps (Required for BOTH Path A and Path B):**
   - `IFBench` (`300` loose) regression vs. `B0`: **`≤ 2.0 pp`**
   - `IFEval` (`541` loose) regression vs. `B0`: **`≤ 1.5 pp`**
   - `AIME 2026` (`30`) regression vs. `B0`: **`≤ 1` problem (`≤ 3.33 pp`)**
   - `AutomationBench Public 1.5` (`30` `partial_credit`) regression vs. `B0`: **`≤ 2.0 pp`**
   - End-to-end decode latency overhead vs. `B0`: **`≤ 15%`**
   - Peak inference memory overhead vs. `B0`: **`≤ 10%`**

**Stop Rule:** If neither `A1` nor `A2` satisfies all three conditions on `E4B-IT`, **stop cleanly and publish the negative result in `reports/phase4/README.md`.** Do not scale an unvalidated architecture to `12B`.

---

## Stage 3 · Scale Winning Architecture to `Gemma 4 12B-IT` (Gated)

Only executed after Stage 2 Promotion Gate passes:

1. **Base Checkpoint & Memory Fit Verification:** Download and SHA-256 lock `google/gemma-4-12B-it` into `models/gemma4_12b_it`. Verify frozen-backbone training memory fit directly on the 64 GB M1 Max (with activation checkpointing; if 8-bit frozen backbone is used for training, run all final evaluations on identical BF16/pinned precision across all three arms).
2. **Architecture Port & Revalidation:** Port the **exact winning module** (`A1` or `A2`) into `12B-IT`’s proposed middle third (**`layers 16–31`** of `48`, explicitly treated as a revalidated placement because `12B` has `0` shared K/V layers and no per-layer input embeddings), alongside a **strictly parameter-matched Plain LoRA (`12B-C0`)** across `layers 16–31` with exact step-0 parity and gradient unit tests.
3. **Final Locked 3-Way Audit (`reports/phase4/scale_12b/`):**
   - Compare **`Gemma 4 12B-IT` (`12B-B0`)**, **`12B-C0` (Plain LoRA)**, and **`MEGAZORD-12B` (`12B-Arch`)** on the identical locked Stage 2 suite (`MBPP-sanitized 257`, `HumanEval 164`, held-out repo-repair split, `AutomationBench Public 1.5`, `IFBench 300`, `IFEval 541`, `AIME 2026`).
   - Report paired wins/losses, 95% bootstrap CIs, exact two-sided McNemar p-values, paired Wilcoxon/bootstrap CIs on `AutomationBench` `partial_credit`, step-0 parity proofs, throughput (`tok/s`), peak memory, and SHA-256 digests for every artifact.

---

## Non-Negotiable Scientific Rules

1. **Zero test-set leakage:** Never select layers, routers, checkpoints, or training examples using test-set answers.
2. **Exact step-0 identity + gradient liveness:** Every architectural edit must pass automated tests for `max_abs_logit_diff == 0.0` (prefill + KV-cached decode), nonzero step-1 output gradient, and nonzero step-2 upstream/router gradients before training starts.
3. **Strict equal-parameter control:** Never claim an architectural win without the same-data, equal-parameter plain LoRA (`C0`) under identical precision, decoding, and evaluation settings.
4. **Full transparent reporting:** Publish all arms (`B0`, `C0`, `A1`, `A2`), all forgetting/agentic guards, wins/losses, latency, and peak memory—never cherry-pick winning suites.
