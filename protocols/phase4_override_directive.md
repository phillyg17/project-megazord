# Phase 4 Override Directive · Close Step 0/2 Prechecks & Proceed Directly to Dataset Generation + Training

**Effective immediately (2026-12-20).** This directive overrides the Step 2 baseline-qualification gate in [architecture_decision.md](../reports/phase4/architecture_decision.md) and [qualification-v1/README.md](../reports/phase4/qualification-v1/README.md).

---

## 1. Stop Redundant Baseline Loops

1. **Close AutomationBench baseline re-runs immediately.**
   - Do **not** run `it-2`, `transfer`, or `bolt` in `qualify_phase4.py`.
   - `Gemma 4 E4B-IT` (`bolt-thinking-v2`, `30/30` clean export, `0` empty stops, `0.00%` partial credit) is accepted as a **documented `0.00%` baseline floor** on AutomationBench Public 1.5.
   - `Layers 14–27` and `Full Bolt` are **not** the Stage 2 training student (`E4B-IT` is) and their empty `<eos>` stops on AutomationBench **must not block** Stage 1 dataset generation or Stage 2 training.
   - Do **not** run additional AutomationBench prompt, schema, service-label, or diagnostic experiments.
   - Retain AutomationBench Public 1.5 strictly as a **non-blocking post-training upside probe** (`0% → >0%`); use the held-out `NetworkX`/`SymPy` repository-repair suite as the primary agentic-coding evaluation.
2. **Remove duplicate-run zero-disagreement hard-fails.**
   - Do **not** require two identical full passes of `MBPP` (`2 × 257`) or `IFBench` (`2 × 300`) with zero per-item flips as a gate before training. All Step 0 engineering checks (`C0`/`A1`/`A2` step-0 parity `0.0`, Steps 1–2 gradients, peak MLX RAM `33.9–36.1 GB`, `Cascade-3` `36/50` @ `273.5/hr`, `Muse-Glimmer-1.5` `38/50` @ `24.5–30.8/hr`, and `Layers 14–27` `98K` retrieval `4/4`) are **already PASSED**.

---

## 2. Exact Next Execution Sequence (In Order, No New Detours)

### Step A · Single-Pass Missing `B0` (`E4B-IT`) Baselines (~1–2 hrs max)
Run **one** serial greedy BF16 pass of unmodified `E4B-IT` (`B0`) on any locked Stage 2 endpoint not yet scored under the frozen Stage 2 runner:
1. **`MBPP-sanitized` (`257` problems)** — primary coding baseline (already pinned in `models/phase4/mbpp-sanitized.parquet`, reference/negative controls already verified `257/257`).
2. **`AIME 2026` (`30` problems, thinking enabled / cap `≥ 4,096`)** — if not yet recorded under the Stage 2 thinking-mode runner.
3. Reuse existing Phase 3 serial baselines for `IFBench` (`300`), `IFEval` (`541`), and `HumanEval` (`164`) unless their decoding template/cap differs from Stage 2 (if different, run **one** serial pass—never two).

### Step B · Stage 1 Execution-Verified Dataset Build (`reports/phase4/dataset_manifest.json`)
Proceed directly to building and locking the training/dev/held-out dataset using the already-verified teacher pipeline:
1. **Teachers:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (bulk workhorse, `~273/hr`) + `meta-models/Muse-Glimmer-1.5-30B` (`high` or `xhigh` pinned, compact reasoning / Apache 2.0).
2. **Target mix (exact sizes may scale cleanly if verified throughput favors Cascade-3 for bulk + Muse for concise/hard items):**
   - `1,500–2,000` verified single-turn Python coding solutions (100% sandbox test-pass).
   - `500–1,000` verified multi-turn agentic coding trajectories (`2–8` turns, disposable-workspace clean-snapshot replay: fail-before-patch → pass-after-patch + regression suite).
   - `500` self-distilled `E4B-IT` anchor completions (disjoint from `IFEval`/`IFBench`).
3. **Strict hygiene (unchanged from [phase3_arch_surgery.md](phase3_arch_surgery.md)):**
   - Group train/dev/test splits by repository and problem family *before* generation (`NetworkX` + `SymPy` held out for multi-file repo repair; `more-itertools` pilot excluded).
   - Automated overlap scan against all locked benchmarks; log removals in `reports/phase4/dataset_manifest.json`.
   - Mask prompt tokens, tool-result tokens, and teacher private-reasoning tokens from cross-entropy loss; train on verified final answers, Gemma-formatted tool calls, and `E4B-IT` anchors.

### Step C · Stage 2 Head-to-Head Training & Locked Evaluation (`reports/phase4/stage2/`)
Train all three frozen-backbone arms on clean `google/gemma-4-E4B-it` with the exact same locked training stream, token budget, optimizer, LR schedule, and seed (`41219`):
- **`C0` (`11,812,864`):** Rank-16 Plain LoRA on active projections in `layers 14–27`.
- **`A1` (`11,970,560`):** Middle-band cross-layer depth attention (`layers 14–27` attending over `0–13`, width-160 bottleneck).
- **`A2` (`11,801,600`):** Two gated SwiGLU residual side-branches (width `768`) after `layers 16` and `24` (open finite router init, zero-init `down_proj`).

**Evaluation & Decision:**
1. Select `A1` or `A2` on the grouped development split (tie-breaks per [architecture_decision.md](../reports/phase4/architecture_decision.md)).
2. Score **`B0`**, **`C0`**, **`A1`**, and **`A2`** under identical serial greedy BF16 decoding on:
   - Primary endpoint: **`MBPP-sanitized` (`257`)**
   - Secondary coding/agentic: **`HumanEval` (`164`)**, **held-out `NetworkX`/`SymPy` repo-repair suite**, and optional **`AutomationBench Public 1.5` (`30`)** upside probe
   - Forgetting & reasoning guards: **`IFBench` (`300`)**, **`IFEval` (`541`)**, **`AIME 2026` (`30`)**
   - Resource overhead: end-to-end `tok/s` and peak inference RAM
3. Apply the locked adoption thresholds (`≥ +8` net wins & `p < 0.05` vs `B0`; `≥ +6` net wins & `p < 0.05` vs `C0` on `MBPP-257`, or pre-declared retention caps + latency `≤ 15%` + memory `≤ 10%`).
   - **Only after Stage 2 scores exist** should `reports/phase4/architecture_decision.md` render a final verdict on whether architectural surgery beats plain LoRA and whether to scale to `Gemma 4 12B-IT`.
