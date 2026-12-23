# MEGAZORD architecture decision

**[Stage 2 complete](stage2/results.md)** · Grouped development selected **`A2`** (beat `C0` on coding & `IFBench` across both backbones, passed latency/VRAM caps). Formal Path A adoption gate retains **`B0`** because non-thinking terse SFT regressed `MBPP` across all arms — do not scale this SFT recipe to 12B without switching to thinking-preserved / RLVR training.

**Decision question.** On clean Gemma 4 E4B-IT, does a new branch solve enough additional coding problems to justify its cost over ordinary rank-16 LoRA on the same verified data? Instruction following, business workflows, reasoning and resource use are safeguards. Only a separate repository-repair evaluation supports a claim about multi-file coding.

[Recomputed evidence](validation_evidence.json) · [Original Phase 4 protocol](../../protocols/phase3_arch_surgery.md) · [Precheck results](results.md)

## Execution order

1. Score B0 once on MBPP-257 and thinking-mode AIME 2026. Reuse matching-template and matching-cap IFBench, IFEval and HumanEval results. Their archived generation schedules were batched. Report this limitation alongside serial results.
2. Lock grouped development data and the NetworkX and SymPy multi-file repair evaluation. Generate and verify both teachers' solutions, replay all repairs and add student anchors. Exclude benchmark overlaps, the more-itertools pilot and all masked tokens from the corresponding training targets.
3. Train C0, A1 and A2 on identical streams. Select one architectural candidate on grouped development only. Score all arms, publish comparisons and decide once.

The abandoned repeated qualification run stopped after 18 of 30 tasks in its first pass. None of those partial results enter the comparison. No additional baseline repeats or tool diagnostics are scheduled.

## Matched comparison after qualification

1. Use the protocol's 1,500–2,000 verified coding solutions, 500–1,000 verified multi-turn repairs and 500 E4B-IT anchors. Split by repository, family and near-duplicate group before generation. Exclude pilots and benchmark overlap. Require every repair to fail the target test before editing and pass it and the full regression suite after clean replay. Mask inputs, tool results and private reasoning. Lock the exact item IDs and training tokens before fitting any arm.
2. Compare B0 (unchanged), C0 (rank-16 LoRA, 11,812,864 trainable parameters), A1 (cross-layer routing, 11,970,560) and A2 (gated residual branches, 11,801,600). Use the same frozen base, data order, token budget, optimizer, schedule and precision. Use one training seed, 41219, and the final scheduled checkpoint. Reuse the graph checks at the tested 2,048-token training length if the implementation is unchanged. Longer training lengths require a new memory measurement.
3. Select A1 or A2 by grouped-development coding pass rate, breaking ties by repository-repair pass rate, then lower measured latency, then A1. Freeze the choice before scoring any trained arm on the tests. Lock **Path A, coding superiority**, for this decision. Do not switch to the alternative retention path after seeing scores. The seed, checkpoint rule, tie-breaks and path resolve choices left open in the original plan.
4. Run the selected candidate against both B0 and C0 on identical test IDs. Publish the other candidate descriptively, without replacing a failed selection. Report paired wins and losses, percentage-point changes, confidence intervals and exact two-sided McNemar tests. Report the repository-repair grades for each arm. Report resource measurements on the same hardware and workload.

## Adoption thresholds

All conditions are mandatory for the selected candidate. A net win is one additional solved item after subtracting newly lost items.

| Comparison | Required result |
|---|---|
| MBPP vs B0, 257 problems | At least **8 net wins** (≥3 percentage points) and exact paired p < 0.05 |
| MBPP vs C0, same 257 | At least **6 net wins** (≥2 percentage points) and exact paired p < 0.05 |
| IFBench and IFEval vs B0 | Lose at most 6/300 and 8/541 loose prompt passes respectively. Report strict scores too. |
| AIME 2026 vs B0 | Lose at most one of 30 math problems. |
| End-to-end decode latency and peak inference memory vs B0 | At most 15% slower and at most 10% more memory under the same load |
| Secondary reporting | Complete 164 HumanEval problems and the entire prelocked multi-file repair set. Report regressions and limit claims to observed gains. |

The original protocol lists five net wins as equivalent to two percentage points. Five divided by 257 is 1.95%. Six is the smallest count satisfying the stated percentage. The significance requirement is independent. For example, 12 wins and four losses meet the B0 effect threshold but fail the paired significance test.

**Action after the comparison.** If every condition passes, adopt only the selected E4B branch for further validation. A 12B port requires its own memory, parity and matched-control evaluation. If the comparison is valid and the candidate misses any mandatory condition, keep the original graph. Prefer C0 only if it independently meets the B0 coding and retention/resource requirements. Otherwise keep B0. If the comparison is incomplete or invalid, keep B0 and record the architectural question as unresolved. None of these outcomes licenses a claim that all alternative architectures are unnecessary.

## Evidence review

Run `python3.11 -B scripts/review_phase4.py` from `megazord/` with the local artifacts present. It verifies the historical Phase 3 tables, public exports and saved replay evidence, prechecks and teacher manifests, then refreshes [the evidence snapshot](validation_evidence.json). It does not generate answers, train models or approve a future candidate.
