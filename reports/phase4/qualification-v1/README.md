# Step 2 · Baseline qualification

**Closed by the [Phase 4 override](../../../protocols/phase4_override_directive.md).** The sequence below is archived and superseded. The first pass stopped after 18 workflows. No repeats are permitted.

[Decision rules](../architecture_decision.md) · [Frozen inputs](manifest.json) · [Execution status](status.json) · [Runner](../../../scripts/qualify_phase4.py)

The question is whether the unchanged Gemma E4B-IT student yields the same per-item grades in independent serial runs. The historical schedules differed. Their scores cannot supply either repeat. The runner writes summaries after each completed audit to `results.json`. Only a final state of `qualified` allows Step 3. A blocked run supplies no decision about relative model quality.

## Scope fixed before generation

The manifest SHA-256 is `75348a890a6259e4bf3ca01ca21e364e03343dc33c9fb6ec6976acff1f47f885`. It records the ordered tasks, model revisions, checkpoint lock, scripts, tool definitions, simulator fixtures, graders and runtime fingerprints. All jobs use greedy BF16 inference and one request at a time. Every job gets a fresh process.

| Order | Workload | Required evidence |
|---|---|---|
| Before inference | Check all model files, task inventories, simulator setup, graders and locked inputs | All 257 reference solutions pass in the isolated grader. All 257 deliberately failing solutions raise the expected exception. |
| 1–2 | Gemma-IT on 30 public AutomationBench tasks twice | Replay all observations, end states, assertions, strict grades and partial credit. Reconstruct every model input. Compare every grade between repeats. |
| 3–4 | Layers 14–27 transfer and full Bolt on those same 30 tasks | Require the same schedule, prompts, API, complete exports and successful replay. |
| 5–6 | Gemma-IT on all 257 sanitized MBPP test problems twice | Compare each executable pass/fail result. |
| 7–8 | Gemma-IT on all 300 IFBench prompts twice | Compare strict and loose per-prompt grades and instruction counts. |

Any unresolved empty stop, incomplete export, harness error, replay discrepancy or disagreement disqualifies the affected comparison. Stop at the first failed prerequisite. Do not retry selected tasks. Length-limited responses remain in the denominator. Report a zero AutomationBench baseline as a floor where a two-point retention allowance cannot establish preserved workflow skill. A successful run advances only to training-data validation.

## Evaluation choices

- **AutomationBench Public 1.5.** Use the original API tool definitions, Bolt thinking template, 50 steps, 2,048 tokens per turn and a 65,536-token context. The [simulator wrapper](../../../scripts/qualification_world.py) uses each scenario's clock and a reproducible stream of IDs derived from its initial state. It checks the starting world against the manifest before inference. Credentials remain random. Simulated tools have no access to real connected services.
- **MBPP.** The [Google Research sanitized test file](https://huggingface.co/datasets/google-research-datasets/mbpp/blob/4bb6404fdc6cacfda99d4ac4205087b89d32030c/sanitized/test-00000-of-00001.parquet) is pinned by revision and SHA-256. The prompt adds one example call taken from the assertions, with no expected output or reference code. Gemma's non-thinking template has a 1,024-token cap. Execute the extracted Python answer with the supplied test imports and all 776 assertions across 257 problems, using the existing isolated Python 3.11 grader. This prompt policy is specific to this comparison.
- **IFBench.** Use the Phase 3 Gemma thinking template, 4,096-token cap, visible answers and pinned reference grader with deterministic seeds. No length-capped text answer is eligible for a pass.
- **Repository split.** Reserve all NetworkX 3.7 and SymPy 1.14.0 source and test families for held-out multi-file repair evaluation. Exclude the more-itertools pilot entirely. These are repository boundaries. Step 3 must still construct and verify the repair cases, exclude overlap, and lock exact training, development and test IDs before fitting any arm.

## Local operation

From the project root in macOS Terminal, the following command runs the entire qualification in order. The local runtime needs Apple Metal, loopback and permission to create the isolated grader sandbox. The driver takes the Phase 4 queue lock. Raw files remain under `models/phase4/qualification-v1/`.

```sh
caffeinate -i /opt/homebrew/opt/python@3.11/bin/python3.11 -B -u scripts/qualify_phase4.py 2>&1 | tee -a models/phase4/qualification-v1/run.log
```

If stopped, preserve the manifest and all artifacts. The runner refuses to overwrite partial generations or reopen a failed cycle. It never trains a model or modifies a checkpoint.
