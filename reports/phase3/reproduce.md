# Reproducing the instruction-following study

Start in `megazord/` with the [verified BF16 checkpoints and Phase 1 inventory](../phase1/methods.md) and the [Phase 2 MLX environment](../phase2/methods.md). The M1 Max run used Python 3.11 with MLX-LM 0.32.3.dev8+g0d4d3d04f, a completion batch of 64 and a prefill batch of eight. Use a clean `models/gate/` directory for fresh runs. Existing completions are cached for resumption. A resumed run can change batch composition and therefore exact generated tokens.

Place the reference libraries and data in the neighboring `lfm3_long_context` directory using the [data setup instructions](../../../lfm3_long_context/protocols/liquid_eval.md). Only the IFBench and IFEval components are needed here. The source digests are checked against [Phase 1](../phase1/input_checks.json). The [protocol](../../protocols/phase3.md) and [split manifest](split.json) fix the decision, discovery and confirmation rules. No dataset, prompt text, generated answers or model weights are included in the report.

## Run order

The first Python environment below runs MLX. The neighboring evaluation environment runs reference scoring and contains the NLTK data. HumanEval grading uses the isolated macOS runner and the original [Phase 2 files](../phase2/methods.md), including the canonical reference checks.

```sh
python3.11 scripts/gate_data.py
python3.11 scripts/run_gate.py
../lfm3_long_context/.venv/bin/python scripts/score_gate.py
python3.11 scripts/transfer.py
```

The transfer program reads the gate result first and exits without loading a model if no benchmark qualifies. It reruns Gemma on the discovery queue, then tests nine transfers. Direct transfers read the original BF16 bit patterns from Bolt, skip the 54 unused K/V tensors, and verify the replacement bits before inference. The two SVD variants share rank-16 factors derived with a seeded rank-32 random projection and two power iterations. The rank-8 variant uses the first eight components. Deltas for active attention and MLP projections are added in float32 before rounding to BF16. Ranks describe the updates before rounding.

The best direct edit is split by layer index. A child must match or exceed the parent's net wins to replace it. Once the winner is locked, the remaining items are generated once. The 300-item score combines the 129 screen items and 171 remaining items. It is descriptive because the 129 items contributed to selection. The confirmation estimate uses the 100 reserved prompts only. The decision to pursue IFBench used the aggregate score on all 300 prompts.

## Recreate the selected model

The [selection manifest](selected.json) lists the exact revisions and tensor names. Starting with an unmodified Gemma-IT checkpoint, replace those tensors with same-named BF16 tensors from Bolt. Retain Gemma-IT's other tensors, tokenizer, prompt template, and configuration. For a local MLX object, run the following from the project directory with the Phase 1 inventory and both checkpoints in place.

```python
import sys
sys.path.insert(0, "scripts")
from transfer_model import build
model = build("middle", list(range(14, 28)))
```

This loads the full active blocks in layers 14–27. The earlier Phase 2 experiment changed only four output matrices. The source checkpoints are read-only. Reloading Gemma-IT removes the transfer.

## Checks after selection

We checked a full second instruction-following suite and one coding suite without changing the winner. IFEval repeats the gate settings with thinking enabled. HumanEval repeats the Phase 2 settings with thinking disabled and 512 output tokens per implementation. The additional batching control keeps the same candidate predictions, reruns unmodified Gemma on the same 171-item queue and joins the 129-item Gemma control already collected. Each arm therefore starts from the same two sets of input IDs in the same order. Continuous batching can still change which sequences are active together.

```sh
python3.11 scripts/check_transfer.py
python3.11 -IBS scripts/grade_human.py mz3
../lfm3_long_context/.venv/bin/python scripts/check_transfer.py --score
python3.11 scripts/batch_control.py
../lfm3_long_context/.venv/bin/python scripts/batch_control.py --score
```

Paired comparisons use exact two-sided binomial tests on the discordant items. The discovery subset is enriched for cases on which the original models differed. We use its counts for ranking only. Secondary checks are exploratory and have no multiple-comparison adjustment.
