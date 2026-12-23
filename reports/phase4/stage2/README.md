# E4B-IT matched comparison

[Override](../../../protocols/phase4_override_directive.md) · [Adoption criteria](../architecture_decision.md) · [Baseline runner](../../../scripts/stage2_eval.py) · [Execution queue](../../../scripts/phase4_execute.py)

## Step A

Only the primary coding baseline and the thinking-mode math baseline need new generations. The [sanitized MBPP test](https://huggingface.co/datasets/google-research-datasets/mbpp/blob/4bb6404fdc6cacfda99d4ac4205087b89d32030c/sanitized/test-00000-of-00001.parquet) supplies 257 prompts. Each includes one example call without its expected result. Score one Python answer per item using all supplied assertions. For AIME 2026 score one response per question, with thinking enabled and a 4,096-token budget. A capped answer receives zero credit. Use serial greedy BF16 decoding. Do not retry failures.

| Existing B0 evidence reused | Score | Generation settings |
|---|---:|---|
| [HumanEval](B0-HumanEval.json) | 139/164 | Non-thinking, 512 tokens |
| [IFBench](B0-IFBench.json) | 117/300 loose | Thinking, 4,096 tokens |
| [IFEval](B0-IFEval.json) | 490/541 loose | Thinking, 4,096 tokens |
| [AutomationBench](../results.md) | 0% partial credit | Accepted historical floor, no new run |

The inherited three text baselines used batching. Following the directive, we reuse the recorded answers when the template and cap match. The new arms run serially. This leaves scheduling as a potential source of variation on the reused measures. The primary endpoint, math, and repository repairs use identical serial policies across arms.

## Step B

The [source fetcher](../../../scripts/stage1_sources.py) locks public revisions and file hashes. [KodCode](https://huggingface.co/datasets/KodCode/KodCode-V1) provides function specifications, tests and source snapshots. The dataset metadata lists CC BY-NC 4.0. [Databricks Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k) supplies prompts for fresh student anchors and lists CC BY-SA 3.0. Keep source attribution and usage restrictions with these local artifacts. [SWE-bench](https://huggingface.co/datasets/princeton-nlp/SWE-bench) and [LiveCodeBench](https://huggingface.co/datasets/livecodebench/code_generation_lite) supply exclusion references only. The scan includes published statements, starter code and public tests. It does not deserialize LiveCodeBench's private test payloads. Automatic filtering cannot guarantee semantic disjointness.

The [split builder](../../../scripts/stage1_data.py) reserves the Leetcode source subset for development, removes duplicate families across groups and excludes the pilot. It keeps only standalone functions with complete assertion suites and at least three distinct invocations. The repair pool uses one-line omissions in these functions. It trains tool use with an inspection and one or more edits. Each verification uses disposable files, immutable tests and a sandboxed child process. [Replay](../../../scripts/stage1_repair.py) starts from the original broken files and compares each tool observation. [Training labels](../../../scripts/stage1_generate.py) cover visible answers and rendered Gemma calls, with prompts and observations excluded.

| Source | Single-turn solutions | Verified repairs | Anchors |
|---|---:|---:|---:|
| Cascade-3 | 1,425 | 475 | 0 |
| Muse-Glimmer-1.5 high | 75 | 25 | 0 |
| E4B-IT | 0 | 0 | 500 |

These are targets. Only the completed dataset manifest with status `locked` records training examples. Development uses 100 single-turn coding problems and 30 repairs. The separate held-out [repository fixtures](../../../scripts/stage1_repo.py) comprise six NetworkX and six SymPy cases. Each requires restoring one missing return in each of two real source modules, with output comparisons to the installed originals. This measures restricted paired function repairs, not unrestricted repository maintenance or an upstream test-suite pass.

## Step C

[Train](../../../scripts/stage2_train.py) one epoch of each adapter on the identical order with seed 41219, batch size one and sequence lengths up to 2,048. Use AdamW with constant learning rate 0.00001 and zero weight decay. Preserve the frozen BF16 checkpoint, update only the FP32 adapter parameters and save the final scheduled weights. Rank the two branches by coding passes on grouped development, then repairs, then latency per generated token, then A1.

[Evaluate](../../../scripts/stage2_compare.py) every arm. Use the predeclared coding-superiority path. Report paired wins and losses, percentile bootstrap intervals and exact two-sided McNemar tests. Compute latency per generated token including prompt processing, and peak MLX memory on MBPP. Apply every retention and resource cap in the decision record. No automatic 12B port is included.
