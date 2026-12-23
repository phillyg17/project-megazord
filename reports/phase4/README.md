# MEGAZORD · Phase 4 prechecks

**[Stage 2 complete](stage2/results.md)** · Grouped development selected **`A2`** (beat `C0` on coding & `IFBench` across both backbones, passed latency/VRAM caps). Formal Path A adoption gate retains **`B0`** because non-thinking terse SFT regressed `MBPP` across all arms — do not scale this SFT recipe to 12B without switching to thinking-preserved / RLVR training.

[Step 2 qualification](qualification-v1/README.md) · [Results](results.md) · [Step 0 job status](prechecks/audited_queue.json) · [Teacher verification](runtime.md) · [Experiment plan](../../protocols/phase3_arch_surgery.md)

The local queue covers Step 0 on a 64 GB Apple M1 Max. It ends after the checks. No pilot examples enter the training dataset. No checkpoint is updated on disk.

The [workflow diagnosis](workflow_diagnosis.md) covers all 90 public rollouts and endpoint discovery. The [paired control](workflow_diagnosis.md#paired-metal-control) found the same four passes in six cases with each schema. The [earlier AutomationBench diagnosis](automation_diagnosis.md) documents immediate end-of-sequence replies, repeated retries and the conditions for a valid comparison.

The [service-label experiment](service_labels.md) found no improvement on six new multi-service tasks. Two empty replies keep the pooled comparison provisional. These checks are closed.

## Baselines

We compare original Gemma 4 E4B-IT (`it`), Gemma with active Bolt weights in layers 14–27 (`layers14_27`) and full Bolt (`bolt`). The transfer uses the same in-memory replacement as Phase 3. All three use BF16 weights and greedy decoding. The retrieval diagnostics use Gemma-IT’s chat template with thinking disabled. AutomationBench uses Bolt’s template with thinking enabled for every model.

- **Retrieval.** At each length the models see an identical deterministic ledger of unique six-digit keys and values. Three queries target individual keys around 10%, 50% and 90% depth. A fourth requests all three in the order 90%, 10%, 50%. The input uses the length budget minus 64 output tokens. Each query gets a separate copy of the common prefix cache. We score both exact text after trimming outer whitespace and the ordered list of digit strings. These are correlated diagnostics from one ledger at each length. They cannot establish general context preservation or stand in for RULER.
- **Coverage.** All models use budgets of 8,192 and 65,536. Gemma and the transfer also use 98,304 and 131,072. Full Bolt’s text configuration caps its context at 65,536.
- **AutomationBench Public 1.5.** The installed Zapier harness at commit `e1d85becb7390225abee492e154712c9a2566098` runs all 30 tasks over six public domains per arm. Each rollout has up to 50 steps with the API toolset, 2,048 generated tokens per turn and a common 65,536-token window. The harness uses a local server and simulated business tools. We report mean partial credit and the number of tasks earning full credit. Each completed task is checkpointed. Scores require all 30 unique tasks and an audit of errors.

### AutomationBench run `bolt-thinking-v2`

All three arms start fresh. Earlier non-thinking outputs are excluded. We use the same Gemma tokenizer as in the retrieval checks. We remove thought-channel tokens before returning model text and tool calls, including when the prompt itself opens the channel. Reasoning tokens count toward the 2,048-token output cap. We log token counts, finish reasons and stop IDs separately from the task transcripts.

The [local client](../../scripts/automation_local_client.py) allows one SDK retry for transient request failures. The benchmark makes a single attempt for an empty model reply. Immediate duplicate prompts reuse the last response. Automatic reruns of interrupted tasks are disabled. The [report](results.md) withholds scores for arms with unresolved interruptions. The previous [diagnostic replays](automation_diagnosis.md) informed this configuration and are excluded from scoring.

The three models run sequentially. Gemma-IT and the first 17 completed layer-transfer tasks ran one task at a time. The [batched runner](../../scripts/phase4_batched.py) schedules up to 14 independent tasks on one model for the remaining 13 transfer tasks and all 30 Bolt tasks. Each task still takes its own turns in order. One unfinished transfer task restarted at the switch. The harness keeps the timing history across both segments. The execution manifests record the runner hash and saved task scores at each launch.

Batching can change BF16 rounding and the subsequent greedy token sequence. Compare task outcomes with that caveat and avoid comparing wall times across arms. The batched runner shares in-flight requests for identical prompts and retains the last 128 distinct responses. It uses the same template, token limits, stop IDs, tool parser, retry limits and export checks.

To resume the batched queue after Gemma-IT has passed its export checks, use `caffeinate -i python3.11 -B -u scripts/phase4_queue.py --automation-only --batched` in the environment below. The live report refreshes once per minute through `python3.11 -B scripts/phase4_report.py --follow`.

## Architecture tests

The [integration test](../../tests/test_phase4_arch.py) compares each branch with the same frozen Gemma-IT instance before modification. It requires exact agreement of every logit on prefill and cached decode. It then checks every trainable matrix on two disposable AdamW steps, using seed 41219, batch size 1, 2,048 input tokens, learning rate 0.00001 and zero weight decay. Parameters are FP32 with BF16 projection math. The repeated non-benchmark sentence stresses memory and tests gradients. Its loss has no benchmark meaning. MLX peak allocation excludes overhead outside the allocator.

| Arm | Trainable parameters | Intervention |
|---|---:|---|
| C0 | 11,812,864 | Rank-16 LoRA on active attention and feed-forward projections in layers 14–27 |
| A1 | 11,970,560 | Each layer from 14 through 27 mixes same-position outputs of layers 0–13 through a width-160 bottleneck |
| A2 | 11,801,600 | Width-768 gated SwiGLU branches after layers 16 and 24 |

## Teacher pilot

We selected [50 functions](prechecks/pilot_tasks.json) by deterministic hash order from an installed copy of more-itertools 10.8.0. Each original passes the [control checks](prechecks/pilot_controls.json) and each removed statement triggers a failing doctest. The package and both teachers’ pilot outputs are reserved exclusively for calibration. The task text, original code and tests come from the installed package. This is a constrained single-line restoration pilot. Successful repairs do not establish performance on unrestricted repository edits.

Both teachers see the same 50 tasks. Cascade uses thinking with prior-user-turn reasoning truncation. Muse alternates high and xhigh in the locked order, 25 tasks each. The Muse groups have different tasks, so their times and yields are descriptive. Each teacher has up to four single-call turns with a 1,024-token output cap per turn. The first tool supplies the damaged function and test failure. The second applies a statement and runs the tests. All calls must round-trip through Gemma’s native tool format. The pilot admits only constrained statements in a fresh macOS sandbox without file writes, network access or subprocesses. The verifier reruns each accepted trajectory from the original broken state, compares all observation hashes and requires the repaired function and the other functions to pass all 163 doctests.

Per-teacher reports measure successful replays per elapsed task hour, excluding server startup and initial download verification. A retry is a second or subsequent edit within a task. Memory is the server process’s peak sampled resident set at half-second intervals. This measure excludes separate processes and can miss GPU allocations. Private reasoning is discarded. The broader dataset still needs separate leakage checks, grouped splits and multi-file replay before bulk generation.

## Reproduction

Run from `megazord/` with the pinned local checkpoints, oMLX runtime, the AutomationBench virtual environment, and the vendored Python package in the Homebrew Python 3.11 installation. Use a single queue at a time. Interrupted retrieval runs resume at the last completed length. The teacher pilot resumes at the last completed task.

```sh
export PYTHONPATH=/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages
python3.11 -B scripts/pilot_fixtures.py
python3.11 -B scripts/pilot_replay.py
caffeinate -i python3.11 -B -u scripts/phase4_queue.py
python3.11 -B scripts/phase4_report.py
```

A failed job stays flagged in the status file while independent checks continue. The queue writes a checksum manifest only after every job passes its verification checks. Keep raw benchmark transcripts and tool actions in the ignored `models/phase4/` directory.
