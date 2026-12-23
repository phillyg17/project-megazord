# AutomationBench · Empty responses after tool results

**The greedy decoder selected token 1 (`<eos>`) before producing any content in five reconstructed failures.** The local server returned an empty assistant message with an HTTP 200 status. AutomationBench classified each empty reply as a transient failure and repeatedly submitted the prompt. The absence of an answer originates before tool parsing.

## What consumed the time

The original Gemma-IT run attempted all 30 tasks. Four aborted after a tool call. The client allowed 40 attempts on an empty turn and the completeness check ran two further rounds on each aborted task. This produced 480 one-token stops across four prompt lengths. The [12 groups of retries](prechecks/automation_retry_time.json) occupied 26,579 of 27,229 elapsed seconds (97.6%). Each interval runs from its first logged response to its last and includes both inference and backoff. That total excludes the first inference of each group.

The benchmark's export lists unresolved interruptions in `summary.aborted_tasks` even though `tasks_with_errors` was zero and the process exited successfully. The [audited ledger](prechecks/audited_queue.json) and [results](results.md) exclude incomplete arms. The original export and operational log remain available for diagnosis.

## Replay evidence

We reconstructed the final tool result using the local benchmark's read-only search or scenario clock and the recorded messages. The rendered token counts match the logs. The original server logged lengths and completion counts, so exact token IDs for the original responses cannot be recovered. The table records [new first-token measurements](prechecks/automation_diagnosis.json). Cached runs replay the earlier turn boundaries. The structured variant passes the tool result as a JSON mapping using Gemma’s embedded tool-response field.

| Model | Interrupted workflow | Prompt tokens | Fresh | Cached | Structured |
|---|---|---:|---|---|---|
| IT | DocuSign void and resend | 2,609 | EOS | EOS | EOS |
| IT | Deal review preparation | 4,909 | EOS | EOS | EOS |
| IT | Product update post | 2,281 | EOS | EOS | EOS |
| IT | Offer approval chain | 2,320 | EOS | EOS | EOS |
| Layers 14–27 | Calendar buffer enforcement | 3,852 | EOS | EOS | EOS |

The offer approval turn also contained assistant text before the tool call. The Gemma-IT template places the text after the tool result and closes the turn without a new model header. The bundled Bolt template preserves the original text order and leaves the turn open. The other four failures had no mixed content on the final assistant turn.

## Continuation test

With Gemma’s original template and thinking enabled, all five prompts selected a non-stop first token. We then used the bundled Bolt template for [complete single-turn replays](prechecks/automation_continuation.json) under the same 2,048-token cap. It preserves text order on mixed turns. With thinking enabled, four turns produced one parseable call apiece to a declared tool and the offer approval turn produced visible text. The five completions used 412–1,008 generated tokens. The offer approval turn also produced visible text with the Bolt template alone and thinking disabled.

These checks used histories selected for failure. They establish that the replies continued. We did not execute the proposed actions, test downstream task success or credit any repair to the original runs.

## Recommended comparison

Use a new run ID for all three models, the same Bolt template, thinking enabled and identical greedy settings. Strip private reasoning even when the prompt itself already opened the thought channel. Keep transport retries for transient server faults. For a successful HTTP response with an immediate EOS, log the stop token and end the attempt without repeatedly submitting identical input. Keep such interruptions visible and withhold the score until all 30 tasks finish cleanly. Report the configuration change and the prior diagnostic exposure. Do not combine the new settings with older results.

## Reproduction

Use the local Phase 4 environment and archived runs. These scripts store the replay inputs in the ignored model directory. The reports store first-token statistics and continuation metadata only. No diagnostic tool call is executed or merged into a benchmark score.

```sh
../lfm3_long_context/third_party/AutomationBench/.venv/bin/python -B scripts/diagnose_automation.py reconstruct
python3.11 -B scripts/diagnose_automation.py time
export PYTHONPATH=/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages
export HF_HUB_OFFLINE=1
python3.11 -B scripts/diagnose_automation.py probe
python3.11 -B scripts/diagnose_continuation.py
```
