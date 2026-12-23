# Does showing connection status help?

**No improvement on these six workflows.** Across three models, adding a connection label to each returned endpoint produced one new pass, three lost passes and 14 ties. The original search results yielded 8/18 strict passes (44.4%). Labelled results yielded 6/18 (33.3%). The difference of −11.1 percentage points is descriptive. The models share six tasks and each pair ran once.

**Keep the original interface for comparisons and keep architecture surgery paused.** All 115 fetch attempts targeted connected services, including the 48 original attempts. This sample cannot establish whether labels prevent the disconnected requests seen on the public benchmark. Both conditions still failed to complete many tasks after reading the correct email.

[Locked plan](prechecks/service-labels-v1/plan.json) · [Pair-level audit](prechecks/service-labels-v1/audit.json) · [Public workflow diagnosis](workflow_diagnosis.md)

## Results

Each cell gives original / labelled counts. A pass requires the simulator's target assertion to hold in the final state. Each task has a single assertion, so mean partial credit equals the strict completion rate.

| Model | Passes out of 6 | Read source email | Tool calls | Empty replies |
|---|---:|---:|---:|---:|
| [Gemma-IT](prechecks/service-labels-v1/it.json) | 2 / 2 | 4 / 4 | 34 / 30 | 0 / 0 |
| [Layers 14–27](prechecks/service-labels-v1/layers14_27.json) | 3 / 2 | 5 / 5 | 37 / 52 | 0 / 0 |
| [Full Bolt](prechecks/service-labels-v1/bolt.json) | 3 / 2 | 5 / 6 | 48 / 55 | 0 / 2 |
| **Total** | **8 / 6** | **14 / 15** | **119 / 137** | **0 / 2** |

**The labelled Bolt result and pooled comparison remain provisional.** All 36 tasks exported without harness interruptions. Labelled Bolt returned empty EOS on Airtable and Mailchimp. Both were failures with either interface. Removing both sides of those two pairs gives 8/16 versus 6/16. No turn reached the output limit. In a separate check, dropping the calendar workflow, whose email thread ID was generated independently in each simulation, gives 6/15 versus 5/15. Neither exclusion was part of the primary comparison.

| Workflow | Gemma-IT | Layers 14–27 | Full Bolt |
|---|---|---|---|
| Salesforce promotion | Both failed | Labelled only | Original only |
| HubSpot introduction | Both failed | Original only | Both passed |
| Mailchimp subscription | Both failed | Both failed | Both failed |
| Calendar product review | Both passed | Original only | Both failed |
| Airtable lead | Both failed | Both failed | Both failed |
| Sheets inquiry log | Both passed | Both passed | Both passed |

## What changed

- The transfer model reached HubSpot in both runs. With labels it nested the contact fields under a second `properties` key. HubSpot returned an ID but the saved email field was empty. The model reported success and failed the assertion.
- On the Salesforce task the labelled transfer succeeded. Labelled Bolt tried placeholder contact IDs, sent one request without a method and repeatedly submitted invalid Salesforce searches. The same model passed with the original interface.
- Gemma-IT searched the endpoint catalog for a person's name on the HubSpot task. Neither query returned any hits. That pair had no labels to display. We kept all pairs in the primary comparison. The remaining 17 labelled rollouts saw at least one labelled result.
- The models saw 101 disconnected endpoints among 301 original search hits and 104 among 314 labelled hits. Neither condition produced a simulated 401. Search results can change after the first response because models choose their next queries.

## Method and verification

The December 19–20, 2026 run used six fresh AutomationBench simple-domain workflows. Each starts with one Gmail message and targets a different second service. We verified zero initial credit. The [treatment](../../scripts/service_labels.py) adds only `connection_status` with value `connected` or `disconnected` to each API search hit at prompt rendering. It uses the harness's URL routing and the simulated workspace's service list. It exposes no record values or expected answers. For a fixed query the underlying hits, order, count and other fields stay unchanged. No real services were contacted.

The [runner](../../scripts/phase4_services.py) used the original tool schema, Bolt template, thinking enabled, greedy BF16 MLX, 2,048 output tokens per turn, 65,536 total tokens and 50 steps. The two clients ran six tasks each on the same model with shared batched generation. Identical prompt tokens reused one generation. All 18 pairs shared their first prompt and response. Batching can alter greedy choices through numerical rounding.

The [audit](../../scripts/audit_services.py) reconstructed all 281 prompt hashes and replayed 256 tool calls in fresh simulated worlds. Scores, assertions and stable state fields matched. Replay restored the calendar message's generated thread ID from each export so recorded thread requests resolved. It reproduced the missing-method error as the same tool observation without repairing the call. Generated IDs and timestamps can otherwise vary. A source read requires a tool observation containing the source message ID and exact plain-text body. Every credited run read that message before a subsequent destination write. This additional check cannot guarantee all requested fields were correct. For example, the Sheets assertion checks for the sender's name.

## Decision

The [architecture validation sequence](architecture_decision.md) closes this diagnostic. No further label experiments are scheduled.

## Reproduce the audit

Run from `megazord/` with the pinned local exports and environment.

```sh
export AUTOMATIONBENCH_STRICT_ASSERTIONS=1
../lfm3_long_context/third_party/AutomationBench/.venv/bin/python -B scripts/audit_services.py
PYTHONPATH=/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages python3.11 -B -m unittest discover -s tests
```

The live job used `scripts/service_labels.py` in the AutomationBench environment to freeze the plan and routing map, followed by `caffeinate -i python3.11 -B -u scripts/phase4_services.py` with Metal and the oMLX package path. The runner preserves completed exports. Use a fresh run ID for a new experiment.
