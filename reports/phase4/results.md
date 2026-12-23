# Phase 4 · Precheck results

**9/11 jobs verified.**
Review required for automation-layers14_27, automation-bolt.

Snapshot taken 2026-12-20T00:37:13-05:00. [Protocol and scope](README.md) · [Job ledger](prechecks/audited_queue.json)

## Retrieval

Each cell counts exact answers across three individual lookups and one ordered three-code query. The four prompts share a document.

| Total budget | Gemma-IT | Layers 14–27 | Bolt |
|---:|---:|---:|---:|
| 8,192 | [4/4](prechecks/context/it-8192.json) | [4/4](prechecks/context/layers14_27-8192.json) | [4/4](prechecks/context/bolt-8192.json) |
| 65,536 | [4/4](prechecks/context/it-65536.json) | [4/4](prechecks/context/layers14_27-65536.json) | [4/4](prechecks/context/bolt-65536.json) |
| 98,304 | [4/4](prechecks/context/it-98304.json) | [4/4](prechecks/context/layers14_27-98304.json) | Outside limit |
| 131,072 | [2/4](prechecks/context/it-131072.json) | [2/4](prechecks/context/layers14_27-131072.json) | Outside limit |

## Frozen-backbone checks

| Arm | Trainable | Prefill Δ | Cached Δ | Steps 1 and 2 | MLX peak GB | Seconds per step |
|---|---:|---:|---:|---|---:|---:|
| [C0](prechecks/graph-C0.json) | 11,812,864 | 0 | 0 | Passed | 36.05 | 5.94, 6.91 |
| [A1](prechecks/graph-A1.json) | 11,970,560 | 0 | 0 | Passed | 35.09 | 6.19, 6.83 |
| [A2](prechecks/graph-A2.json) | 11,801,600 | 0 | 0 | Passed | 33.91 | 6.11, 6.87 |

## Teacher pilot

Only finished runs receive yield estimates. Successful replays are excluded from training.

| Teacher | Tasks | Verified repairs | Repairs/hour | Retry rate | Translated calls | Replays / passing edits | Peak server RSS GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [cascade all](prechecks/pilot-cascade.json) | 50 | 36 | 273.54 | 4.0% | 116/116 | 36/36 | 33.92 |
| [muse all](prechecks/pilot-muse.json) | 50 | 38 | 24.49 | 10.0% | 102/102 | 38/38 | 30.93 |
| [muse high](prechecks/pilot-muse.json) | 25 | 17 | 19.57 | 4.0% | 49/49 | 17/17 | 30.45 |
| [muse xhigh](prechecks/pilot-muse.json) | 25 | 21 | 30.76 | 16.0% | 53/53 | 21/21 | 30.93 |

## AutomationBench Public 1.5

Run `bolt-thinking-v2` uses the Bolt template with thinking enabled. Scores require all 30 public tasks per arm and a clean harness export.

| Arm | Tasks | Mean partial credit | Strict completions |
|---|---:|---:|---:|
| [it](prechecks/bolt-thinking-v2/automation-it.json) | 30/30 | 0.00% | 0/30 |
| layers14_27 | 30/30 (audit failed, 1 empty stop) | — | — |
| bolt | 30/30 (audit failed, 2 empty stops) | — | — |

[Workflow diagnosis and paired control](workflow_diagnosis.md)

[Connected-service experiment](service_labels.md)
