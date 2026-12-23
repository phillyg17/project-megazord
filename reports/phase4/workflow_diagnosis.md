# AutomationBench · Why the workflows stalled

**74 of 90 rollouts left the simulated workspace unchanged.** We also found a shared prompt defect. Every model saw blank types for two arguments of the tool that reads and writes records. We reproduced all 90 scores and assertion lists. In the [paired Metal control](#paired-metal-control), the two schemas produced identical pass and fail outcomes on two simple tasks across all three models. Search also surfaced disconnected apps in the public workflows.

[Workflow replay](prechecks/workflow-diagnosis/audit.json) · [Prompt and stop audit](prechecks/workflow-diagnosis/prompts.json) · [Official score status](results.md)

## What the models did

Each column covers the same 30 public tasks in `bolt-thinking-v2`. Rows overlap. A POST may be a query, so we measured state changes separately.

| Rollouts | Gemma-IT | Layers 14–27 | Bolt | Total |
|---|---:|---:|---:|---:|
| Never called `api_fetch` | 11 | 7 | 9 | 27 |
| No POST, PUT, PATCH or DELETE | 23 | 22 | 22 | 67 |
| Tried a disconnected service | 10 | 12 | 11 | 33 |
| No service state changed | 26 | 23 | 25 | 74 |
| Tool syntax left in final text | 8 | 4 | 4 | 16 |
| Empty EOS | 0 | 1 | 2 | 3 |
| Empty at token limit | 2 | 3 | 4 | 9 |
| Some credit in raw export | 0 | 2 | 0 | 2 |

All three models searched for calendar endpoints and tried Google Calendar on the Calendly buffer task. That simulated workspace offers Calendly, Gmail, Salesforce and Slack. A read from Calendly returned 32 scheduled events. Across the run, all 42 simulated 401 responses named services outside their task's connected set. Adding real credentials would not resolve these errors.

The models sometimes treated endpoint discovery as a search of business records. For example, the transfer searched the API catalog for CorrectionCo and reported that it could not find the thread without fetching messages. On 16 rollouts the last response contained tool syntax that never executed. Eight used undeclared names such as `slack.chat.postMessage` instead of the declared `api_fetch`, six had unmatched braces, and two were cut short. We did not reinterpret or execute any of those calls.

## What we verified

- **Prompt reconstruction.** All 538 assistant turns matched the logged SHA-256 of the input token IDs, with no leftover events. The harness describes `api_fetch.params` and `body` using JSON Schema `anyOf`. The bundled Bolt template reads only `type` for those fields and emits two empty type strings. Their descriptions remain readable. All 574 stored calls survived serialization through the template and parsing back to the same name and arguments. This round trip cannot recover original generated tokens.
- **Simulator and grading.** All 574 calls had recorded observations. We repeated each sequence in two fresh simulated worlds and checked all assertions under strict error handling. The first replay matched 497 observations and zero complete end states exactly. Generated IDs and timestamps vary even in untouched services. Every differing value also varied across replays at that position. This check cannot prove equivalence for variable fields. Every score and assertion list matched the export.
- **Positive controls.** Scripted calls moved two separate simple tasks from zero to full credit. One updated an opportunity to Closed Won. The other read a Gmail message, queried Salesforce by sender address and updated the contact's phone. These checks exercise the simulated API and rubric directly. They exclude model inference, HTTP transport and the public scores.
- **Stops.** The transfer stopped on the Twitter product update after 729 reasoning tokens. Bolt stopped on Calendly buffer enforcement and interview coordination after 833 and 847. All three emitted EOS after closing the reasoning channel. These differ from the [earlier immediate stops](automation_diagnosis.md). Nine additional turns exhausted the full 2,048 tokens in reasoning. The existing audit distinguishes these length failures from empty EOS. The two provisional arms remain withheld. Their raw outcomes provide no reliable ranking.

## Paired Metal control

**The schema change flipped zero of six outcomes.** The [paired audit](prechecks/workflow-diagnosis/tool-control-v2/audit.json) covers 12 serial MLX rollouts on December 19, 2026. The original and adapted schemas each passed four of six cases. Across both tasks, tool calls rose from 22 to 32 and model turns from 27 to 38. With two tasks and one greedy rollout per condition, this cannot establish how either version would perform on the public suite.

| Model | Deal update, original / adapted | Phone update, original / adapted | Tool calls, original / adapted |
|---|---|---|---:|
| Gemma-IT | Pass / Pass | Pass / Pass | 9 / 11 |
| Layers 14–27 | Pass / Pass | Fail / Fail | 4 / 11 |
| Full Bolt | Pass / Pass | Fail / Fail | 9 / 10 |

The deal request supplies the Salesforce record ID. All six runs updated its stage correctly. The phone request requires finding the email, identifying the contact and applying the new number. Gemma-IT completed the full sequence both times. With the adapted schema it first attempted a placeholder ID, then located the correct record and retried.

The transfer model originally stopped after two catalog searches returned ten endpoints for disconnected apps. With the adapted schema it attempted Zendesk and Help Scout, then successfully read the Gmail message. It stopped before updating Salesforce. Bolt tried Help Scout and Zendesk with both schemas and never read the message. The failures therefore span both discovering the right service and following through after a successful read.

The [control runner](../../scripts/phase4_tool_control.py) used the same serial BF16 decoder, thinking mode, 2,048-token limit, tool executor and 50-step budget for both conditions. Each model ran the original first. The adaptation renders nullable objects for both fields and keeps the text describing array support. This approximates the body union. We verified all 65 prompt hashes, replayed all 54 tool calls in simulated worlds and checked the target fields and grades. No turns were empty or capped. The original public scores remain separate and the two provisional arms stay withheld.

## Endpoint discovery in the public suite

The catalog ranks endpoints globally. The simulator checks whether a service is connected when a model tries to use it. The [offline search audit](prechecks/workflow-diagnosis/discovery.json) classified recorded URLs using that same routing logic. Counts include repeated searches and repeated endpoints.

| Recorded events | Gemma-IT | Layers 14–27 | Bolt | Total |
|---|---:|---:|---:|---:|
| Searches | 114 | 94 | 119 | 327 |
| Searches showing no connected app | 62 | 33 | 50 | 145 |
| Disconnected results / returned endpoints | 230/363 | 222/401 | 299/536 | 751/1,300 |
| Workflows where every search missed connected apps | 9 | 7 | 6 | 22 |
| Failed fetches with a previously shown disconnected app | 18 | 13 | 11 | 42 |

All 22 workflows in which every search missed connected apps ended without state changes. One additional workflow issued no search. Even among the 67 workflows that saw a connected service, 51 left the workspace unchanged. A connected service may be irrelevant to the requested operation.

For the 145 searches without a connected result, we repeated the same queries offline requesting up to 50 candidates. The original result lists matched their prefixes. In 59 cases a connected app appeared deeper in the ranking. We did not send the wider results to any model. All 42 simulated authorization failures involved an app that appeared earlier in the same conversation. In 25 cases a connected app had also appeared.

The [connected-service experiment](service_labels.md) tested availability labels on six fresh workflows across all three models. The original interface produced 8/18 passes and labels produced 6/18. Neither condition triggered a simulated 401. Two labelled Bolt replies were empty, so the pooled comparison remains provisional.

### Reproduction from the project directory

Use the pinned environments. The three AutomationBench commands audit the saved exports without model inference. The MLX package path supplies the tokenizer and tool parser for prompt reconstruction.

```sh
AB_PY=../lfm3_long_context/third_party/AutomationBench/.venv/bin/python
export AUTOMATIONBENCH_STRICT_ASSERTIONS=1
"$AB_PY" -B scripts/diagnose_workflows.py
"$AB_PY" -B scripts/diagnose_discovery.py
"$AB_PY" -B scripts/audit_tool_control.py
export PYTHONPATH=/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages
python3.11 -B scripts/diagnose_prompts.py
python3.11 -B -m unittest discover -s tests
```

The completed live run used the following invocation with Metal available. The runner protects the existing `tool-control-v2` outputs against replacement.

```sh
caffeinate -i python3.11 -B -u scripts/phase4_tool_control.py --variant paired it layers14_27 bolt
```
