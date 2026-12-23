# MEGAZORD · First benchmark run

We compared four sets of BF16 weights on the same Apple M1 Max with 64 GB of unified memory. All runs used the Gemma 4 E4B-IT tokenizer, its single-turn chat template, thinking disabled, no tools, and deterministic greedy decisions. The text checkpoints share the same architecture. We applied each [reversible transfer](../phase1/patches.json) separately to Gemma-IT, verified the resulting BF16 bits in MLX, and loaded the full Bolt weights separately.

All prompts were sorted by length. Each benchmark used identical prompts and settings across the four models. The evaluator saved a digest of each ordered set of input IDs and checked the digest across variants. We kept all responses and benchmark material in the ignored local directory `models/eval`. Only aggregate results and per-item correctness indicators appear in this report.

## Tasks and scoring

| Task | Full size | Decision |
|---|---:|---|
| [GPQA Diamond](https://huggingface.co/datasets/Idavidrein/gpqa) | 198 | Highest next-token score among A, B, C and D |
| [HumanEval](https://github.com/openai/human-eval) | 164 | One submitted implementation per task, evaluated with the original Python tests |
| [AIME 2026 I and II](https://huggingface.co/datasets/kumarjau1998/AIME2026/tree/164ef934aec98931a0182b82494a0836f0bdb3bb) | 30 | Exact integer match against the [upstream key](https://huggingface.co/datasets/math-ai/aime26/tree/79037aebdb6580008fb960d17cb21fd3099083e3) |

**GPQA Diamond.** We reused the local WSP study’s fixed option order. The verifier checks all questions, all four alternatives and the correct options against the publisher CSV. We read the last actual prompt position before right padding and use the four tied output embeddings with float32 accumulation and Gemma’s logit soft cap. Each choice corresponds to one token. The model must choose immediately, with no generated explanation. This protocol can be sensitive to letter preferences. An initial check at 12 fixed positions per variant found that the batch shape could change the selected letter. We then repeated the entire benchmark one prompt at a time with the same scoring function, including the same float32 projection. Both results are retained. The unpadded run measures sensitivity to batching and does not add independent items to the sample.

**HumanEval.** The prompt asks for a complete Python implementation, without tests or an explanation, in a single code block. The limit is 512 generated tokens. We extract the first Python block or use the raw submission when no block is present. The original imports and helpers before the requested function remain available. We execute the implementation as submitted, including any incomplete code, and run the original check function. One passing submission counts as one success. All 164 canonical solutions must pass first. Each submission runs in a separate macOS sandbox that denies file writes, child processes and networking. CPU time is limited to three seconds per submission.

**AIME.** The prompt asks for a concise written solution and a boxed integer. We used the curated statements for I-10 and I-13, which fix transcription errors in the upstream text. The other 28 statements match exactly. Only the question text goes into the prompt. The model sees no reference solution. We accept the last boxed integer or a terminal integer in a final equation, explicit answer or standalone line. Truncated, out-of-range and unparseable answers count as incorrect. The parser recognizes final congruences modulo 1,000. We reviewed the ends of stopped solutions for formatting variations and applied one extraction rule to every variant. We report the original 1,024-token run separately. After observing frequent truncation, we allowed up to 2,048 more tokens on every unfinished response. The continuation uses the same question and the exact saved answer text re-encoded with the same tokenizer. Naturally stopped responses remain unchanged. We never select the better of two attempts.

**Continuation details.** All 94 unfinished AIME responses retained their original text. Re-encoding that text produced the original token count on 93 responses. Bolt’s AIME I-10 prefix re-encoded to 1,023 tokens instead of 1,024. We kept its original text and gave it the same additional allowance. The answer was incorrect. The extension preserves text and does not guarantee an identical numerical trajectory to uninterrupted decoding.

**Interpretation.** Each score covers the complete set once. The AIME continuation is an extension of the same attempts. Each AIME problem is worth 3.33 percentage points. The paired tables record how many individual tasks changed from incorrect to correct and vice versa. The two-sided exact paired tests use a fair binomial distribution on discordant outcomes, with no multiplicity adjustment. The comparisons are exploratory. Published model-card scores may use different generation, reasoning and sampling protocols.

## Reproduction

Use the [pinned checkpoints](../../checkpoints.json) and [Phase 1 setup](../phase1/methods.md) first. Use Python 3.11 with the local MLX-LM build `0.32.3.dev8+g0d4d3d04f`, NumPy, Jinja2 and Tokenizers. The local grader uses Homebrew Python 3.11 on macOS. Place the datasets under the paths used in [run_eval.py](../../scripts/run_eval.py) and [score_eval.py](../../scripts/score_eval.py). The scoring script includes source hashes and checks the original GPQA CSV against the local option order. Run in a clean results directory for fresh generations. The scripts resume existing outputs when present.

```sh
python3.11 scripts/run_eval.py
python3.11 -IBS scripts/grade_human.py reference it middle early bolt
python3.11 scripts/score_eval.py
python3.11 scripts/finish_math.py
python3.11 scripts/check_gpqa.py
python3.11 scripts/score_eval.py --extended
```

Generation uses continuous batching with up to 48 active sequences and eight prefill requests at a time. The MLX runner projects only the final position into vocabulary logits. The controlled comparison uses the same stopping tokens for all four variants. The extended report preserves the initial scores. In the paired CSV, `gpqa` is the original batched run and `individual` is the unpadded check. The rows labeled `aime` and `continued` correspond to the 1,024- and 3,072-token limits. The `human` rows record HumanEval pass@1. A 1 means correct and a 0 means incorrect.
