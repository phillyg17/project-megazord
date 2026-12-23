"""Thinking-enabled (enable_thinking=True, cap=8192) MBPP-257 & HumanEval-164 probe on M1 Max.

Runs B0, C0, A2, STACK_A2 (and optionally L14_27 / A1 / STACK_C0) with exact same prompts,
greedy decoding, final_answer() thought-channel stripping, and isolated reference graders.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import time
from pathlib import Path

import mlx.core as mx

from grade_human import SOURCE as HE_SOURCE, check as check_he, extract
from local_fast_eval import load_arm_mlx
from qualify_phase4 import RAW as PRE, check_code, digest, load, write
from run_eval import generate
from run_gate import tokens
from score_gate import final_answer
from stage2_eval import RAW as S2_RAW, SEED

ROOT = Path(__file__).resolve().parent.parent
RAW_OUT = ROOT / "models/phase4/thinking_probe"
REP_OUT = ROOT / "reports/phase4/thinking_probe"


def mbpp_rows():
    tasks = load(PRE / "problems.json")
    rows = [(k, tokens(t["prompt"])) for k, t in tasks.items()]
    return sorted(rows, key=lambda x: len(x[1])), tasks


def humaneval_rows():
    tasks = {}
    rows = []
    with gzip.open(HE_SOURCE, "rt") as f:
        for r in map(json.loads, f):
            tasks[r["task_id"]] = r
            p = (
                "Complete the Python function below. Return only the full Python implementation including imports and the function signature. "
                "Omit the docstring, tests and explanation. Use a single Python code block.\n\n"
                "```python\n" + r["prompt"] + "\n```"
            )
            rows.append((r["task_id"], tokens(p)))
    return sorted(rows, key=lambda x: len(x[1])), tasks


def pair(a: dict[str, bool], b: dict[str, bool]) -> dict:
    n = len(a)
    w = sum(bool(a[k]) and not bool(b[k]) for k in a)
    l = sum(bool(b[k]) and not bool(a[k]) for k in a)
    m = w + l
    p = min(1.0, 2.0 * sum(math.comb(m, j) for j in range(min(w, l) + 1)) / (1 << m))
    rng = random.Random(SEED)
    samples = sorted(100.0 * sum(rng.choices([1, -1, 0], weights=[w, l, n - m], k=n)) / n for _ in range(10000))
    return dict(n=n, wins=w, losses=l, net=w - l, delta_pp=100.0 * (w - l) / n, p=p, ci95=[samples[249], samples[9749]])


def run_one(label: str, arm: str, bolt_l14_27: bool, adapter: Path | None, cap: int, batch: int):
    RAW_OUT.mkdir(parents=True, exist_ok=True)
    REP_OUT.mkdir(parents=True, exist_ok=True)
    mbpp_r, mbpp_tasks = mbpp_rows()
    he_r, he_tasks = humaneval_rows()

    need_mbpp = not (REP_OUT / f"{label}-MBPP.json").exists()
    need_he = not (REP_OUT / f"{label}-HumanEval.json").exists()
    if not need_mbpp and not need_he:
        print(f"[{label}] already completed, skipping", flush=True)
        return

    m = load_arm_mlx(arm, adapter, bolt_l14_27=bolt_l14_27)
    for suite, rows, tasks, grader in [
        ("MBPP", mbpp_r, mbpp_tasks, check_code),
        ("HumanEval", he_r, he_tasks, check_he),
    ]:
        rep_path = REP_OUT / f"{label}-{suite}.json"
        if rep_path.exists():
            continue
        mx.random.seed(SEED)
        mx.reset_peak_memory()
        t0 = time.monotonic()
        by_id = {}
        for r in generate(m, rows, cap, batch):
            by_id[r["id"]] = r
        elapsed = time.monotonic() - t0
        peak = mx.get_peak_memory()

        raw_path = RAW_OUT / f"{label}-{suite}.jsonl"
        grades = {}
        tot_tok = 0
        capped = 0
        empty_stops = 0
        thought_ct = 0
        with raw_path.open("w") as f:
            for k, ids in rows:
                r = dict(by_id[k])
                tot_tok += r["tokens"]
                if r["finish"] == "length":
                    capped += 1
                if "<|channel>" in r["answer"]:
                    thought_ct += 1
                ans = final_answer(r["answer"], r["finish"])
                if r["finish"] == "stop" and not ans:
                    empty_stops += 1
                passed = bool(ans) and grader(tasks[k], extract(ans)) == "pass"
                grades[k] = passed
                r["final_answer"] = ans
                r["passed"] = passed
                r["prompt_sha256"] = digest(ids)
                f.write(json.dumps(r) + "\n")

        summary = dict(
            label=label,
            suite=suite,
            thinking=True,
            cap=cap,
            batch=batch,
            n=len(rows),
            passed=sum(grades.values()),
            pct=100.0 * sum(grades.values()) / len(rows),
            tokens=tot_tok,
            avg_tokens=tot_tok / len(rows),
            seconds=elapsed,
            tok_s=tot_tok / elapsed,
            peak_GB=peak / 1e9,
            capped=capped,
            empty_stops=empty_stops,
            thought_count=thought_ct,
            grades=grades,
        )
        write(rep_path, summary)
        print(
            f"[{label:8s} {suite:9s} THINK cap={cap}] {summary['passed']:3d}/{summary['n']} ({summary['pct']:5.1f}%) | "
            f"avg_tok={summary['avg_tokens']:6.0f} | cap={capped} | empty={empty_stops} | "
            f"{summary['tok_s']:.1f} tok/s ({elapsed:.1f}s) | peak={summary['peak_GB']:.2f} GB",
            flush=True,
        )
    del m
    mx.clear_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cap", type=int, default=8192)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--models", default="B0,C0,A2,STACK_A2")
    args = p.parse_args()

    specs = {
        "B0": ("B0", False, None),
        "L14_27": ("B0", True, None),
        "C0": ("C0", False, S2_RAW / "C0.safetensors"),
        "A1": ("A1", False, S2_RAW / "A1.safetensors"),
        "A2": ("A2", False, S2_RAW / "A2.safetensors"),
        "STACK_A2": ("A2", True, S2_RAW / "STACK_A2.safetensors"),
        "STACK_C0": ("C0", True, S2_RAW / "STACK_C0.safetensors"),
    }
    chosen = [m.strip() for m in args.models.split(",") if m.strip()]
    for label in chosen:
        arm, bolt, adp = specs[label]
        run_one(label, arm, bolt, adp, args.cap, args.batch)

    # Print paired comparison summary vs B0 and C0
    summary = {"cap": args.cap, "batch": args.batch, "models": {}, "paired": {}}
    for suite in ("MBPP", "HumanEval"):
        grades = {}
        for label in chosen:
            d = load(REP_OUT / f"{label}-{suite}.json")
            summary["models"].setdefault(label, {})[suite] = {k: v for k, v in d.items() if k != "grades"}
            grades[label] = d["grades"]
        summary["paired"][suite] = {}
        for label in chosen:
            if label != "B0" and "B0" in grades:
                r = pair(grades[label], grades["B0"])
                summary["paired"][suite][f"{label}-vs-B0"] = r
                print(f"PAIRED {suite:9s} {label:8s} vs B0: +{r['wins']}/-{r['losses']} (net {r['net']:+d}, {r['delta_pp']:+.2f}pp, p={r['p']:.4g})", flush=True)
            if label not in ("B0", "C0") and "C0" in grades:
                r = pair(grades[label], grades["C0"])
                summary["paired"][suite][f"{label}-vs-C0"] = r
                print(f"PAIRED {suite:9s} {label:8s} vs C0: +{r['wins']}/-{r['losses']} (net {r['net']:+d}, {r['delta_pp']:+.2f}pp, p={r['p']:.4g})", flush=True)
    write(REP_OUT / "summary.json", summary)
    print("THINKING_PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
