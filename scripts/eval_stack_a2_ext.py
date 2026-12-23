"""External capability benchmarks for STACK_A2 (and optional baselines) on M1 Max MLX.

Suites:
  - AIME32K : AIME 2026 (30 problems), enable_thinking=True, cap=32768
  - MATH500 : HuggingFaceH4/MATH-500 (500 problems), enable_thinking=True, cap=8192
  - LCBv6   : LiveCodeBench release_v6 standard window (2024-08-01..2025-05-01, 454 problems),
              enable_thinking=True, cap=16384

All generations checkpoint incrementally per item to JSONL and resume cleanly.
"""
from __future__ import annotations

import argparse
import base64
import json
import pickle
import re
import time
import zlib
from pathlib import Path

import mlx.core as mx

from local_fast_eval import load_arm_mlx
from qualify_phase4 import digest, write
from run_eval import generate
from run_gate import tokens
from score_eval import DATA as EVAL_DATA, lines, score_math
from score_gate import final_answer
from stage2_eval import RAW as S2_RAW, SEED

ROOT = Path(__file__).resolve().parent.parent
EXT_DIR = ROOT / "models/phase4/ext_bench"
RAW_OUT = ROOT / "models/phase4/ext_bench/outputs"
REP_OUT = ROOT / "reports/phase4/ext_bench"

LCB_SYS_PROMPT = (
    "You are an expert Python programmer. You will be given a question (problem specification) "
    "and will generate a correct Python program that matches the specification and passes all tests."
)


def load_aime32k():
    rows = []
    meta = {}
    probs = lines(EVAL_DATA / "aime2026.jsonl")
    key = lines(EVAL_DATA / "aime_key.jsonl")
    assert len(probs) == len(key) == 30
    for r, a in zip(probs, key):
        pid = r["problem_id"]
        p = r["statement"] + "\nGive your final integer answer in \\boxed{}."
        rows.append((pid, tokens(p)))
        meta[pid] = dict(id=pid, answer=a["answer"])
    return sorted(rows, key=lambda x: len(x[1])), meta


def load_math500():
    src = EXT_DIR / "math500/test.jsonl"
    rows = []
    meta = {}
    for idx, r in enumerate(map(json.loads, src.read_text().splitlines())):
        uid = r.get("unique_id") or f"math500_{idx}"
        p = (
            "Solve the following math problem step by step and put your final answer inside \\boxed{}.\n\n"
            + r["problem"]
        )
        rows.append((uid, tokens(p)))
        meta[uid] = dict(id=uid, answer=r["answer"], subject=r.get("subject", ""), level=r.get("level", 0))
    return sorted(rows, key=lambda x: len(x[1])), meta


def load_lcb_v6(start_date: str = "2024-08-01", end_date: str = "2025-05-02"):
    lcb_dir = EXT_DIR / "lcb_v6"
    seen = {}
    for fn in sorted(lcb_dir.glob("test*.jsonl")):
        for line in fn.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            dt = str(r.get("contest_date", ""))[:10]
            if start_date <= dt < end_date:
                qid = r["question_id"]
                seen[qid] = r
    rows = []
    meta = {}
    for qid in sorted(seen):
        r = seen[qid]
        starter = (r.get("starter_code") or "").strip()
        if starter:
            fmt = (
                "You will use the following starter code to write the solution to the problem and enclose your code within delimiters.\n"
                f"```python\n{starter}\n```"
            )
        else:
            fmt = (
                "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). "
                "Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n"
                "```python\n# YOUR CODE HERE\n```"
            )
        prompt = f"{LCB_SYS_PROMPT}\n\n### Question:\n{r['question_content']}\n\n### Format: {fmt}\n\n### Answer: (use the provided format with backticks)\n"
        rows.append((qid, tokens(prompt)))
        meta[qid] = dict(
            id=qid,
            contest_date=r.get("contest_date", ""),
            platform=r.get("platform", ""),
            difficulty=r.get("difficulty", ""),
            has_starter=bool(starter),
        )
    return sorted(rows, key=lambda x: len(x[1])), meta


def export_prompts_json(suite: str, rows: list[tuple[str, list[int]]]):
    out = EXT_DIR / f"prompts_{suite}.json"
    out.write_text(json.dumps([{"id": k, "tokens": ids} for k, ids in rows]))
    print(f"Exported {len(rows)} prompts -> {out}", flush=True)


def run_suite(label: str, arm: str, bolt: bool, adapter: Path | None, suite: str, cap: int, batch: int):
    RAW_OUT.mkdir(parents=True, exist_ok=True)
    REP_OUT.mkdir(parents=True, exist_ok=True)

    if suite == "AIME32K":
        rows, meta = load_aime32k()
    elif suite == "MATH500":
        rows, meta = load_math500()
    elif suite == "LCBv6":
        rows, meta = load_lcb_v6()
    else:
        raise ValueError(suite)

    export_prompts_json(suite, rows)
    out_path = RAW_OUT / f"{label}-{suite}.jsonl"
    done = {}
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r
    todo = [(k, ids) for k, ids in rows if k not in done]
    print(f"[{label} {suite} cap={cap} bs={batch}] total={len(rows)} done={len(done)} todo={len(todo)}", flush=True)

    if todo:
        m = load_arm_mlx(arm, adapter, bolt_l14_27=bolt)
        mx.random.seed(SEED)
        mx.reset_peak_memory()
        t0 = time.monotonic()
        gen_tok = 0
        gen_n = 0
        with out_path.open("a", buffering=1) as f:
            for r in generate(m, todo, cap, batch):
                r = dict(r)
                r["final_answer"] = final_answer(r["answer"], r["finish"])
                f.write(json.dumps(r) + "\n")
                done[r["id"]] = r
                gen_tok += r["tokens"]
                gen_n += 1
                if gen_n % 10 == 0 or gen_n == len(todo):
                    dt = time.monotonic() - t0
                    print(
                        f"[{label} {suite}] {len(done)}/{len(rows)} | {gen_tok} tok | "
                        f"{gen_tok/max(dt,1e-6):.1f} tok/s | elapsed={dt:.1f}s | peak={mx.get_peak_memory()/1e9:.2f} GB",
                        flush=True,
                    )
        elapsed = time.monotonic() - t0
        peak = mx.get_peak_memory() / 1e9
        del m
        mx.clear_cache()
    else:
        elapsed = 0.0
        peak = 0.0

    # Quick summary (exact grading for AIME32K inline; MATH500 & LCBv6 graded via dedicated grader script)
    all_rows = [done[k] for k, _ in rows]
    tot_tok = sum(r["tokens"] for r in all_rows)
    capped = sum(r["finish"] == "length" for r in all_rows)
    empty = sum(r["finish"] == "stop" and not r["final_answer"] for r in all_rows)
    summary = dict(
        label=label,
        suite=suite,
        cap=cap,
        batch=batch,
        n=len(all_rows),
        tokens=tot_tok,
        avg_tokens=tot_tok / len(all_rows),
        capped=capped,
        empty_stops=empty,
        run_seconds=elapsed,
        run_tok_s=(gen_tok / elapsed) if elapsed > 0 else None,
        peak_GB=peak,
    )
    if suite == "AIME32K":
        grades = {}
        for r in all_rows:
            ans_str = r["final_answer"]
            pred, _ = score_math({"answer": ans_str, "finish": r["finish"]})
            grades[r["id"]] = pred == meta[r["id"]]["answer"]
        summary["passed"] = sum(grades.values())
        summary["pct"] = 100.0 * summary["passed"] / len(grades)
        summary["grades"] = grades
        print(
            f"[{label} AIME32K RESULT] {summary['passed']}/{summary['n']} ({summary['pct']:.1f}%) | "
            f"avg_tok={summary['avg_tokens']:.0f} | capped={capped} | empty={empty}",
            flush=True,
        )
    write(REP_OUT / f"{label}-{suite}-gen.json", summary)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="STACK_A2", choices=["STACK_A2", "B0", "A2", "C0", "STACK_C0"])
    p.add_argument("--suite", required=True, choices=["AIME32K", "MATH500", "LCBv6"])
    p.add_argument("--cap", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    args = p.parse_args()

    specs = {
        "B0": ("B0", False, None),
        "C0": ("C0", False, S2_RAW / "C0.safetensors"),
        "A2": ("A2", False, S2_RAW / "A2.safetensors"),
        "STACK_A2": ("A2", True, S2_RAW / "STACK_A2.safetensors"),
        "STACK_C0": ("C0", True, S2_RAW / "STACK_C0.safetensors"),
    }
    defaults = {
        "AIME32K": (32768, 15),
        "MATH500": (8192, 48),
        "LCBv6": (16384, 24),
    }
    cap = args.cap or defaults[args.suite][0]
    batch = args.batch or defaults[args.suite][1]
    arm, bolt, adp = specs[args.model]
    run_suite(args.model, arm, bolt, adp, args.suite, cap, batch)


if __name__ == "__main__":
    main()
