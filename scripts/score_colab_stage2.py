"""Score Colab-generated Stage 2 outputs locally using Astra's exact graders & compute paired stats."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from pathlib import Path

from stage2_eval import RAW, OUT, CAP, SEED, score as astra_score
from stage2_compare import pair, ALL as BASE_ALL
from stage1_data import RAW as TRAIN
from qualify_phase4 import load, write, check_code
from grade_human import extract
from score_gate import final_answer


def normalize_jsonl(src: Path, dst: Path, thinking: bool):
    """Apply Astra's exact final_answer() postprocessing (strips <|channel>thought...<channel|>) before scoring."""
    rows = [json.loads(l) for l in src.read_text().splitlines()]
    with dst.open("w") as f:
        for r in rows:
            r = dict(r)
            if thinking or "<|channel>" in r.get("answer", ""):
                r["answer"] = final_answer(r["answer"], r["finish"])
            f.write(json.dumps(r) + "\n")
    return dst


def score_dev_single(src: Path, arm: str):
    pool = {t["id"]: t for t in load(TRAIN / "pool.json") if t["split"] == "dev" and t["kind"] == "single"}
    rows = [json.loads(l) for l in src.read_text().splitlines()]
    grades = {}
    for r in rows:
        t = pool[r["id"]]
        ans = final_answer(r["answer"], r["finish"])
        grades[r["id"]] = bool(ans) and check_code(t, extract(ans)) == "pass"
    passed = sum(grades.values())
    toks = sum(r["tokens"] for r in rows)
    secs = sum(r["seconds"] for r in rows)
    res = dict(arm=arm, passed=passed, total=len(grades), tok_s=toks / max(secs, 1e-6), grades=grades)
    write(OUT / f"{arm}-dev_single.json", res)
    print(f"[{arm} dev_single] {passed}/{len(grades)} ({100*passed/len(grades):.1f}%) | {res['tok_s']:.1f} tok/s", flush=True)
    return res


def score_suite(src: Path, arm: str, suite: str):
    thinking = suite not in ("MBPP", "HumanEval")
    inputs_json = OUT / f"{suite}-inputs.json"
    if not inputs_json.exists():
        prompts = load(TRAIN.parent / "colab_bundles" / f"prompts_{suite}.json")
        write(inputs_json, dict(
            cap=CAP[suite], thinking=thinking,
            prompt_tokens={p["id"]: p["prompt_sha256"] for p in prompts},
            serial=False, greedy=True, seed=SEED,
        ))
    dst = RAW / f"{arm}-{suite}.jsonl"
    normalize_jsonl(src, dst, thinking=thinking)
    astra_score(dst, arm, suite)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("suite")
    p.add_argument("src")
    args = p.parse_args()
    if args.suite == "dev_single":
        score_dev_single(Path(args.src), args.arm)
    else:
        score_suite(Path(args.src), args.arm, args.suite)
