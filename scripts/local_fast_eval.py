"""Fast batched MLX evaluator for C0/A1/A2/B0 on M1 Max (runs in parallel with Colab L4)."""
import argparse, json, sys, time
from pathlib import Path
import mlx.core as mx
from stage2_eval import RAW, OUT, CAP, SEED, items, score
from stage2_train import model as build_arm, restore, parameters
from stage1_data import RAW as TRAIN, checksum
from stage1_generate import CODE_INSTRUCTION
from stage1_repair import TOOLS, rollout
from qualify_phase4 import load, write, check_code, digest
from score_gate import final_answer
from grade_human import extract
from run_eval import generate, template, encode


def load_arm_mlx(arm: str, adapter_path: Path | None = None, bolt_l14_27: bool = False):
    if bolt_l14_27:
        from transfer_model import build as build_transfer
        from phase4_arch import attach, COUNTS
        from mlx.utils import tree_flatten
        mx.random.seed(SEED)
        m = build_transfer("middle", list(range(14, 28)))
        if arm != "B0":
            lm = attach(m.language_model, arm)
            params = dict(tree_flatten(lm.trainable_parameters()))
            assert sum(t.size for t in params.values()) == COUNTS[arm]
            p = adapter_path or (RAW / f"{arm}.safetensors")
            restore(m, p)
        return m
    m = build_arm(arm)
    if arm != "B0":
        p = adapter_path or (RAW / f"{arm}.safetensors")
        restore(m, p)
    return m


def run_batched_suite(m, label: str, suite: str, batch: int):
    rows = items(suite)
    inputs_json = OUT / f"{suite}-inputs.json"
    if not inputs_json.exists():
        write(inputs_json, dict(
            cap=CAP[suite], thinking=suite not in ("MBPP", "HumanEval"),
            prompt_tokens={k: digest(ids) for k, ids in rows},
            serial=False, greedy=True, seed=SEED,
        ))
    out_path = RAW / f"{label}-{suite}.jsonl"
    mx.random.seed(SEED)
    mx.reset_peak_memory()
    t0 = time.monotonic()
    by_id = {}
    for r in generate(m, rows, CAP[suite], batch):
        by_id[r["id"]] = r
    elapsed = time.monotonic() - t0
    peak = mx.get_peak_memory()
    per_sec = elapsed / len(rows)
    with out_path.open("w") as f:
        for k, ids in rows:
            r = dict(by_id[k])
            r["seconds"] = per_sec
            r["peak_bytes"] = peak
            r["prompt_sha256"] = digest(ids)
            r["answer"] = final_answer(r["answer"], r["finish"])
            f.write(json.dumps(r) + "\n")
    tot_tok = sum(by_id[k]["tokens"] for k, _ in rows)
    print(f"[{label} {suite} MLX bs={batch}] {len(rows)} items | {tot_tok} tok | {tot_tok/elapsed:.1f} tok/s | {elapsed:.1f}s | peak={peak/1e9:.2f} GB", flush=True)
    if suite not in ("IFBench", "IFEval"):
        score(out_path, label, suite)


def run_dev_and_repo(m, label: str, group: str):
    """Run Astra's exact dev (100 single + 30 repair) or repo (12 NetworkX/SymPy repairs) in macOS sandbox."""
    from mlx_lm.tool_parsers.gemma4 import parse_tool_call
    import re
    if group == "dev_repair":
        ids = load(TRAIN / "dev.json")["ids"]
        pool = {t["id"]: t for t in load(TRAIN / "pool.json") if t["split"] == "dev"}
        cases = [pool[k] for k in ids if pool[k]["kind"] == "repair"]
    elif group == "dev_single":
        ids = load(TRAIN / "dev.json")["ids"]
        pool = {t["id"]: t for t in load(TRAIN / "pool.json") if t["split"] == "dev"}
        cases = [pool[k] for k in ids if pool[k]["kind"] == "single"]
        req = []
        for t in cases:
            txt = template.render(
                messages=[{"role": "user", "content": CODE_INSTRUCTION + t["prompt"]}],
                tools=[], bos_token="<bos>", enable_thinking=False,
                conversational_mode=False, add_generation_prompt=True,
            )
            req.append((t["id"], encode(txt)))
        t0 = time.monotonic()
        res = {r["id"]: r for r in generate(m, req, 1024, 24)}
        elapsed = time.monotonic() - t0
        grades = {}
        tot_tok = 0
        for t in cases:
            r = res[t["id"]]
            tot_tok += r["tokens"]
            ans = final_answer(r["answer"], r["finish"])
            grades[t["id"]] = bool(ans) and check_code(t, extract(ans)) == "pass"
        out = dict(arm=label, passed=sum(grades.values()), total=len(grades), tok_s=tot_tok / elapsed, grades=grades)
        write(OUT / f"{label}-dev_single.json", out)
        print(f"[{label} dev_single MLX] {out['passed']}/{out['total']} | {out['tok_s']:.1f} tok/s ({elapsed:.1f}s)", flush=True)
        return
    else:
        assert group == "repo"
        cases = load(TRAIN / "held.json")

    mx.random.seed(SEED)
    out_jsonl = RAW / f"{label}-{group}.jsonl"
    rows = []
    t0 = time.monotonic()
    for t in cases:
        k = t["id"]
        stats = dict(id=k, kind=t["kind"], tokens=0, seconds=0.0, turns=0, passed=False)

        def respond(msgs):
            txt = template.render(
                messages=msgs, tools=TOOLS, bos_token="<bos>", enable_thinking=False,
                conversational_mode=False, add_generation_prompt=True,
            )
            ids = encode(txt)
            ts = time.monotonic()
            item, = generate(m, [(k, ids)], 1024, 1)
            mx.synchronize()
            stats["seconds"] += time.monotonic() - ts
            stats["tokens"] += item["tokens"]
            stats["turns"] += 1
            out_txt = final_answer(item["answer"], item["finish"])
            match = re.fullmatch(r"<\|tool_call>(.*?)<tool_call\|>", out_txt, re.S)
            if not match:
                return None
            try:
                fn = parse_tool_call(match[1])
                if not isinstance(fn, dict) or not isinstance(fn.get("arguments"), dict) or not fn.get("name"):
                    return None
                return fn
            except (KeyError, TypeError, ValueError, IndexError):
                return None

        try:
            _, events = rollout(t, respond)
        except ValueError as e:
            stats["reason"] = str(e)
        else:
            stats.update(passed=True, events=events)
        rows.append(stats)
    out_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    grades = {r["id"]: r["passed"] for r in rows}
    summary = dict(
        arm=label, group=group, passed=sum(grades.values()), total=len(grades),
        seconds=time.monotonic() - t0, grades=grades, raw=checksum(out_jsonl),
    )
    write(OUT / f"{label}-{group}.json", summary)
    print(f"[{label} {group} MLX] {summary['passed']}/{summary['total']} ({summary['seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["B0", "C0", "A1", "A2"])
    p.add_argument("--label", default=None)
    p.add_argument("--adapter", default=None)
    p.add_argument("--bolt-l14-27", action="store_true")
    p.add_argument("--suites", required=True)
    p.add_argument("--batch", type=int, default=20)
    args = p.parse_args()
    lbl = args.label or args.arm
    m = load_arm_mlx(args.arm, Path(args.adapter) if args.adapter else None, bolt_l14_27=args.bolt_l14_27)
    for s in args.suites.split(","):
        if s in ("dev_single", "dev_repair", "repo"):
            run_dev_and_repo(m, lbl, s)
        else:
            bs = min(16, args.batch) if s == "AIME" else args.batch
            run_batched_suite(m, lbl, s, bs)
