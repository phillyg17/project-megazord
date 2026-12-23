"""Exact graders for MATH-500 (SymPy + LaTeX normalization) and LiveCodeBench v6 (isolated subprocess)."""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXT_DIR = ROOT / "models/phase4/ext_bench"
RAW_OUT = EXT_DIR / "outputs"
REP_OUT = ROOT / "reports/phase4/ext_bench"


# ---------------------------------------------------------------------------
# MATH-500 Grader (Hendrycks MATH / SymPy equivalence)
# ---------------------------------------------------------------------------
def extract_boxed(text: str) -> str | None:
    if not text:
        return None
    idx = text.rfind("\\boxed{")
    if idx != -1:
        i = idx + len("\\boxed{")
        depth = 1
        out = []
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
                out.append(ch)
            elif ch == "}":
                depth -= 1
                if depth > 0:
                    out.append(ch)
            else:
                out.append(ch)
            i += 1
        if depth == 0:
            return "".join(out).strip()
    # Fallback: \fbox{...} or last line "$...$"
    m = re.findall(r"\\fbox\{([^}]*)\}", text)
    if m:
        return m[-1].strip()
    return None


def norm_latex(s: str) -> str:
    s = s.strip()
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "")
    s = s.replace("\\ ", " ")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\circ", "")
    s = s.replace("\\%", "%")
    # Strip \mbox{...}, \text{...}, \mathrm{...}, \textbf{...} wrappers
    s = re.sub(r"\\(?:text|mbox|mathrm|textbf|operatorname)\{([^}]*)\}", r" \1 ", s)
    # Strip trailing unit words / ordinal suffixes when comparing numeric expressions
    s = re.sub(r"\^\{\s*(?:th|st|nd|rd)\s*\}", "", s, flags=re.I)
    s = re.sub(r"\b(?:inches|inch|cm|mm|m|km|ft|feet|miles|degrees|degree|cents|dollars|units|grade|square|sq)\b(?:\^2|\^3)?", "", s, flags=re.I)
    s = s.rstrip(". ")
    # Expand shorthand \frac a b, \frac ab, \frac{a}b, \frac a{b}
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*\{([^{}]+)\}", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*\{([^{}]+)\}\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])", r"\\sqrt{\1}", s)
    # Normalize single-token subscripts _{5} -> _5
    s = re.sub(r"_\{([0-9a-zA-Z])\}", r"_\1", s)
    return re.sub(r"\s+", "", s)


def _strip_var_prefix(s: str) -> str:
    # Strip leading "x=" or "x\in"
    m = re.match(r"^[a-zA-Z](?:=|\\in)(.+)$", s)
    return m.group(1) if m else s


def _ineq_to_interval(s: str) -> str | None:
    # Convert "a < var <= b" into "(a,b]" etc.
    m = re.fullmatch(r"(.+?)(<|\\le|<=)(?:[a-zA-Z]|\\[a-zA-Z]+)(<|\\le|<=)(.+)", s)
    if not m:
        return None
    lo, op1, op2, hi = m.groups()
    lb = "[" if op1 in ("\\le", "<=") else "("
    rb = "]" if op2 in ("\\le", "<=") else ")"
    return f"{lb}{lo},{hi}{rb}"


def _expand_pm(s: str) -> list[str] | None:
    if "\\pm" not in s:
        return None
    a, b = s.split("\\pm", 1)
    return [f"{a}-{b}", f"{a}+{b}"]


def _extract_matrix_entries(s: str) -> list[str] | None:
    m = re.fullmatch(r"\\begin\{[pbv]?matrix\}(.*)\\end\{[pbv]?matrix\}", s)
    if not m:
        return None
    return [cell.strip() for row in m.group(1).split("\\\\") for cell in row.split("&") if cell.strip()]


def latex_to_sympy(expr_str: str):
    import sympy as sp

    s = norm_latex(expr_str)
    # Replace \frac{a}{b} iteratively
    for _ in range(8):
        m = re.search(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", s)
        if not m:
            break
        s = s[: m.start()] + f"(({m.group(1)})/({m.group(2)}))" + s[m.end() :]
    for _ in range(8):
        m = re.search(r"\\sqrt\{([^{}]+)\}", s)
        if not m:
            break
        s = s[: m.start()] + f"sqrt({m.group(1)})" + s[m.end() :]
    s = s.replace("\\pi", "pi").replace("\\infty", "oo").replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("^", "**").replace("{", "(").replace("}", ")")
    # Strip trailing %
    if s.endswith("%"):
        s = s[:-1]
    # Insert implicit multiplication (e.g., 2pi, 3sqrt, )(, 2x)
    s = re.sub(r"(\d)(pi|sqrt|oo|[a-zA-Z]\b|\()", r"\1*\2", s)
    s = re.sub(r"(\))(\d|pi|sqrt|[a-zA-Z]\b|\()", r"\1*\2", s)
    s = s.replace(",", "")
    return sp.sympify(s, locals={"pi": sp.pi, "sqrt": sp.sqrt, "oo": sp.oo, "i": sp.I})


def math_equal(pred: str | None, gold: str) -> bool:
    if not pred:
        return False
    np_, ng_ = norm_latex(pred), norm_latex(gold)
    if np_.lower() == ng_.lower():
        return True
    # Strip variable assignment or membership prefix (e.g., x=5, x\in[-2,7])
    sp_, sg_ = _strip_var_prefix(np_), _strip_var_prefix(ng_)
    if sp_.lower() == sg_.lower():
        return True
    # Strip trailing % or base subscript _b when comparing bare numbers
    if sp_.rstrip("%") == sg_.rstrip("%") and sp_.rstrip("%"):
        return True
    if re.fullmatch(r"\d+_\d+", sg_) and sp_ == sg_.split("_")[0]:
        return True
    if re.fullmatch(r"\d+_\d+", sp_) and sg_ == sp_.split("_")[0]:
        return True
    # Inequality <-> interval equivalence (e.g. 3 < \lambda \le 4 vs (3,4])
    iv_p = _ineq_to_interval(sp_)
    if iv_p and iv_p == sg_:
        return True
    iv_g = _ineq_to_interval(sg_)
    if iv_g and sp_ == iv_g:
        return True
    # Matrix element-wise equivalence
    mp, mg = _extract_matrix_entries(sp_), _extract_matrix_entries(sg_)
    if mp is not None and mg is not None and len(mp) == len(mg):
        return all(math_equal(a, b) for a, b in zip(mp, mg))
    # \pm expansion vs comma-separated pair
    epm_g = _expand_pm(sg_)
    if epm_g and "," in sp_:
        ps = [x.strip() for x in sp_.split(",")]
        if len(ps) == 2 and (
            (math_equal(ps[0], epm_g[0]) and math_equal(ps[1], epm_g[1]))
            or (math_equal(ps[0], epm_g[1]) and math_equal(ps[1], epm_g[0]))
        ):
            return True
    # Ordered tuple / interval comparison
    if (sp_.startswith(("(", "[")) and sp_.endswith((")", "]")) and sg_.startswith(("(", "[")) and sg_.endswith((")", "]"))):
        if sp_[0] == sg_[0] and sp_[-1] == sg_[-1]:
            ps = [x.strip() for x in sp_[1:-1].split(",")]
            gs = [x.strip() for x in sg_[1:-1].split(",")]
            if len(ps) == len(gs) and len(ps) > 1:
                return all(math_equal(a, b) for a, b in zip(ps, gs))
    # Unordered comma-separated solution sets (e.g. 1,-2 vs -2,1)
    if "," in sp_ and "," in sg_ and not sp_.startswith(("(", "[")) and not sg_.startswith(("(", "[")):
        ps = [x.strip() for x in sp_.split(",")]
        gs = [x.strip() for x in sg_.split(",")]
        if len(ps) == len(gs) and len(ps) > 1:
            used = [False] * len(gs)
            ok_all = True
            for a in ps:
                matched = False
                for j, b in enumerate(gs):
                    if not used[j] and math_equal(a, b):
                        used[j] = True
                        matched = True
                        break
                if not matched:
                    ok_all = False
                    break
            if ok_all:
                return True
    try:
        import sympy as sp
        ep = latex_to_sympy(sp_)
        eg = latex_to_sympy(sg_)
        if sp.simplify(ep - eg) == 0:
            return True
        if ep.is_number and eg.is_number:
            if abs(complex(ep.evalf()) - complex(eg.evalf())) < 1e-6:
                return True
    except Exception:
        pass
    return False


def grade_math500(label: str):
    gold_map = {}
    for idx, r in enumerate(map(json.loads, (EXT_DIR / "math500/test.jsonl").read_text().splitlines())):
        uid = r.get("unique_id") or f"math500_{idx}"
        gold_map[uid] = r
    src = RAW_OUT / f"{label}-MATH500.jsonl"
    rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
    grades = {}
    by_level = {}
    by_subject = {}
    for r in rows:
        uid = r["id"]
        g = gold_map[uid]
        pred = extract_boxed(r.get("final_answer") or "")
        ok = bool(r.get("finish") == "stop" and math_equal(pred, g["answer"]))
        grades[uid] = ok
        lvl = str(g.get("level", 0))
        by_level.setdefault(lvl, [0, 0])
        by_level[lvl][0] += int(ok)
        by_level[lvl][1] += 1
        subj = g.get("subject", "unknown")
        by_subject.setdefault(subj, [0, 0])
        by_subject[subj][0] += int(ok)
        by_subject[subj][1] += 1

    passed = sum(grades.values())
    n = len(grades)
    tot_tok = sum(r["tokens"] for r in rows)
    capped = sum(r["finish"] == "length" for r in rows)
    out = dict(
        label=label,
        suite="MATH500",
        n=n,
        passed=passed,
        pct=100.0 * passed / n,
        avg_tokens=tot_tok / n,
        capped=capped,
        by_level={k: dict(passed=v[0], total=v[1], pct=100.0 * v[0] / v[1]) for k, v in sorted(by_level.items())},
        by_subject={k: dict(passed=v[0], total=v[1], pct=100.0 * v[0] / v[1]) for k, v in sorted(by_subject.items())},
        grades=grades,
    )
    REP_OUT.mkdir(parents=True, exist_ok=True)
    (REP_OUT / f"{label}-MATH500.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"[{label} MATH-500] {passed}/{n} ({out['pct']:.1f}%) | avg_tok={out['avg_tokens']:.0f} | capped={capped}", flush=True)
    for k, v in out["by_level"].items():
        print(f"  Level {k}: {v['passed']}/{v['total']} ({v['pct']:.1f}%)")


# ---------------------------------------------------------------------------
# LiveCodeBench v6 Grader (Public + Private Tests, stdin & functional)
# ---------------------------------------------------------------------------
def extract_python_code(text: str) -> str:
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def decode_tests(raw_str: str) -> list[dict]:
    if not raw_str:
        return []
    try:
        return json.loads(raw_str)
    except Exception:
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw_str.encode()))))


def outputs_match(got: str, expected: str) -> bool:
    gl = [line.strip() for line in got.strip().splitlines() if line.strip() != ""]
    el = [line.strip() for line in expected.strip().splitlines() if line.strip() != ""]
    if gl == el:
        return True
    if len(gl) != len(el):
        return False
    for a, b in zip(gl, el):
        if a == b:
            continue
        at, bt = a.split(), b.split()
        if len(at) != len(bt):
            return False
        for x, y in zip(at, bt):
            if x == y:
                continue
            try:
                fx, fy = float(x), float(y)
                if abs(fx - fy) <= max(1e-5, 1e-5 * abs(fy)):
                    continue
            except ValueError:
                pass
            return False
    return True


FUNC_HARNESS = """
import sys, json, math, bisect, heapq, itertools, functools, collections, string, re
from collections import Counter, defaultdict, deque
from functools import lru_cache, cache
from itertools import accumulate, combinations, permutations, product
from typing import List, Dict, Set, Tuple, Optional, Any
sys.setrecursionlimit(200000)

{code}

def _run():
    tests = json.loads(sys.stdin.read())
    fn_name = {fn_name!r}
    sol = Solution() if "Solution" in globals() else None
    fn = getattr(sol, fn_name) if (sol is not None and hasattr(sol, fn_name)) else globals().get(fn_name)
    if fn is None:
        print("MISSING_FUNC")
        sys.exit(2)
    for idx, t in enumerate(tests):
        args = [json.loads(line) for line in t["input"].splitlines() if line.strip() != ""]
        expected = json.loads(t["output"])
        got = fn(*args)
        if got != expected:
            # float tolerance fallback
            ok = False
            if isinstance(got, (int, float)) and isinstance(expected, (int, float)):
                ok = abs(float(got) - float(expected)) <= max(1e-5, 1e-5 * abs(float(expected)))
            if not ok:
                print(f"FAIL_CASE {{idx}}")
                sys.exit(1)
    print("ALL_PASS")

if __name__ == "__main__":
    _run()
"""


def grade_one_lcb(args) -> tuple[str, bool, str]:
    qid, code, tests, meta_json = args
    if not code:
        return qid, False, "empty"
    if not tests:
        return qid, False, "no_tests"
    ttype = tests[0].get("testtype", "stdin")
    meta = json.loads(meta_json) if isinstance(meta_json, str) and meta_json else (meta_json or {})
    with tempfile.TemporaryDirectory() as td:
        script = Path(td) / "sol.py"
        if ttype == "functional":
            fn_name = meta.get("func_name", "")
            script.write_text(FUNC_HARNESS.format(code=code, fn_name=fn_name))
            try:
                p = subprocess.run(
                    [sys.executable, "-I", str(script)],
                    input=json.dumps(tests),
                    capture_output=True,
                    text=True,
                    timeout=20,
                    cwd=td,
                )
            except subprocess.TimeoutExpired:
                return qid, False, "timeout"
            except Exception as e:
                return qid, False, f"err:{e}"
            if p.returncode == 0 and p.stdout.strip() == "ALL_PASS":
                return qid, True, "pass"
            return qid, False, (p.stdout.strip() or p.stderr.strip()[:120] or f"rc={p.returncode}")
        else:
            # stdin/stdout: run each test case (up to 6s per case)
            script.write_text("import sys\nsys.setrecursionlimit(200000)\n" + code + "\n")
            for idx, t in enumerate(tests):
                try:
                    p = subprocess.run(
                        [sys.executable, "-I", str(script)],
                        input=t["input"],
                        capture_output=True,
                        text=True,
                        timeout=6,
                        cwd=td,
                    )
                except subprocess.TimeoutExpired:
                    return qid, False, f"timeout@{idx}"
                except Exception as e:
                    return qid, False, f"err@{idx}:{e}"
                if p.returncode != 0:
                    return qid, False, f"rc={p.returncode}@{idx}"
                if not outputs_match(p.stdout, t["output"]):
                    return qid, False, f"wa@{idx}"
            return qid, True, "pass"


def grade_lcb_v6(label: str, workers: int = 8):
    probs = {}
    for fn in sorted((EXT_DIR / "lcb_v6").glob("test*.jsonl")):
        for line in fn.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            dt = str(r.get("contest_date", ""))[:10]
            if "2024-08-01" <= dt <= "2025-05-01":
                probs[r["question_id"]] = r

    src = RAW_OUT / f"{label}-LCBv6.jsonl"
    rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
    jobs = []
    for r in rows:
        qid = r["id"]
        pr = probs[qid]
        code = extract_python_code(r.get("final_answer") or "") if r.get("finish") == "stop" else ""
        tests = decode_tests(pr.get("public_test_cases", "")) + decode_tests(pr.get("private_test_cases", ""))
        jobs.append((qid, code, tests, pr.get("metadata", "{}")))

    grades = {}
    reasons = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, (qid, ok, reason) in enumerate(ex.map(grade_one_lcb, jobs), 1):
            grades[qid] = ok
            reasons[qid] = reason
            if idx % 50 == 0 or idx == len(jobs):
                print(f"[LCBv6 grade] {idx}/{len(jobs)} | passed_so_far={sum(grades.values())}", flush=True)

    by_diff = {}
    v6_only = [0, 0]
    for r in rows:
        qid = r["id"]
        pr = probs[qid]
        ok = grades[qid]
        diff = pr.get("difficulty", "unknown")
        by_diff.setdefault(diff, [0, 0])
        by_diff[diff][0] += int(ok)
        by_diff[diff][1] += 1
        if str(pr.get("contest_date", ""))[:10] >= "2025-01-04":
            v6_only[0] += int(ok)
            v6_only[1] += 1

    passed = sum(grades.values())
    n = len(grades)
    tot_tok = sum(r["tokens"] for r in rows)
    capped = sum(r["finish"] == "length" for r in rows)
    out = dict(
        label=label,
        suite="LCBv6",
        window="2024-08-01..2025-05-01",
        n=n,
        passed=passed,
        pct=100.0 * passed / n,
        v6_2025_subset=dict(passed=v6_only[0], total=v6_only[1], pct=(100.0 * v6_only[0] / v6_only[1]) if v6_only[1] else 0.0),
        by_difficulty={k: dict(passed=v[0], total=v[1], pct=100.0 * v[0] / v[1]) for k, v in sorted(by_diff.items())},
        avg_tokens=tot_tok / n,
        capped=capped,
        grades=grades,
        reasons=reasons,
    )
    REP_OUT.mkdir(parents=True, exist_ok=True)
    (REP_OUT / f"{label}-LCBv6.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"[{label} LiveCodeBench v6 (454)] {passed}/{n} ({out['pct']:.1f}%) | avg_tok={out['avg_tokens']:.0f} | capped={capped}", flush=True)
    for k, v in out["by_difficulty"].items():
        print(f"  {k:8s}: {v['passed']}/{v['total']} ({v['pct']:.1f}%)")
    if v6_only[1]:
        print(f"  2025 v6-only ({v6_only[1]}): {v6_only[0]}/{v6_only[1]} ({out['v6_2025_subset']['pct']:.1f}%)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("suite", choices=["MATH500", "LCBv6"])
    p.add_argument("--label", default="STACK_A2")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if args.suite == "MATH500":
        grade_math500(args.label)
    else:
        grade_lcb_v6(args.label, workers=args.workers)


if __name__ == "__main__":
    main()
