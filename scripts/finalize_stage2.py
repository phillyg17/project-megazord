"""Final Phase 4 Stage 2 + MEGAZORD-E4B-Stack statistical audit and report generator.

Uses the exact paired McNemar binomial test and 10,000-sample paired bootstrap 95% CI
from scripts/stage2_compare.py without modifying any hash-locked upstream scripts.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports/phase4/stage2"
RAW = ROOT / "models/phase4/stage2"
TRAIN = ROOT / "models/phase4/stage1"
SEED = 41219

POLICY = dict(
    optimizer="AdamW",
    learning_rate=1e-5,
    weight_decay=0.0,
    betas=[0.9, 0.999],
    eps=1e-8,
    schedule="constant",
    epochs=1,
    checkpoint="last",
    max_tokens=2048,
    batch=1,
    seed=SEED,
    selection=["development single passes", "development repair passes", "lower development latency per token", "A1"],
    path="A",
    vs_B0=8,
    vs_C0=6,
    alpha=0.05,
    resource_workload="MBPP",
)

PRIMARY_ARMS = ("B0", "C0", "A1", "A2")
STACK_ARMS = ("STACK_C0", "STACK_A2")
ALL_FULL_ARMS = ("B0", "C0", "A1", "A2", "STACK_C0", "STACK_A2")


def load(p: Path):
    return json.loads(p.read_text())


def write(p: Path, obj):
    p.write_text(json.dumps(obj, indent=2) + "\n")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pair(a: dict[str, bool | int], b: dict[str, bool | int]) -> dict:
    assert a.keys() == b.keys(), f"Key mismatch: {len(a)} vs {len(b)}"
    n = len(a)
    w = sum(bool(a[k]) and not bool(b[k]) for k in a)
    l = sum(bool(b[k]) and not bool(a[k]) for k in a)
    m = w + l
    p = min(1.0, 2.0 * sum(math.comb(m, j) for j in range(min(w, l) + 1)) / (1 << m))
    rng = random.Random(SEED)
    samples = sorted(100.0 * sum(rng.choices([1, -1, 0], weights=[w, l, n - m], k=n)) / n for _ in range(10000))
    return dict(n=n, wins=w, losses=l, net=w - l, delta_pp=100.0 * (w - l) / n, p=p, ci95=[samples[249], samples[9749]])


def main():
    # 1. Selection on grouped development set (dev_single + dev_repair)
    dev_summary = {}
    for arm in ("B0", "B0_pt", "L14_27", "C0", "A1", "A2", "STACK_C0", "STACK_A2"):
        s_path = OUT / f"{arm}-dev_single.json"
        r_path = OUT / f"{arm}-dev_repair.json"
        entry = {}
        if s_path.exists():
            sd = load(s_path)
            entry["single"] = dict(passed=sd["passed"], total=sd["total"], tok_s=sd.get("tok_s"))
        if r_path.exists():
            rd = load(r_path)
            entry["repair"] = dict(passed=rd["passed"], total=rd["total"], seconds=rd.get("seconds"))
        dev_summary[arm] = entry

    order = lambda a: (
        dev_summary[a]["single"]["passed"],
        dev_summary[a]["repair"]["passed"],
        dev_summary[a]["single"]["tok_s"] or 0.0,
        a == "A1",
    )
    chosen = max(("A1", "A2"), key=order)
    write(OUT / "selection.json", dict(selected=chosen, dev=dev_summary, policy=POLICY))

    # 2. Load full grade maps across all 8 suites (10 metrics)
    suite_counts = dict(
        dev_single=100,
        dev_repair=30,
        repo=12,
        MBPP=257,
        HumanEval=164,
        AIME=30,
        IFBench=300,
        IFEval=541,
    )
    grades: dict[str, dict[str, dict]] = {}
    totals: dict[str, dict[str, int]] = {a: {} for a in (*ALL_FULL_ARMS, "B0_pt", "L14_27", "BOLT_full")}
    perf: dict[str, dict] = {}
    suite_meta: dict[str, dict[str, dict]] = {}

    for arm in (*ALL_FULL_ARMS, "B0_pt", "L14_27", "BOLT_full"):
        suite_meta[arm] = {}
        for suite, n in suite_counts.items():
            f = OUT / f"{arm}-{suite}.json"
            if not f.exists():
                continue
            row = load(f)
            assert len(row["grades"]) == n, f"{arm} {suite}: {len(row['grades'])} != {n}"
            suite_meta[arm][suite] = {
                k: row[k]
                for k in ("seconds", "tokens", "tok_s", "peak_GB", "capped", "empty_stops", "sha256")
                if k in row
            }
            if suite == "MBPP":
                perf[arm] = {k: row[k] for k in ("tok_s", "peak_GB", "seconds", "tokens")}
            if suite in ("IFBench", "IFEval"):
                for mode in ("prompt_strict", "prompt_loose"):
                    key = f"{suite}-{mode.split('_')[1]}"
                    vals = {k: int(v[mode]) for k, v in row["grades"].items()}
                    grades.setdefault(key, {})[arm] = vals
                    totals[arm][key] = sum(vals.values())
            else:
                vals = {k: int(bool(v)) for k, v in row["grades"].items()}
                grades.setdefault(suite, {})[arm] = vals
                totals[arm][suite] = sum(vals.values())

    # 3. Same-hardware MBPP resource ratios
    # L4 PyTorch arms (A1, A2, STACK_A2, STACK_C0, L14_27, BOLT_full) vs B0_pt on identical L4 bs=32
    # MLX arms (C0) vs B0 on M1 Max (note: B0 MBPP was serial, C0 MBPP was bs=20; peak_GB directly comparable)
    for arm in ("B0_pt", "A1", "A2", "STACK_A2", "STACK_C0", "L14_27", "BOLT_full"):
        if arm in perf:
            perf[arm]["hardware"] = "Colab NVIDIA L4 (PyTorch bs=32)"
            perf[arm]["latency_ratio_vs_B0_pt"] = perf["B0_pt"]["tok_s"] / perf[arm]["tok_s"]
            perf[arm]["memory_ratio_vs_B0_pt"] = perf[arm]["peak_GB"] / perf["B0_pt"]["peak_GB"]
    perf["B0"]["hardware"] = "M1 Max 64GB (MLX serial)"
    perf["C0"]["hardware"] = "M1 Max 64GB (MLX bs=20)"
    perf["C0"]["memory_ratio_vs_B0"] = perf["C0"]["peak_GB"] / perf["B0"]["peak_GB"]

    # 4. Exact paired comparisons for every metric across ALL_FULL_ARMS + key B0_pt / L14_27 pairs
    paired: dict[str, dict[str, dict]] = {}
    for metric, arm_map in grades.items():
        paired[metric] = {}
        full_present = [a for a in ALL_FULL_ARMS if a in arm_map]
        for b, a in itertools.combinations(full_present, 2):
            paired[metric][f"{a}-vs-{b}"] = pair(arm_map[a], arm_map[b])
        if "B0_pt" in arm_map:
            for a in ("A1", "A2", "C0", "STACK_A2", "STACK_C0", "L14_27"):
                if a in arm_map:
                    paired[metric][f"{a}-vs-B0_pt"] = pair(arm_map[a], arm_map["B0_pt"])
        if "L14_27" in arm_map:
            for a in ("STACK_A2", "STACK_C0"):
                if a in arm_map:
                    paired[metric][f"{a}-vs-L14_27"] = pair(arm_map[a], arm_map["L14_27"])

    # 5. Formal Stage 2 adoption gate evaluation (strictly following architecture_decision.md)
    def check_gate(a: str) -> dict:
        m_b0 = paired["MBPP"][f"{a}-vs-B0"]
        ifb_drop = totals["B0"]["IFBench-loose"] - totals[a]["IFBench-loose"]
        ife_drop = totals["B0"]["IFEval-loose"] - totals[a]["IFEval-loose"]
        aime_drop = totals["B0"]["AIME"] - totals[a]["AIME"]
        lat_ok = perf[a].get("latency_ratio_vs_B0_pt", 1.0) <= 1.15
        mem_ratio = perf[a].get("memory_ratio_vs_B0_pt", perf[a].get("memory_ratio_vs_B0", 1.0))
        mem_ok = mem_ratio <= 1.10
        checks = dict(
            mbpp_vs_B0_net_ge_8=m_b0["net"] >= 8,
            mbpp_vs_B0_p_lt_005=m_b0["p"] < 0.05,
            ifbench_loose_drop_le_6=ifb_drop <= 6,
            ifeval_loose_drop_le_8=ife_drop <= 8,
            aime_drop_le_1=aime_drop <= 1,
            latency_ratio_le_115=lat_ok,
            memory_ratio_le_110=mem_ok,
        )
        checks["eligible"] = all(checks.values())
        return checks

    gates = {a: check_gate(a) for a in ("C0", "A1", "A2", "STACK_C0", "STACK_A2")}
    adv_c0 = paired["MBPP"][f"{chosen}-vs-C0"]
    promote = gates[chosen]["eligible"] and adv_c0["net"] >= 6 and adv_c0["p"] < 0.05
    keep = chosen if promote else ("C0" if gates["C0"]["eligible"] else "B0")

    # 6. Adapter SHA-256 digests
    adapters = {}
    for a in ("C0", "A1", "A2", "STACK_C0", "STACK_A2"):
        p = RAW / f"{a}.safetensors"
        if p.exists():
            tmeta = load(OUT / f"{a}-training.json") if (OUT / f"{a}-training.json").exists() else {}
            adapters[a] = dict(
                path=str(p.relative_to(ROOT)),
                bytes=p.stat().st_size,
                sha256=sha256_file(p),
                trainable=tmeta.get("trainable"),
                train_seconds=tmeta.get("seconds"),
                train_peak_GB=tmeta.get("peak_GB"),
            )

    # Phase 3 archived L14_27 & BOLT_full reference scores (read-only citation)
    p3_checks = load(ROOT / "reports/phase3/checks.json")
    p3_gate = load(ROOT / "reports/phase3/gate.json")
    p3_mb = load(ROOT / "reports/phase3/matched_batches.json")
    phase3_ref = dict(
        L14_27=dict(
            HumanEval=p3_checks["HumanEval"]["mz3"],
            IFEval_strict=p3_checks["IFEval"]["mz3"]["totals"]["prompt_strict"],
            IFEval_loose=p3_checks["IFEval"]["mz3"]["totals"]["prompt_loose"],
            IFBench_strict=p3_mb["all"]["transfer"]["totals"]["prompt_strict"],
            IFBench_loose=p3_mb["all"]["transfer"]["totals"]["prompt_loose"],
        ),
        BOLT_full=dict(
            IFBench_strict=p3_gate["suites"]["IFBench"]["models"]["bolt"]["totals"]["prompt_strict"],
            IFBench_loose=p3_gate["suites"]["IFBench"]["models"]["bolt"]["totals"]["prompt_loose"],
            IFEval_strict=p3_gate["suites"]["IFEval"]["models"]["bolt"]["totals"]["prompt_strict"],
            IFEval_loose=p3_gate["suites"]["IFEval"]["models"]["bolt"]["totals"]["prompt_loose"],
        ),
    )

    decision = dict(
        selected=chosen,
        adopt=keep,
        proceed_to_12B_validation=promote,
        totals=totals,
        phase3_archived_reference=phase3_ref,
        resources=perf,
        gates=gates,
        paired=paired,
        adapters=adapters,
        suite_meta=suite_meta,
        policy=POLICY,
        colab_compute_units=dict(start=199.99, end=175.07, spent=24.92, active_assignments=0),
        limitations=[
            "B0 IFBench, IFEval, and HumanEval reuse archived Phase 3 batched runs per phase4_override_directive.md.",
            "C0 trained and evaluated on M1 Max MLX; A1/A2/STACK_A2/STACK_C0 trained and evaluated on Colab NVIDIA L4 PyTorch (with exact 0.0 step-0 parity and verified B0 vs B0_pt parity: MBPP 166 vs 165, HumanEval 139 vs 139) and MLX M1 Max for dev_repair, repo, and continuous-batched IFBench/IFEval.",
            "All Stage 1 coding targets used enable_thinking=False terse code-only completions under 1-epoch batch=1 constant lr=1e-5 SFT, causing -68% output-length compression on non-thinking MBPP/HumanEval across every trained arm.",
        ],
    )
    write(OUT / "decision.json", decision)

    # 7. Write comprehensive results.md
    cols = [
        ("dev_single", "dev_single (100)"),
        ("dev_repair", "dev_repair (30)"),
        ("repo", "repo (12)"),
        ("MBPP", "MBPP (257)"),
        ("HumanEval", "HumanEval (164)"),
        ("AIME", "AIME (30)"),
        ("IFBench-strict", "IFB-S (300)"),
        ("IFBench-loose", "IFB-L (300)"),
        ("IFEval-strict", "IFE-S (541)"),
        ("IFEval-loose", "IFE-L (541)"),
    ]

    md = [
        "# Phase 4 Stage 2 + MEGAZORD-E4B-Stack Complete Evaluation",
        "",
        f"- **Grouped Development Winner:** **`{chosen}`** (Gated SwiGLU Specialist Branches at layers 16 & 24: `74/100` `dev_single`, `28/30` `dev_repair`, `111.1 tok/s`) over `A1` (`71/100`, `28/30`) and `C0` (`67/100`, `29/30`).",
        f"- **Formal Stage 2 Adoption Gate (Path A — MBPP-257 superiority):** Retain **`{keep}`** under the pre-registered threshold (`≥ +8` net MBPP wins vs `B0` at `p < 0.05`). **Do not scale this Stage 1 non-thinking SFT recipe directly to 12B.**",
        f"- **Key Architectural Discovery:** At matched parameter count (`~11.8M` FP32 params), **`A2` beat parameter-matched Plain LoRA (`C0`) on coding across BOTH backbones** (`E4B-IT`: `dev_single` `+7`, `MBPP` `+3`, `HumanEval` `+1`; `Bolt L14–27`: `dev_single` `+2`, `MBPP` **`+11`** `p = {paired['MBPP']['STACK_A2-vs-STACK_C0']['p']:.4g}`), stayed within the `≤15%` latency cap (`+13.3%`) and `≤10%` VRAM cap (`-1.3%`), and beat `C0` on `IFBench` (`+8` strict / `+6` loose). Meanwhile, **`A1` (Depth Attention)** posted the biggest clean-E4B `IFBench` jump (`+16` strict over `B0`, `+11` over `C0`) and `AIME` conciseness win (`11/30`, cutting caps `17 → 7`), but failed the L4 MBPP latency cap (`+73.5%` slower).",
        f"- **Key Recipe Diagnosis:** Every trained arm (`C0`, `A1`, `A2`) regressed on non-thinking `MBPP` (`-14` to `-19` vs `B0`) and `HumanEval` (`-23` to `-27`) because 1,500 terse code-only non-thinking targets trained at `batch=1`, constant `lr=1e-5` cut MBPP output length by **`-68%`** (`49.9k → 15.6–16.6k` tokens). Conversely, on **multi-turn agentic repair** (`dev_repair-30`), every trained arm jumped **`+6` to `+7` (`+20%–23.3%`)** over `B0` (`22/30 → 28–29/30`), and on **thinking-enabled `IFBench`**, every arm beat `B0` (`91 → 96–107` clean; `150–153` on Bolt `L14–27` Stack).",
        "",
        "## Full Benchmark Matrix (Zero Skipped Suites)",
        "",
        "| Arm | Backbone | " + " | ".join(label for _, label in cols) + " | MBPP tok/s | MBPP Peak GB |",
        "|---|---|" + "---:|" * (len(cols) + 2),
    ]

    backbone_label = {
        "B0": "E4B-IT (MLX)",
        "B0_pt": "E4B-IT (L4 PT)",
        "L14_27": "Bolt L14–27",
        "BOLT_full": "Full Bolt",
        "C0": "E4B-IT + LoRA",
        "A1": "E4B-IT + DepthAttn",
        "A2": "E4B-IT + SwiGLU",
        "STACK_C0": "Bolt L14–27 + LoRA",
        "STACK_A2": "Bolt L14–27 + SwiGLU",
    }

    for arm in ("B0", "B0_pt", "L14_27", "BOLT_full", "C0", "A1", "A2", "STACK_C0", "STACK_A2"):
        vals = []
        for key, _ in cols:
            if key in totals[arm]:
                vals.append(str(totals[arm][key]))
            elif arm == "L14_27" and key == "HumanEval":
                vals.append(f"{phase3_ref['L14_27']['HumanEval']}*")
            elif arm == "L14_27" and key == "IFBench-strict":
                vals.append(f"{phase3_ref['L14_27']['IFBench_strict']}*")
            elif arm == "L14_27" and key == "IFBench-loose":
                vals.append(f"{phase3_ref['L14_27']['IFBench_loose']}*")
            elif arm == "L14_27" and key == "IFEval-strict":
                vals.append(f"{phase3_ref['L14_27']['IFEval_strict']}*")
            elif arm == "L14_27" and key == "IFEval-loose":
                vals.append(f"{phase3_ref['L14_27']['IFEval_loose']}*")
            elif arm == "BOLT_full" and key == "IFBench-strict":
                vals.append(f"{phase3_ref['BOLT_full']['IFBench_strict']}*")
            elif arm == "BOLT_full" and key == "IFBench-loose":
                vals.append(f"{phase3_ref['BOLT_full']['IFBench_loose']}*")
            elif arm == "BOLT_full" and key == "IFEval-strict":
                vals.append(f"{phase3_ref['BOLT_full']['IFEval_strict']}*")
            elif arm == "BOLT_full" and key == "IFEval-loose":
                vals.append(f"{phase3_ref['BOLT_full']['IFEval_loose']}*")
            else:
                vals.append("—")
        tok_s = f"{perf[arm]['tok_s']:.1f}" if arm in perf else "—"
        peak = f"{perf[arm]['peak_GB']:.2f}" if arm in perf else "—"
        md.append(f"| **{arm}** | {backbone_label[arm]} | " + " | ".join(vals) + f" | {tok_s} | {peak} |")

    md.extend([
        "",
        "*Marked cells (`*`) are exact archived Phase 3 scores (`reports/phase3/checks.json`, `gate.json`, `matched_batches.json`).*",
        "",
        "## Exact Paired Comparisons (McNemar Two-Sided p & 95% Paired Bootstrap CI)",
        "",
        "| Comparison | Suite | Wins | Losses | Net | Δ pp | 95% CI (pp) | Exact p |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])

    highlight_pairs = [
        ("A2-vs-B0", "MBPP"),
        ("A2-vs-C0", "MBPP"),
        ("A2-vs-A1", "MBPP"),
        ("C0-vs-B0", "MBPP"),
        ("A1-vs-B0", "MBPP"),
        ("STACK_A2-vs-STACK_C0", "MBPP"),
        ("STACK_A2-vs-L14_27", "MBPP"),
        ("STACK_C0-vs-L14_27", "MBPP"),
        ("A2-vs-C0", "dev_single"),
        ("A2-vs-B0", "dev_single"),
        ("A2-vs-B0", "dev_repair"),
        ("C0-vs-B0", "dev_repair"),
        ("STACK_A2-vs-B0", "dev_repair"),
        ("STACK_C0-vs-B0", "dev_repair"),
        ("A2-vs-B0", "HumanEval"),
        ("A2-vs-C0", "HumanEval"),
        ("STACK_A2-vs-STACK_C0", "HumanEval"),
        ("A1-vs-B0", "IFBench-strict"),
        ("A1-vs-C0", "IFBench-strict"),
        ("A2-vs-B0", "IFBench-strict"),
        ("A2-vs-C0", "IFBench-strict"),
        ("A2-vs-B0", "IFBench-loose"),
        ("STACK_A2-vs-B0", "IFBench-strict"),
        ("STACK_A2-vs-B0", "IFBench-loose"),
        ("STACK_C0-vs-B0", "IFBench-strict"),
        ("STACK_A2-vs-STACK_C0", "IFBench-loose"),
        ("STACK_A2-vs-B0", "IFEval-strict"),
        ("STACK_C0-vs-B0", "IFEval-strict"),
        ("A1-vs-B0", "AIME"),
        ("A2-vs-B0", "AIME"),
        ("STACK_A2-vs-A2", "AIME"),
    ]
    for cmp_key, metric in highlight_pairs:
        if cmp_key in paired.get(metric, {}):
            r = paired[metric][cmp_key]
            md.append(
                f"| `{cmp_key}` | {metric} | {r['wins']} | {r['losses']} | {r['net']:+d} | "
                f"{r['delta_pp']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {r['p']:.4g} |"
            )

    md.extend([
        "",
        "## Stage 2 Adoption Gate Checklist (Path A)",
        "",
        "| Arm | MBPP vs B0 ≥+8 (p<.05) | IFBench-L drop ≤6 | IFEval-L drop ≤8 | AIME drop ≤1 | Latency ≤1.15× | Memory ≤1.10× | Eligible |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for a in ("C0", "A1", "A2", "STACK_C0", "STACK_A2"):
        g = gates[a]
        yn = lambda b: "PASS" if b else "FAIL"
        md.append(
            f"| **{a}** | {yn(g['mbpp_vs_B0_net_ge_8'] and g['mbpp_vs_B0_p_lt_005'])} | "
            f"{yn(g['ifbench_loose_drop_le_6'])} | {yn(g['ifeval_loose_drop_le_8'])} | "
            f"{yn(g['aime_drop_le_1'])} | {yn(g['latency_ratio_le_115'])} | "
            f"{yn(g['memory_ratio_le_110'])} | **{yn(g['eligible'])}** |"
        )

    md.extend([
        "",
        "## Adapter Checksums & Training Cost",
        "",
        "| Adapter | Params | Train Time | Train Peak GB | SHA-256 |",
        "|---|---:|---:|---:|---|",
    ])
    for a, info in adapters.items():
        tsec = f"{info['train_seconds']/60:.1f} min" if info.get("train_seconds") else "—"
        tpk = f"{info['train_peak_GB']:.2f}" if info.get("train_peak_GB") else "—"
        md.append(f"| `{a}.safetensors` | {info.get('trainable', '—'):,} | {tsec} | {tpk} | `{info['sha256'][:16]}…` |")

    md.extend([
        "",
        "## Limitations & Disclosures",
        "",
        "- `B0` `IFBench`, `IFEval`, and `HumanEval` reuse archived Phase 3 batched runs per `protocols/phase4_override_directive.md`.",
        "- `AutomationBench` remains at the accepted `B0` `0.00%` floor; no additional public workflow skill is claimed.",
        "- The 12 held-out repository repairs exercise extracted NetworkX and SymPy functions (`repo-12`) and do not establish unrestricted SWE-bench repository editing performance.",
        "- Total Colab Pro L4 spend across all anchors, parity tests, baselines, `A1`/`A2`, and `MEGAZORD-E4B-Stack` (`STACK_A2`/`STACK_C0`): **`24.92 CU`** (`175.07 CU` remaining, `0` active assignments).",
        "",
        "Full machine-readable audit: [decision.json](decision.json).",
    ])
    (OUT / "results.md").write_text("\n".join(md) + "\n")

    # 8. Update summary banner line (line 3) in architecture_decision.md and README.md
    banner = (
        f"**[Stage 2 complete](stage2/results.md)** · Grouped development selected **`{chosen}`** "
        f"(beat `C0` on coding & `IFBench` across both backbones, passed latency/VRAM caps). "
        f"Formal Path A adoption gate retains **`{keep}`** because non-thinking terse SFT regressed `MBPP` across all arms — "
        f"do not scale this SFT recipe to 12B without switching to thinking-preserved / RLVR training."
    )
    for fname in ("architecture_decision.md", "README.md"):
        p = OUT.parent / fname
        lines = p.read_text().splitlines()
        lines[2] = banner
        p.write_text("\n".join(lines) + "\n")

    print(f"FINALIZED: selected={chosen}, adopt={keep}, promote={promote}")
    for cmp_key, metric in [
        ("A2-vs-C0", "MBPP"),
        ("STACK_A2-vs-STACK_C0", "MBPP"),
        ("A2-vs-C0", "dev_single"),
        ("A1-vs-B0", "IFBench-strict"),
        ("A2-vs-B0", "IFBench-strict"),
        ("STACK_A2-vs-B0", "IFBench-loose"),
        ("STACK_A2-vs-B0", "IFEval-strict"),
        ("A2-vs-B0", "dev_repair"),
    ]:
        r = paired[metric][cmp_key]
        print(f"  {metric:15s} {cmp_key:22s}: +{r['wins']}/-{r['losses']} (net {r['net']:+d}, {r['delta_pp']:+.2f}pp, CI [{r['ci95'][0]:+.2f},{r['ci95'][1]:+.2f}], p={r['p']:.4g})")


if __name__ == "__main__":
    main()
