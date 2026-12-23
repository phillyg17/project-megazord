"""Reconcile all public tables. Requires neither weights nor NumPy."""
import csv
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "reports/phase1"
COUNT = ("n","g_changed","n_changed","both_changed","same_direction","reverted")
FLOAT = ("a2","b2","c2","g2","n2","dot","bn")


def check(condition, field):
    if not condition:
        raise ValueError(field)


def table(file):
    with (FOLDER / (file+".csv")).open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in COUNT:
            r[k] = int(r[k])
        for k in FLOAT:
            r[k] = float(r[k])
        check(0 <= r["reverted"] + r["same_direction"] <= r["both_changed"]
              <= min(r["g_changed"],r["n_changed"]) <= max(r["g_changed"],r["n_changed"])
              <= r["n"], "Direction counts")
        check(abs(r["dot"]) <= math.sqrt(r["g2"]*r["n2"])*(1+1e-7), "Cosine bound")
        check(math.isclose(r["c2"],r["b2"]+2*r["bn"]+r["n2"], rel_tol=2e-6, abs_tol=1e-10),
              "Squared norm identity")
        for s, origin in [("g","a2"), ("n","b2")]:
            x = r[s+"_relative_l2"]
            if r[origin]:
                check(math.isclose(float(x), math.sqrt(r[s+"2"]/r[origin]),abs_tol=1e-12), "Relative norm")
            else:
                check(x=="", "Undefined relative norm")
    return rows


def reconcile(rows, target):
    for key in COUNT:
        check(sum(r[key] for r in rows)==target[key],key)
    for key in FLOAT:
        check(math.isclose(math.fsum(r[key] for r in rows),target[key], rel_tol=1e-9,abs_tol=1e-12),key)


def verify_patches(tensors, summary):
    manifest = json.loads((FOLDER/"patches.json").read_text())
    check(manifest["target"] == summary["revisions"]["it"], "Patch target")
    check(manifest["donor"] == summary["revisions"]["bolt"], "Patch donor")
    rows = {int(r["layer"]): r for r in tensors if r["group"] == "mlp.down_proj"}
    check(sorted(rows) == list(range(42)), "MLP coverage")
    top = sorted(rows, key=lambda i: float(rows[i]["n_relative_l2"]), reverse=True)[:4]
    check(sorted(top) == [19,20,21,22], "Candidate ranking")
    groups = {"middle": sorted(top), "early": [1,2,3,4]}
    check(set(manifest["variants"]) == set(groups), "Patch groups")
    for name, indices in groups.items():
        spec = manifest["variants"][name]
        selected = [rows[i] for i in indices]
        check(spec["layers"] == indices, "Patch layers")
        check(set(spec["tensors"]) == {r["tensor"] for r in selected}, "Patch keys")
        for r in selected:
            meta = spec["tensors"][r["tensor"]]
            check(r["attention"] == "sliding_attention", "Patch attention type")
            check(meta["shape"] == [2560,10240] and r["shape"] == "2560x10240", "Patch shape")
            for key in ("it_sha256", "bolt_sha256"):
                check(len(bytes.fromhex(meta[key])) == 32, "Patch digest format")
        n = sum(r["n"] for r in selected)
        changed = sum(r["n_changed"] for r in selected)
        n2 = math.fsum(r["n2"] for r in selected)
        b2 = math.fsum(r["b2"] for r in selected)
        check(spec["values"] == n and spec["changed"] == changed, "Patch counts")
        check(math.isclose(spec["changed_fraction"], changed/n), "Patch fraction")
        check(math.isclose(spec["relative_l2"], math.sqrt(n2/b2)), "Patch relative norm")
        check(math.isclose(spec["fraction_of_bolt_squared_change"], n2/summary["all"]["n2"]),
              "Patch share of squared change")


def main():
    summary = json.loads((FOLDER/"summary.json").read_text())
    lock = json.loads((ROOT/"checkpoints.json").read_text())
    check(summary["revisions"]=={k:v["revision"] for k,v in lock.items()},"Revisions")
    tensors = table("tensors")
    check(len({r["tensor"] for r in tensors})==len(tensors)==2130,"Inventory")
    check(summary["all"]["n"]==7_996_157_418,"Elements")
    for r in tensors:
        check(math.prod(int(d) for d in r["shape"].split("x") if d) == r["n"],r["tensor"])
    reconcile(tensors, summary["all"])
    components = table("components")
    reconcile(components,summary["all"])
    for row in components:
        reconcile([t for t in tensors if t["group"]==row["group"]],row)
    blocks = [r for r in tensors if r["layer"]!="" and r["group"]!="unused_kv"]
    check(sum(r["group"]=="unused_kv" for r in tensors)==54,"Shared K/V")
    reconcile(blocks,summary["decoder_blocks"])
    layers = table("layers")
    check([int(r["group"]) for r in layers]==list(range(42)),"Layer order")
    check(Counter(r["attention"] for r in layers)==summary["layer_counts"],"Attention layout")
    for layer in layers:
        reconcile([r for r in blocks if r["layer"]==layer["group"]],layer)
    for attn,r in summary["attention_types"].items():
        reconcile([b for b in blocks if b["attention"]==attn],r)
    families = table("block_families")
    reconcile(families,summary["decoder_blocks"])
    for family in families:
        reconcile([r for r in blocks if r["group"]==family["group"]],family)
    parts = table("layer_token_slices")
    check([int(r["group"]) for r in parts]==list(range(42)), "Token slice order")
    reconcile(parts,next(r for r in components if r["group"]=="layer_token_table"))
    verify_patches(tensors, summary)
    print("Verified tensor inventory, 42 decoder layers, projection families, two attention types, 42 embedding slices and both patch manifests.")


if __name__ == "__main__":
    main()
