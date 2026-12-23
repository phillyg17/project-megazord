"""Full, CPU-only, bounded-memory comparison of three pinned Gemma 4 E4B checkpoints."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

import numpy as np

from checkpoints import ROOT, SPECS, folder, verify

OUT = ROOT / "reports/phase1"
MODELS = ("base", "it", "bolt")
COLS = ("n", "g_changed", "n_changed", "both_changed", "same_direction", "reverted",
        "a2", "b2", "c2", "g2", "n2", "dot", "bn")
PREFIX = "model.language_model."
LAYERS = 42
WIDTH = 256
BLOCK = 1 << 20


def require(valid, msg):
    if not valid:
        raise ValueError(msg)


def dump(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def csv_file(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def differences(a, b, prefix=""):
    changes = {}
    for k in sorted(set(a) | set(b)):
        key = prefix + k
        if k in a and k in b and isinstance(a[k], dict) and isinstance(b[k], dict):
            changes.update(differences(a[k], b[k], key+"."))
        elif k not in a or k not in b or a[k] != b[k]:
            changes[key] = [a.get(k), b.get(k)]
    return changes


def config_audit():
    def read(m, name):
        return json.loads((folder(m) / name).read_text())

    configs = [read(m, "config.json") for m in MODELS]
    config_diff = [differences(x, y) for x, y in zip(configs, configs[1:])]
    require(set(config_diff[0]) == {"eos_token_id"} and
            set(config_diff[1]) == {"text_config.max_position_embeddings"}, config_diff)
    cfg = configs[0]["text_config"]
    require((cfg["num_hidden_layers"], cfg["num_kv_shared_layers"],
             cfg["hidden_size_per_layer_input"]) == (42, 18, 256), "Unexpected E4B layout")
    tok = [read(m, "tokenizer.json") for m in MODELS]
    for t in tok:
        require(t["model"]["vocab"] == tok[0]["model"]["vocab"] and
                t["added_tokens"] == tok[0]["added_tokens"], "Token IDs or added tokens differ")
    require(len(tok[0]["model"]["vocab"]) == cfg["vocab_size"], "Vocabulary length")
    m1, m2, m3 = [t["model"]["merges"] for t in tok]
    require(m1 == m2, "Base and IT merge rules differ")
    before, after = set(map(tuple, m2)), set(map(tuple, m3))
    require(len(before) == len(m2) and len(after) == len(m3), "Duplicate BPE rules")
    audit = dict(
        revisions={m: SPECS[m]["revision"] for m in MODELS},
        base_to_it_config=config_diff[0], it_to_bolt_config=config_diff[1],
        identical_token_ids=len(tok[0]["model"]["vocab"]), identical_added_tokens=len(tok[0]["added_tokens"]),
        tokenizer_sections_changed=[[k for k in sorted(set(x)|set(y)) if x.get(k)!=y.get(k)]
                                    for x, y in zip(tok, tok[1:])],
        it_to_bolt_merges_added=len(after-before), it_to_bolt_merges_removed=len(before-after),
        retained_merges_same_order=([m for m in m2 if tuple(m) in after] ==
                                    [m for m in m3 if tuple(m) in before]),
        generation_config_it_to_bolt=differences(read("it","generation_config.json"),
                                                 read("bolt","generation_config.json")),
        templates_sha256={m: hashlib.sha256((folder(m)/"chat_template.jinja").read_bytes()).hexdigest()
                          for m in ("it", "bolt")})
    return audit, cfg


def tensors(model, stack):
    root = folder(model)
    mapping = {}
    for name in sorted(SPECS[model]["files"]):
        if not name.endswith(".safetensors"):
            continue
        f = stack.enter_context((root/name).open("rb"))
        size = int.from_bytes(f.read(8), "little")
        require(0 < size <= 100_000_000, "Invalid header size")
        meta = json.loads(f.read(size))
        meta.pop("__metadata__", None)
        cursor = 0
        for key, info in sorted(meta.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            start, end = info["data_offsets"]
            shape = tuple(info["shape"])
            require(key not in mapping and info["dtype"] == "BF16" and start == cursor
                    and end-start == 2*math.prod(shape) and end > start, key)
            mapping[key] = (f, 8+size+start, shape)
            cursor = end
        require(8+size+cursor == (root/name).stat().st_size, name)
    index = root/"model.safetensors.index.json"
    if index.exists():
        published = json.loads(index.read_text())
        require({k: Path(v[0].name).name for k, v in mapping.items()} == published["weight_map"],
                "Index and shards disagree")
        require(sum(2*math.prod(v[2]) for v in mapping.values()) == published["metadata"]["total_size"],
                "Invalid index byte count")
    return mapping


def classify(key, cfg):
    if not key.startswith(PREFIX):
        return key.split(".")[1], "", ""
    part = key.removeprefix(PREFIX)
    if not part.startswith("layers."):
        group = {"embed_tokens.weight": "token_table",
                 "embed_tokens_per_layer.weight": "layer_token_table",
                 "per_layer_model_projection.weight": "layer_input_projection",
                 "per_layer_projection_norm.weight": "layer_projection_norm",
                 "norm.weight": "final_norm"}[part]
        return group, "", ""
    _, idx, op = part.split(".", 2)
    i = int(idx)
    attn = cfg["layer_types"][i]
    if i >= cfg["num_hidden_layers"]-cfg["num_kv_shared_layers"] and op in (
            "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.k_norm.weight"):
        return "unused_kv", i, attn
    if "norm" in op:
        return "block_norms", i, attn
    return op.removesuffix(".weight"), i, attn


def read_values(f, offset, count):
    raw = os.pread(f.fileno(), 2 * count, offset)
    require(len(raw) == 2 * count, "Short tensor read")
    return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)


def measure(a, b, c, by_layer=False):
    """Per-block counts and dot products. BF16 stored values convert exactly to FP32."""
    require(a.shape == b.shape == c.shape and a.size > 0, "Shape mismatch")
    require(all(np.isfinite(x).all() for x in (a,b,c)), "Nonfinite weights")
    if by_layer:
        a, b, c = (x.reshape(-1, LAYERS, WIDTH) for x in (a,b,c))
    axes = (0, 2) if by_layer else None

    def total(x):
        return np.sum(x, axis=axes, dtype=np.float64)

    def dot(x,y):
        return total(x*y)

    g, n = b-a, c-b
    both = (g != 0) & (n != 0)
    values = (np.full(LAYERS, a.size//LAYERS) if by_layer else a.size,
              total(g != 0), total(n != 0), total(both), total(both & ((g>0)==(n>0))),
              total(both & (a == c)), dot(a,a), dot(b,b), dot(c,c),
              dot(g,g), dot(n,n), dot(g,n), dot(b,n))
    return np.array(values, dtype=np.float64).T


def scan(parts, table):
    count = math.prod(parts[0][2])
    for _, _, shape in parts:
        require(shape == parts[0][2], "Mismatched tensor shapes")
    stats = np.zeros((LAYERS, len(COLS)) if table else len(COLS))
    if table:
        require(parts[0][2] == (262144, LAYERS*WIDTH), "Unexpected layer-token layout")
    block_size = LAYERS*WIDTH*96 if table else BLOCK
    pos = 0
    while count:
        size = min(count, block_size)
        stats += measure(*(read_values(f, offset+pos, size) for f, offset, _ in parts), by_layer=table)
        count -= size
        pos += 2*size
    return stats


def metrics(stats):
    require(np.isfinite(stats).all(), "Invalid numeric aggregate")
    r = dict(zip(COLS, stats.tolist()))
    for k in COLS[:6]:
        r[k] = int(r[k])

    def ratio(x,y):
        return x / y if y else None

    for stage, source in (("g","a"), ("n","b")):
        r[stage+"_changed_frac"] = ratio(r[stage+"_changed"], r["n"])
        r[stage+"_relative_l2"] = ratio(math.sqrt(r[stage+"2"]), math.sqrt(r[source+"2"]))
    r["delta_cosine"] = ratio(r["dot"], math.sqrt(r["g2"]*r["n2"]))
    r["direction_agreement"] = ratio(r["same_direction"], r["both_changed"])
    r["n_parallel_fraction"] = ratio(r["bn"]**2, r["b2"]*r["n2"])
    return r


def rollup(rows, overall, decoder):
    result = []
    for tag, vals in rows.items():
        row = {"group": tag, **metrics(vals)}
        for stage in ("g2","n2"):
            j = COLS.index(stage)
            row[stage+"_share_total"] = float(vals[j]/overall[j]) if overall[j] else None
            if decoder is not None:
                row[stage+"_share_blocks"] = float(vals[j]/decoder[j]) if decoder[j] else None
        result.append(row)
    return result


def main():
    started = time.monotonic()
    verify()
    OUT.mkdir(exist_ok=True, parents=True)
    audit, cfg = config_audit()
    values = lambda: np.zeros(len(COLS))
    groups = defaultdict(values)
    layers = {i: values() for i in range(LAYERS)}
    families = defaultdict(values)
    by_type = defaultdict(values)
    rows, layer_tables = [], {}
    with ExitStack() as stack:
        maps = [tensors(m, stack) for m in MODELS]
        keys = maps[0].keys()
        require(keys == maps[1].keys() == maps[2].keys() and len(keys)==2130, "Tensor set mismatch")
        frozen = {k for k, (f,_,_) in maps[2].items() if Path(f.name).name=="model-frozen-shared-kv.safetensors"}
        require(len(frozen)==54 and frozen=={k for k in keys if classify(k,cfg)[0]=="unused_kv"},
                "Frozen K/V shard does not match the shared tail")
        print("Layout and tokenizer checks passed. Streaming all tensors.", flush=True)
        processed = 0
        for key in keys:
            group, layer, attn = classify(key, cfg)
            parts = [mapping[key] for mapping in maps]
            table = group == "layer_token_table"
            stats = scan(parts, table)
            if table:
                layer_tables = dict(enumerate(stats))
                stats = stats.sum(axis=0)
            processed += int(stats[0])
            groups[group] += stats
            if layer != "" and group != "unused_kv":
                layers[layer] += stats
                families[group] += stats
                by_type[attn] += stats
            rows.append(dict(tensor=key, shape="x".join(map(str, parts[0][2])), group=group,
                             layer=layer, attention=attn, **metrics(stats)))
            if len(rows)%250==0 or table:
                print(f"{len(rows):4} tensors, {processed:,} values", flush=True)
    require(processed==7_996_157_418 and len(layer_tables)==LAYERS, "Value count mismatch")
    total = sum(groups.values())
    core = sum(layers.values())
    require(all(np.allclose(core, sum(v.values()), rtol=1e-10, atol=1e-10)
                for v in (families,by_type)), "Decoder totals do not reconcile")
    audit.update(tensors=len(rows), shared_kv_tensors=len(frozen),
                 unchanged_tensors={s:sum(r[s+"_changed"]==0 for r in rows) for s in ("g","n")},
                 all=metrics(total), decoder_blocks=metrics(core),
                 attention_types={k: metrics(v) for k,v in by_type.items()},
                 layer_counts=dict(Counter(cfg["layer_types"])))
    dump("summary.json", audit)
    csv_file("tensors.csv", rows)
    csv_file("components.csv", rollup(dict(sorted(groups.items())), total, None))
    csv_file("block_families.csv", rollup(dict(sorted(families.items())), total, core))
    layer_rows = rollup(layers,total,core)
    for r in layer_rows:
        r["attention"] = cfg["layer_types"][r["group"]]
    csv_file("layers.csv", layer_rows)
    csv_file("layer_token_slices.csv", rollup(layer_tables,total,None))
    print(f"Completed {processed:,} coordinates in {time.monotonic()-started:.1f}s")


if __name__ == "__main__":
    main()
