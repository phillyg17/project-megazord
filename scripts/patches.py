"""Make and check two exact, reversible BF16 swaps. No write to either checkpoint."""
from contextlib import ExitStack
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from compare import ROOT, OUT, PREFIX, tensors, require
from checkpoints import SPECS, verify

PATCHES = ROOT / "models" / "patches"
GROUPS = {"middle": [19,20,21,22], "early": [1,2,3,4]}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def raw(part):
    f, offset, shape = part
    n = 2 * math.prod(shape)
    data = os.pread(f.fileno(), n, offset)
    require(len(data) == n, "Short read")
    return np.frombuffer(data, dtype="<u2").reshape(shape)


def swap(array, mask, source, target):
    """Return a new BF16 bit array. Refuse mismatched sources or damaged masks."""
    require(array.shape == mask.shape and array.dtype == mask.dtype == np.dtype("<u2"),
            "Expected equal-shape BF16 bit patterns represented as uint16")
    require(digest(array) == source, "Unexpected input tensor")
    result = np.bitwise_xor(array, mask)
    require(digest(result) == target, "Unexpected output tensor")
    return result


def transform(name, weights, undo=False):
    """Return only four replacement tensors in uint16 storage. Never mutate the input mapping."""
    spec = json.loads((OUT/"patches.json").read_text())["variants"][name]
    changed = {}
    with np.load(PATCHES/(name+".npz"), allow_pickle=False) as masks:
        require(set(masks.files)==set(spec["tensors"]), "Wrong keys in patch")
        for key, meta in spec["tensors"].items():
            source, target = meta["it_sha256"], meta["bolt_sha256"]
            if undo:
                source, target = target, source
            require(list(weights[key].shape)==meta["shape"], "Invalid shape")
            changed[key] = swap(weights[key], masks[key], source, target)
    return changed


def build():
    verify()
    PATCHES.mkdir(exist_ok=True,parents=True)
    with (OUT/"tensors.csv").open() as f:
        rows = {r["tensor"]:r for r in csv.DictReader(f)}
    ranked = sorted((r for r in rows.values() if r["group"]=="mlp.down_proj"),
                    key=lambda r:-float(r["n_relative_l2"]))
    require(sorted(int(r["layer"]) for r in ranked[:4])==GROUPS["middle"], "Unexpected ranking")
    summary = json.loads((OUT/"summary.json").read_text())
    info = dict(target=SPECS["it"]["revision"], donor=SPECS["bolt"]["revision"],
                format="uint16 XOR masks on exact BF16 storage, little endian", variants={})
    with ExitStack() as stack:
        it, bolt = [tensors(m,stack) for m in ("it","bolt")]
        for name, indices in GROUPS.items():
            per_tensor, masks = {}, {}
            diff2 = start2 = 0.
            touched = changed = 0
            for i in indices:
                key = f"{PREFIX}layers.{i}.mlp.down_proj.weight"
                r = rows[key]
                require(r["attention"]=="sliding_attention", "Attention mismatch")
                a, b = raw(it[key]), raw(bolt[key])
                require(a.shape == b.shape == (2560,10240), key)
                masks[key] = np.bitwise_xor(a,b)
                changed += int(np.count_nonzero(masks[key]))
                touched += int(a.size)
                diff2 += float(r["n2"])
                start2 += float(r["b2"])
                require(int(r["n_changed"]) == np.count_nonzero(masks[key]), "BF16 count mismatch")
                per_tensor[key] = dict(shape=list(a.shape),it_sha256=digest(a),bolt_sha256=digest(b))
            np.savez_compressed(PATCHES/(name+".npz"), **masks)
            info["variants"][name] = dict(layers=indices,tensors=per_tensor,values=touched,
                changed=changed, changed_fraction=changed/touched, relative_l2=math.sqrt(diff2/start2),
                fraction_of_bolt_squared_change=diff2/summary["all"]["n2"])
            del masks
        (OUT/"patches.json").write_text(json.dumps(info,indent=2)+"\n")
        for name, spec in info["variants"].items():
            originals = {k:raw(it[k]) for k in spec["tensors"]}
            new = transform(name, originals)
            restored = transform(name, new, undo=True)
            for key in originals:
                require(np.array_equal(new[key],raw(bolt[key])), key)
                require(np.array_equal(restored[key],originals[key]), key)
            print(name, spec["changed"], "entries changed. Exact donor and restore checks passed.")
            del originals, new, restored


if __name__ == "__main__":
    build()
