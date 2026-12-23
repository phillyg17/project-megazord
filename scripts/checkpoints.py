"""Fetch pinned public files on request. Verify all artifacts before numeric analysis."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SPECS = json.loads((ROOT / "checkpoints.json").read_text())


def folder(model):
    local = Path(os.environ.get("MEGAZORD_BASE", ROOT.parent / "gemma-4-E4B"))
    if model == "base" and local.is_dir():
        return local
    return ROOT / "models" / model


def check(path, meta):
    if path.stat().st_size != meta["bytes"]:
        raise ValueError(f"{path}: size mismatch")
    if "sha256" in meta:
        h, expected = hashlib.sha256(), meta["sha256"]
    else:
        h = hashlib.sha1(f"blob {meta['bytes']}\0".encode())
        expected = meta["git_blob"]
    with path.open("rb") as f:
        while block := f.read(8 * 1024**2):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f"{path}: digest mismatch")


def verify(fetch=False):
    entries = [(m, name, spec) for m in SPECS for name, spec in SPECS[m]["files"].items()]
    for model, name, meta in sorted(entries, key=lambda t: t[2]["bytes"]):
        dest = folder(model) / name
        if fetch and not dest.exists() and dest.parent == ROOT / "models" / model:
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            spec = SPECS[model]
            url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{name}"
            print("Fetching", model, name, flush=True)
            if not tmp.exists() or tmp.stat().st_size < meta["bytes"]:
                subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "25",
                                "--speed-time", "90", "--speed-limit", "1024",
                                "-C", "-", "-o", str(tmp), url], check=True)
            check(tmp, meta)
            tmp.rename(dest)
        else:
            check(dest, meta)
        print("Verified", model, name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download missing files into models/")
    verify(parser.parse_args().fetch)
