"""Pre-warm mz-l4-1 while Muse finishes locally:
1. Install HF token, unpack prompts
2. Download & cache google/gemma-4-E4B-it + build Bolt Layers 14-27 & Full Bolt patches
3. Run fast L4 baselines: B0_pt (dev_single, MBPP, HumanEval, AIME), L14_27 (dev_single, MBPP, AIME), BOLT_full (MBPP, AIME).
"""
import gc, json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file


def setup():
    tok_src = Path("/content/.hf_token")
    tok_dst = Path("/root/.cache/huggingface/token")
    if tok_src.exists():
        tok_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tok_src), str(tok_dst))
        os.chmod(tok_dst, 0o600)
    Path("/content/prompts").mkdir(exist_ok=True)
    Path("/content/out").mkdir(exist_ok=True)
    with tarfile.open("/content/prompts.tar.gz", "r:gz") as tf:
        tf.extractall("/content/prompts")


def cache_models():
    t0 = time.monotonic()
    print("Caching google/gemma-4-E4B-it...", flush=True)
    for fn in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
        hf_hub_download("google/gemma-4-E4B-it", fn)
    print(f"Gemma 4 E4B-IT cached in {time.monotonic()-t0:.1f}s", flush=True)

    p_l14 = Path("/content/bolt_l14_27.safetensors")
    p_full = Path("/content/bolt_full.safetensors")
    if not (p_l14.exists() and p_full.exists()):
        t1 = time.monotonic()
        BOLT_REPO = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"
        BOLT_REV = "45cdd367821cb229f1484dfa665954f738f710dc"
        selected = set(json.loads(Path("/content/selected.json").read_text())["tensors"])
        print(f"Downloading {BOLT_REPO}@{BOLT_REV[:8]}...", flush=True)
        sf1 = hf_hub_download(BOLT_REPO, "model-00001-of-00001.safetensors", revision=BOLT_REV)
        raw = load_file(sf1, device="cpu")
        l14 = {k: v for k, v in raw.items() if k in selected}
        full = {k: v for k, v in raw.items() if k.startswith("model.language_model.")}
        del raw
        gc.collect()
        assert len(l14) == len(selected)
        save_file(l14, str(p_l14))
        save_file(full, str(p_full))
        del l14, full
        gc.collect()
        print(f"Built bolt_l14_27 ({len(selected)} tensors) and bolt_full in {time.monotonic()-t1:.1f}s", flush=True)


def run_eval(suite, label, cap, batch, base_patch=None):
    out_file = Path("/content/out") / f"{label}-{suite}.jsonl"
    if out_file.exists():
        print(f"Skip existing {out_file.name}", flush=True)
        return
    cmd = [
        sys.executable, "-u", "/content/colab_train_eval.py", "eval", "B0", suite,
        "--label", label,
        "--prompts", f"/content/prompts/prompts_{suite}.json",
        "--cap", str(cap),
        "--batch", str(batch),
        "--out-dir", "/content/out",
    ]
    if base_patch:
        cmd.extend(["--base-patch", str(base_patch)])
    subprocess.run(cmd, check=True)


def main():
    setup()
    cache_models()
    # Fast baselines (~20 min total on L4, keeps kernel busy & warm!)
    run_eval("dev_single", "B0_pt", 1024, 32)
    run_eval("MBPP", "B0_pt", 1024, 32)
    run_eval("HumanEval", "B0_pt", 512, 32)
    run_eval("AIME", "B0_pt", 4096, 15)
    run_eval("dev_single", "L14_27", 1024, 32, "/content/bolt_l14_27.safetensors")
    run_eval("MBPP", "L14_27", 1024, 32, "/content/bolt_l14_27.safetensors")
    run_eval("AIME", "L14_27", 4096, 15, "/content/bolt_l14_27.safetensors")
    run_eval("MBPP", "BOLT_full", 1024, 32, "/content/bolt_full.safetensors")
    run_eval("AIME", "BOLT_full", 4096, 15, "/content/bolt_full.safetensors")
    print("ALL WARMUP BASELINES DONE!", flush=True)


if __name__ == "__main__":
    main()
