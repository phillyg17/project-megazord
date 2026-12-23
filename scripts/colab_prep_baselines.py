"""Run on Colab L4 while M1 Max generates Cascade-3 + Muse datasets:
1. Unpack prompts.tar.gz
2. Finish remaining E4B-IT anchors (batch=32)
3. Build exact Bolt Layers 14-27 patch from nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16
4. Run B0 (PyTorch parity) + Layers 14-27 + Full Bolt baselines on MBPP, AIME, dev_single, HumanEval, IFBench, IFEval.
"""
import gc, json, subprocess, sys, tarfile, time
from pathlib import Path
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file

sys.path.insert(0, "/content")


def build_bolt_patches():
    p_l14 = Path("/content/bolt_l14_27.safetensors")
    p_full = Path("/content/bolt_full.safetensors")
    if p_l14.exists() and p_full.exists():
        print("Bolt patches already built.", flush=True)
        return
    t0 = time.monotonic()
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
    assert len(l14) == len(selected), f"Expected {len(selected)} tensors, got {len(l14)}"
    save_file(l14, str(p_l14))
    save_file(full, str(p_full))
    del l14, full
    gc.collect()
    print(f"Built bolt_l14_27 ({len(selected)} tensors) and bolt_full in {time.monotonic()-t0:.1f}s", flush=True)


def run_eval_cmd(arm, suite, label, cap, batch, base_patch=None):
    out_file = Path("/content/out") / f"{label}-{suite}.jsonl"
    if out_file.exists():
        print(f"Skipping existing {out_file.name}", flush=True)
        return
    cmd = [
        sys.executable, "/content/colab_train_eval.py", "eval", arm, suite,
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
    Path("/content/prompts").mkdir(exist_ok=True)
    Path("/content/out").mkdir(exist_ok=True)
    with tarfile.open("/content/prompts.tar.gz", "r:gz") as tf:
        tf.extractall("/content/prompts")

    # 1. Finish remaining E4B-IT anchors (~3 min)
    if not Path("/content/anchor_outputs.jsonl").exists():
        print("\n=== Step 1: Generating remaining E4B-IT anchors on L4 ===", flush=True)
        subprocess.run([sys.executable, "/content/colab_anchors.py"], check=True)

    # 2. Download Bolt & build Layers 14-27 patch
    print("\n=== Step 2: Building Bolt Layers 14-27 patch ===", flush=True)
    build_bolt_patches()

    # 3. Run exact PyTorch B0 baselines (same L4 GPU/kernels as C0/A1/A2)
    print("\n=== Step 3: Running B0 PyTorch baselines on L4 ===", flush=True)
    run_eval_cmd("B0", "dev_single", "B0_pt", 1024, 32)
    run_eval_cmd("B0", "MBPP", "B0_pt", 1024, 32)
    run_eval_cmd("B0", "HumanEval", "B0_pt", 512, 32)
    run_eval_cmd("B0", "AIME", "B0_pt", 4096, 15)
    run_eval_cmd("B0", "IFBench", "B0_pt", 4096, 16)
    run_eval_cmd("B0", "IFEval", "B0_pt", 4096, 16)

    # 4. Run Layers 14-27 & Full Bolt reference rows on MBPP + AIME + dev_single
    print("\n=== Step 4: Running Layers 14-27 & Full Bolt baselines on L4 ===", flush=True)
    run_eval_cmd("B0", "dev_single", "L14_27", 1024, 32, base_patch="/content/bolt_l14_27.safetensors")
    run_eval_cmd("B0", "MBPP", "L14_27", 1024, 32, base_patch="/content/bolt_l14_27.safetensors")
    run_eval_cmd("B0", "AIME", "L14_27", 4096, 15, base_patch="/content/bolt_l14_27.safetensors")
    run_eval_cmd("B0", "MBPP", "BOLT_full", 1024, 32, base_patch="/content/bolt_full.safetensors")
    run_eval_cmd("B0", "AIME", "BOLT_full", 4096, 15, base_patch="/content/bolt_full.safetensors")
    print("\n=== ALL PREP & BASELINES COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
