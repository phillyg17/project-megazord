"""Colab L4 Stage 2 orchestrator: trains & evaluates A1, A2, (plus C0 / MEGAZORD-E4B-Stack) on locked stream."""
import argparse, gzip, json, subprocess, sys, time
from pathlib import Path


def ensure_unpacked(gz_path: Path, dst: Path):
    if dst.exists():
        return
    with gzip.open(gz_path, "rb") as src, dst.open("wb") as out:
        out.write(src.read())
    print(f"Unpacked {gz_path.name} -> {dst.name} ({dst.stat().st_size/1e6:.2f} MB)", flush=True)


def run_train(arm: str, label: str, stream: Path, base_patch: str | None = None):
    done = Path("/content/out") / f"{label}-training.json"
    if done.exists():
        print(f"Skip existing training {label}", flush=True)
        return
    cmd = [
        sys.executable, "-u", "/content/colab_train_eval.py", "train", arm,
        "--label", label,
        "--stream", str(stream),
        "--out-dir", "/content/out",
    ]
    if base_patch:
        cmd.extend(["--base-patch", base_patch])
    subprocess.run(cmd, check=True)


def run_eval(arm: str, suite: str, label: str, cap: int, batch: int, adapter: str | None = None, base_patch: str | None = None):
    out_file = Path("/content/out") / f"{label}-{suite}.jsonl"
    if out_file.exists():
        print(f"Skip existing eval {out_file.name}", flush=True)
        return
    cmd = [
        sys.executable, "-u", "/content/colab_train_eval.py", "eval", arm, suite,
        "--label", label,
        "--prompts", f"/content/prompts/prompts_{suite}.json",
        "--cap", str(cap),
        "--batch", str(batch),
        "--out-dir", "/content/out",
    ]
    if adapter:
        cmd.extend(["--adapter", adapter])
    if base_patch:
        cmd.extend(["--base-patch", base_patch])
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train_eval_arch", "eval_arm", "train_eval_stack"])
    p.add_argument("--arm", default=None)
    p.add_argument("--label", default=None)
    p.add_argument("--adapter", default=None)
    p.add_argument("--suites", default="dev_single,MBPP,HumanEval,AIME,IFBench,IFEval")
    args = p.parse_args()

    stream = Path("/content/train_stream.jsonl")
    gz = Path("/content/train_stream.jsonl.gz")
    if gz.exists():
        ensure_unpacked(gz, stream)

    suite_cfg = {
        "dev_single": (1024, 32),
        "MBPP": (1024, 32),
        "HumanEval": (512, 32),
        "AIME": (4096, 15),
        "IFBench": (4096, 16),
        "IFEval": (4096, 16),
    }

    if args.mode == "train_eval_arch":
        # Train A1 & A2, then run fast coding/math suites first so results are downloadable immediately,
        # followed by full IFBench + IFEval.
        for arm in ("A1", "A2"):
            run_train(arm, arm, stream)
            adp = f"/content/out/{arm}.safetensors"
            for s in ("dev_single", "MBPP", "HumanEval", "AIME"):
                cap, bs = suite_cfg[s]
                run_eval(arm, s, arm, cap, bs, adapter=adp)
        for arm in ("A1", "A2"):
            adp = f"/content/out/{arm}.safetensors"
            for s in ("IFBench", "IFEval"):
                cap, bs = suite_cfg[s]
                run_eval(arm, s, arm, cap, bs, adapter=adp)
    elif args.mode == "eval_arm":
        assert args.arm and args.label
        for s in args.suites.split(","):
            cap, bs = suite_cfg[s]
            run_eval(args.arm, s, args.label, cap, bs, adapter=args.adapter)
    elif args.mode == "train_eval_stack":
        assert args.arm in ("C0", "A1", "A2")
        label = args.label or f"STACK_{args.arm}"
        patch = "/content/bolt_l14_27.safetensors"
        run_train(args.arm, label, stream, base_patch=patch)
        adp = f"/content/out/{label}.safetensors"
        for s in args.suites.split(","):
            cap, bs = suite_cfg[s]
            run_eval(args.arm, s, label, cap, bs, adapter=adp, base_patch=patch)
    print(f"PIPELINE MODE {args.mode} COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
