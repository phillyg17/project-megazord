"""Verify & convert FP32 adapter safetensors between MLX (phase4_arch.py) and PyTorch (colab_arch_torch.py)."""
import argparse, sys
from pathlib import Path
from safetensors.torch import load_file, save_file


def inspect(path: Path):
    sd = load_file(str(path))
    keys = sorted(sd.keys())
    total = sum(v.numel() for v in sd.values())
    print(f"{path.name}: {len(keys)} tensors, {total:,} params | sample keys: {keys[:3]} ... {keys[-2:]}")
    return sd


def convert(src: Path, dst: Path, strip_prefix: str = "", add_prefix: str = ""):
    sd = load_file(str(src))
    out = {}
    for k, v in sd.items():
        nk = k[len(strip_prefix):] if (strip_prefix and k.startswith(strip_prefix)) else k
        nk = add_prefix + nk
        out[nk] = v.contiguous()
    save_file(out, str(dst))
    print(f"Converted {src.name} -> {dst.name} ({len(out)} tensors)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("--dst", default=None)
    p.add_argument("--strip-prefix", default="")
    p.add_argument("--add-prefix", default="")
    args = p.parse_args()
    inspect(Path(args.src))
    if args.dst:
        convert(Path(args.src), Path(args.dst), args.strip_prefix, args.add_prefix)
