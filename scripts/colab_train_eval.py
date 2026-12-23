"""Colab GPU Stage 2 trainer & batched evaluator for Gemma 4 E4B-IT (B0, C0, A1, A2, and Bolt L14-27 Stack)."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer, Gemma4ForCausalLM

sys.path.insert(0, "/content")
from colab_arch_torch import COUNTS, adapter_state_dict, attach, get_text_model, load_adapter_state_dict

MODEL_ID = "google/gemma-4-E4B-it"
STOP_IDS = [1, 106, 50]
SEED = 41219


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_base(base_patch: Path | None = None) -> Gemma4ForCausalLM:
    cfg = AutoConfig.from_pretrained(MODEL_ID)
    text_cfg = cfg.text_config
    text_cfg.dtype = torch.bfloat16
    sf_path = hf_hub_download(MODEL_ID, "model.safetensors")
    raw = load_file(sf_path, device="cpu")
    state = {}
    for k, v in raw.items():
        if k.startswith("model.language_model."):
            state["model." + k[len("model.language_model."):]] = v
    del raw
    gc.collect()
    import torch.nn as nn
    orig_inits = {k: getattr(nn.init, k) for k in ("normal_", "uniform_", "kaiming_uniform_", "xavier_uniform_", "zeros_", "ones_")}
    noop = lambda t, *a, **kw: t
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    for k in orig_inits:
        setattr(nn.init, k, noop)
    try:
        m = Gemma4ForCausalLM(text_cfg)
    finally:
        for k, v in orig_inits.items():
            setattr(nn.init, k, v)
        torch.set_default_dtype(prev_dtype)
    missing, unexpected = m.load_state_dict(state, strict=False, assign=True)
    del state
    gc.collect()
    m.tie_weights()
    bad_unexp = [
        k for k in unexpected
        if not any(
            k.startswith(f"model.layers.{i}.self_attn.") and k.endswith(("k_proj.weight", "v_proj.weight", "k_norm.weight"))
            for i in range(24, 42)
        )
    ]
    assert not bad_unexp, f"Unexpected active keys: {bad_unexp[:5]}"
    assert set(missing) <= {"lm_head.weight"}, f"Missing keys: {missing[:10]}"
    m = m.to(device="cuda")
    if base_patch is not None:
        patch = load_file(str(base_patch))
        sd = m.state_dict()
        applied = 0
        with torch.no_grad():
            for k, v in patch.items():
                tk = k.replace("model.language_model.", "model.")
                if tk in sd:
                    assert sd[tk].shape == v.shape, f"Shape mismatch {tk}: {sd[tk].shape} vs {v.shape}"
                    sd[tk].copy_(v.to(device=sd[tk].device, dtype=sd[tk].dtype))
                    applied += 1
        assert applied > 0, "No tensors applied from base_patch!"
        print(f"Applied {applied}/{len(patch)} BF16 tensors from {base_patch.name}", flush=True)
    return m


def masked_ce_loss(m: Gemma4ForCausalLM, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    hidden = m.model(input_ids=x[:, :-1], use_cache=False).last_hidden_state
    idx = mask[:, 1:].nonzero(as_tuple=False)
    h_sel = hidden[idx[:, 0], idx[:, 1]]
    y_sel = x[:, 1:][idx[:, 0], idx[:, 1]]
    logits = m.lm_head(h_sel)
    cap = getattr(m.config, "final_logit_softcapping", None)
    if cap is not None:
        logits = torch.tanh(logits / cap) * cap
    return F.cross_entropy(logits.float(), y_sel, reduction="mean")


def cmd_train(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stream_path = Path(args.stream)
    rows = [json.loads(line) for line in stream_path.read_text().splitlines()]
    print(f"Loaded {len(rows)} locked training samples from {stream_path}", flush=True)

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    m = load_base(Path(args.base_patch) if args.base_patch else None)
    m.eval()

    # Capture step-0 reference logits BEFORE attach
    x_pre = torch.tensor([[2, 105, 2364, 107, 4521, 789, 106, 107]], device="cuda")
    x_dec = torch.tensor([[1234]], device="cuda")
    with torch.no_grad():
        o1 = m(input_ids=x_pre, use_cache=True)
        ref_pre = o1.logits.clone()
        o2 = m(input_ids=x_dec, past_key_values=o1.past_key_values, use_cache=True)
        ref_dec = o2.logits.clone()
    del o1, o2
    torch.cuda.empty_cache()

    attach(m, args.arm, seed=SEED)
    m.eval()
    with torch.no_grad():
        o1 = m(input_ids=x_pre, use_cache=True)
        d_pre = (o1.logits - ref_pre).abs().max().item()
        o2 = m(input_ids=x_dec, past_key_values=o1.past_key_values, use_cache=True)
        d_dec = (o2.logits - ref_dec).abs().max().item()
    print(f"[{args.label}] Step-0 parity: prefill_diff={d_pre}, cached_diff={d_dec}", flush=True)
    assert d_pre == 0.0 and d_dec == 0.0, f"Step-0 parity failed: {d_pre}, {d_dec}"
    del o1, o2, ref_pre, ref_dec
    torch.cuda.empty_cache()

    m.train()
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-5, weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8)

    t0 = time.monotonic()
    metrics = []
    total_tokens = 0
    loss_tokens = 0
    torch.cuda.reset_peak_memory_stats()

    for i, sample in enumerate(rows, 1):
        toks = sample["tokens"]
        msk = sample["mask"]
        assert len(toks) == len(msk) <= 2048 and sum(msk) > 0
        total_tokens += len(toks)
        loss_tokens += sum(msk)

        x = torch.tensor([toks], dtype=torch.long, device="cuda")
        mask = torch.tensor([msk], dtype=torch.float32, device="cuda")

        ts = time.monotonic()
        opt.zero_grad(set_to_none=True)
        loss = masked_ce_loss(m, x, mask)
        loss.backward()
        if i == 2:
            nz = sum(1 for p in trainable if p.grad is not None and p.grad.norm().item() > 0)
            assert nz == len(trainable), f"Dead grads at step 2: {nz}/{len(trainable)}"
        opt.step()
        val = loss.item()
        if not math.isfinite(val):
            raise RuntimeError(f"Non-finite loss on {args.label} step {i}: {val}")
        metrics.append({"loss": round(val, 5), "seconds": round(time.monotonic() - ts, 4)})
        if i == 1 or i % 100 == 0 or i == len(rows):
            elapsed = time.monotonic() - t0
            avg_loss = sum(x["loss"] for x in metrics[-100:]) / len(metrics[-100:])
            eta = (elapsed / i) * (len(rows) - i)
            print(
                f"[{args.label}] step {i}/{len(rows)} | avg100_loss={avg_loss:.4f} | elapsed={elapsed:.1f}s | eta={eta:.0f}s",
                flush=True,
            )

    torch.cuda.synchronize()
    total_sec = time.monotonic() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    sd = adapter_state_dict(m)
    assert all(torch.isfinite(v).all().item() for v in sd.values())
    dest = out_dir / f"{args.label}.safetensors"
    save_file(sd, str(dest))
    report = {
        "label": args.label,
        "arm": args.arm,
        "base_patch": str(args.base_patch) if args.base_patch else None,
        "steps": len(rows),
        "tokens": total_tokens,
        "loss_tokens": loss_tokens,
        "trainable": COUNTS[args.arm],
        "sha256": sha256_file(dest),
        "peak_GB": round(peak_gb, 3),
        "seconds": round(total_sec, 2),
        "step0_parity": {"prefill": 0.0, "cached": 0.0},
        "final_avg100_loss": round(sum(x["loss"] for x in metrics[-100:]) / len(metrics[-100:]), 5),
        "metrics": metrics,
    }
    (out_dir / f"{args.label}-training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[{args.label}] SAVED {dest} | total={total_sec:.1f}s | peak={peak_gb:.2f} GB", flush=True)


def cmd_eval(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = json.loads(Path(args.prompts).read_text())
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    m = load_base(Path(args.base_patch) if args.base_patch else None)
    if args.arm != "B0":
        attach(m, args.arm, seed=SEED)
        load_adapter_state_dict(m, load_file(str(args.adapter)))
    m.eval()

    # Sort by prompt length for minimal padding, then restore original order when saving
    indexed = list(enumerate(prompts))
    indexed.sort(key=lambda x: len(x[1]["ids"]))

    results_by_idx = {}
    batch = args.batch
    cap = args.cap
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    total_gen_tokens = 0

    for start in range(0, len(indexed), batch):
        chunk = indexed[start:start + batch]
        max_len = max(len(item["ids"]) for _, item in chunk)
        input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device="cuda")
        attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device="cuda")
        for j, (_, item) in enumerate(chunk):
            ids = item["ids"]
            input_ids[j, max_len - len(ids):] = torch.tensor(ids, dtype=torch.long)
            attn_mask[j, max_len - len(ids):] = 1
        ts = time.monotonic()
        with torch.inference_mode():
            gen = m.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=cap,
                do_sample=False,
                eos_token_id=STOP_IDS,
                pad_token_id=pad_id,
                use_cache=True,
            )
        torch.cuda.synchronize()
        dt = time.monotonic() - ts
        peak = torch.cuda.max_memory_allocated()
        new_toks = gen[:, max_len:].cpu().tolist()
        per_item_sec = dt / len(chunk)
        for (orig_idx, item), toks in zip(chunk, new_toks):
            finish = "length"
            trimmed = []
            for t in toks:
                if t in STOP_IDS:
                    finish = "stop"
                    break
                trimmed.append(t)
            ans = tok.decode(trimmed, skip_special_tokens=False)
            total_gen_tokens += len(trimmed)
            results_by_idx[orig_idx] = {
                "id": item["id"],
                "prompt_tokens": len(item["ids"]),
                "answer": ans,
                "tokens": len(trimmed),
                "finish": finish,
                "seconds": per_item_sec,
                "peak_bytes": peak,
                "prompt_sha256": item["prompt_sha256"],
            }
        done = min(start + batch, len(indexed))
        elapsed = time.monotonic() - t0
        print(
            f"[{args.label} {args.suite}] {done}/{len(indexed)} | {total_gen_tokens/max(elapsed,0.1):.1f} tok/s | {elapsed:.1f}s",
            flush=True,
        )

    out_path = out_dir / f"{args.label}-{args.suite}.jsonl"
    with out_path.open("w") as f:
        for i in range(len(prompts)):
            f.write(json.dumps(results_by_idx[i]) + "\n")
    elapsed = time.monotonic() - t0
    print(
        f"[{args.label} {args.suite}] DONE {len(prompts)} items | {total_gen_tokens} tok | {total_gen_tokens/elapsed:.1f} tok/s | {elapsed:.1f}s | peak={torch.cuda.max_memory_allocated()/1e9:.2f} GB",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("arm", choices=list(COUNTS))
    tr.add_argument("--label", required=True)
    tr.add_argument("--stream", required=True)
    tr.add_argument("--out-dir", default="/content/out")
    tr.add_argument("--base-patch", default=None)

    ev = sub.add_parser("eval")
    ev.add_argument("arm", choices=["B0", *COUNTS])
    ev.add_argument("suite")
    ev.add_argument("--label", required=True)
    ev.add_argument("--prompts", required=True)
    ev.add_argument("--cap", type=int, required=True)
    ev.add_argument("--batch", type=int, default=32)
    ev.add_argument("--adapter", default=None)
    ev.add_argument("--base-patch", default=None)
    ev.add_argument("--out-dir", default="/content/out")

    args = p.parse_args()
    if args.cmd == "train":
        cmd_train(args)
    else:
        cmd_eval(args)


if __name__ == "__main__":
    main()
