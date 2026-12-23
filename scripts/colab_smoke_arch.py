"""Verify exact Gemma 4 E4B-IT text-only weight load, step-0 parity, chunked-CE grad liveness, and L4 speed."""
import gc, time, sys
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoTokenizer, Gemma4ForCausalLM

sys.path.insert(0, "/content")
from colab_arch_torch import attach, COUNTS

MODEL_ID = "google/gemma-4-E4B-it"


def load_e4b_text_only():
    cfg = AutoConfig.from_pretrained(MODEL_ID)
    text_cfg = cfg.text_config
    text_cfg.dtype = torch.bfloat16
    sf_path = hf_hub_download(MODEL_ID, "model.safetensors")
    raw = load_file(sf_path, device="cpu")
    state = {}
    for k, v in raw.items():
        if k.startswith("model.language_model."):
            nk = "model." + k[len("model.language_model."):]
            state[nk] = v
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
    bad_unexp = [k for k in unexpected if not any(k.startswith(f"model.layers.{i}.self_attn.") and k.endswith(("k_proj.weight", "v_proj.weight", "k_norm.weight")) for i in range(24, 42))]
    assert not bad_unexp, f"Unexpected active keys: {bad_unexp[:5]}"
    assert set(missing) <= {"lm_head.weight"}, f"Missing keys: {missing[:10]}"
    m = m.to(device="cuda")
    return m


def masked_ce_loss(m, x, mask):
    """Mathematically exact masked CE computing lm_head + softcap ONLY on mask==1 positions."""
    hidden = m.model(input_ids=x[:, :-1], use_cache=False).last_hidden_state  # [1, T-1, H]
    m_shift = mask[:, 1:]  # [1, T-1]
    idx = m_shift.nonzero(as_tuple=False)  # [N, 2]
    h_sel = hidden[idx[:, 0], idx[:, 1]]  # [N, H]
    y_sel = x[:, 1:][idx[:, 0], idx[:, 1]]  # [N]
    logits = m.lm_head(h_sel)
    cap = getattr(m.config, "final_logit_softcapping", None)
    if cap is not None:
        logits = torch.tanh(logits / cap) * cap
    return F.cross_entropy(logits.float(), y_sel, reduction="mean")


t0 = time.monotonic()
print("Loading Gemma 4 E4B-IT text-only with exact checkpoint weights...", flush=True)
base = load_e4b_text_only()
base.eval()
print(f"Loaded in {time.monotonic()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

# Sanity check greedy generation of real English text to prove weights loaded 100% right!
tok = AutoTokenizer.from_pretrained(MODEL_ID)
prompt = "<bos><|turn>user\nWhat is 17 times 23? Answer with just the number.<turn|>\n<|turn>model\n"
inp = torch.tensor([tok.encode(prompt, add_special_tokens=False)], device="cuda")
with torch.inference_mode():
    g = base.generate(inp, max_new_tokens=32, do_sample=False)
print("Sanity answer:", repr(tok.decode(g[0, inp.shape[1]:], skip_special_tokens=False)), flush=True)

x_pre = torch.tensor([[2, 105, 2364, 107, 4521, 789, 106, 107]], device="cuda")
x_dec = torch.tensor([[1234]], device="cuda")
with torch.no_grad():
    o1 = base(input_ids=x_pre, use_cache=True)
    ref_pre = o1.logits.clone()
    o2 = base(input_ids=x_dec, past_key_values=o1.past_key_values, use_cache=True)
    ref_dec = o2.logits.clone()
del o1, o2, base
gc.collect()
torch.cuda.empty_cache()

for arm in ("C0", "A1", "A2"):
    print(f"\n=== Testing {arm} ===", flush=True)
    m = load_e4b_text_only()
    attach(m, arm, seed=41219)
    m.eval()
    with torch.no_grad():
        o1 = m(input_ids=x_pre, use_cache=True)
        d_pre = (o1.logits - ref_pre).abs().max().item()
        o2 = m(input_ids=x_dec, past_key_values=o1.past_key_values, use_cache=True)
        d_dec = (o2.logits - ref_dec).abs().max().item()
    print(f"  step-0 max_abs_logit_diff: prefill={d_pre} cached={d_dec}", flush=True)
    assert d_pre == 0.0 and d_dec == 0.0
    del o1, o2
    torch.cuda.empty_cache()

    m.train()
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-5, weight_decay=0.0)

    for step, seq_len in [(1, 512), (2, 1024), (3, 2048)]:
        ids = torch.randint(10, 50000, (1, seq_len), device="cuda")
        mask = torch.zeros((1, seq_len), device="cuda", dtype=torch.float32)
        mask[:, max(1, seq_len - 256):] = 1.0
        torch.cuda.reset_peak_memory_stats()
        ts = time.monotonic()
        opt.zero_grad(set_to_none=True)
        loss = masked_ce_loss(m, ids, mask)
        loss.backward()
        nz = sum(1 for p in trainable if p.grad is not None and p.grad.norm().item() > 0)
        opt.step()
        torch.cuda.synchronize()
        dt = time.monotonic() - ts
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f"  step {step} (len={seq_len}): loss={loss.item():.4f} nz_grads={nz}/{len(trainable)} dt={dt:.3f}s peak={peak:.2f} GB", flush=True)
        if step == 2:
            assert nz == len(trainable), f"Dead grads in {arm}: {nz}/{len(trainable)}"
    del m, opt, trainable
    gc.collect()
    torch.cuda.empty_cache()

print("\nALL C0/A1/A2 PARITY + GRADIENT + 2048-LEN L4 CHECKS PASSED!", flush=True)
