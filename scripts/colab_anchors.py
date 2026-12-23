"""Fast batched E4B-IT anchor generator on Colab L4 (exact Gemma chat template, cap=384, greedy BF16)."""
import json, sys, time
from pathlib import Path
import torch
from transformers import AutoTokenizer
from jinja2.sandbox import ImmutableSandboxedEnvironment
sys.path.insert(0, "/content")
from colab_train_eval import load_base

def main():
    inp = Path("/content/anchor_prompts.json")
    out = Path("/content/anchor_outputs.jsonl")
    tmpl_path = Path("/content/it_chat_template.jinja")
    items = json.loads(inp.read_text())
    tmpl = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
    ).from_string(tmpl_path.read_text())

    tok = AutoTokenizer.from_pretrained("google/gemma-4-E4B-it")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = 0

    model = load_base()
    model.eval()

    rendered = []
    for item in items:
        text = tmpl.render(
            messages=[{"role": "user", "content": item["prompt"]}],
            tools=[], bos_token="<bos>", enable_thinking=False,
            conversational_mode=False, add_generation_prompt=True,
        )
        ids = tok.encode(text, add_special_tokens=False)
        rendered.append((item["id"], ids))

    # Sort by length for minimal padding waste
    rendered.sort(key=lambda x: len(x[1]))
    BATCH = 32
    CAP = 384
    STOP = [1, 106, 50]
    t0 = time.monotonic()
    done = 0
    with out.open("w") as f:
        for i in range(0, len(rendered), BATCH):
            chunk = rendered[i:i + BATCH]
            max_len = max(len(ids) for _, ids in chunk)
            input_ids = torch.full((len(chunk), max_len), tok.pad_token_id, dtype=torch.long, device="cuda")
            attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device="cuda")
            for j, (_, ids) in enumerate(chunk):
                input_ids[j, max_len - len(ids):] = torch.tensor(ids, dtype=torch.long)
                attn_mask[j, max_len - len(ids):] = 1
            with torch.inference_mode():
                gen = model.generate(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    max_new_tokens=CAP,
                    do_sample=False,
                    eos_token_id=STOP,
                    pad_token_id=tok.pad_token_id,
                    use_cache=True,
                )
            new_toks = gen[:, max_len:].cpu().tolist()
            for (item_id, prompt_ids), toks in zip(chunk, new_toks):
                # Trim at first stop token
                finish = "length"
                trimmed = []
                for t in toks:
                    if t in STOP:
                        finish = "stop"
                        break
                    trimmed.append(t)
                ans = tok.decode(trimmed, skip_special_tokens=False)
                f.write(json.dumps({
                    "id": item_id,
                    "prompt_tokens": len(prompt_ids),
                    "answer": ans,
                    "tokens": len(trimmed),
                    "finish": finish,
                }) + "\n")
            f.flush()
            done += len(chunk)
            print(f"anchors {done}/{len(rendered)} ({time.monotonic()-t0:.1f}s)", flush=True)
    print(f"DONE {done} anchors in {time.monotonic()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
