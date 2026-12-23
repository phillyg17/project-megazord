"""Export exact Astra-tokenized prompt bundles for Colab Stage 2 evaluation & anchor completion."""
import json
from pathlib import Path
from stage1_data import RAW as TRAIN
from stage1_generate import CODE_INSTRUCTION
from stage2_eval import items as stage2_items, OUT as STAGE2_OUT
from qualify_phase4 import digest, load
from run_eval import template, encode

BUNDLE_DIR = TRAIN.parent / "colab_bundles"
BUNDLE_DIR.mkdir(parents=True, exist_ok=True)


def export_suites():
    for suite in ("MBPP", "HumanEval", "AIME", "IFBench", "IFEval"):
        rows = stage2_items(suite)
        out = [{"id": k, "ids": ids, "prompt_sha256": digest(ids)} for k, ids in rows]
        p = BUNDLE_DIR / f"prompts_{suite}.json"
        p.write_text(json.dumps(out))
        print(f"Exported {suite}: {len(out)} prompts -> {p.name} ({p.stat().st_size/1e3:.1f} KB)")

    # Export dev_single (100 single-turn coding problems)
    dev_ids = set(load(TRAIN / "dev.json")["ids"])
    pool = load(TRAIN / "pool.json")
    dev_single = [t for t in pool if t["id"] in dev_ids and t["kind"] == "single"]
    out = []
    for t in dev_single:
        text = template.render(
            messages=[{"role": "user", "content": CODE_INSTRUCTION + t["prompt"]}],
            tools=[], bos_token="<bos>", enable_thinking=False,
            conversational_mode=False, add_generation_prompt=True,
        )
        ids = encode(text)
        out.append({"id": t["id"], "ids": ids, "prompt_sha256": digest(ids)})
    p = BUNDLE_DIR / "prompts_dev_single.json"
    p.write_text(json.dumps(out))
    print(f"Exported dev_single: {len(out)} prompts -> {p.name} ({p.stat().st_size/1e3:.1f} KB)")


if __name__ == "__main__":
    export_suites()
