"""Compare rendered prompt tokens without inference. Save counts and a synthetic example only."""
import hashlib
import json
from pathlib import Path

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment
import tokenizers
from tokenizers import Tokenizer

from checkpoints import ROOT, folder

OUT = ROOT / "reports/phase1"
SOURCE = ROOT.parent / "lfm3_long_context"
DATA = {"IFEval": (SOURCE/"data/ifeval/input_data.jsonl", 541),
        "IFBench": (SOURCE/"third_party/liquid_eval/IFBench/data/IFBench_test.jsonl", 300)}
TOOL = {"type": "function", "function": {"name": "lookup", "description": "Find a record by ID.",
        "parameters": {"type":"object", "properties":{"id":{"type":"integer","description":"Record ID"}},
                       "required":["id"]}}}


def sample(text):
    return [{"role": "user", "content":"Which city is listed in record 4?"},
            {"role":"assistant","content":text,"tool_calls":[{"id":"x","type":"function",
                "function":{"name":"lookup","arguments":{"id":4}}}]},
            {"role":"tool","tool_call_id":"x","name":"lookup","content":"Paris"}]


def main():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    folders = list(map(folder, ("it","bolt")))
    renders = [env.from_string((p/"chat_template.jinja").read_text()) for p in folders]
    token = [Tokenizer.from_file(str(p/"tokenizer.json")) for p in folders]
    result = {"jinja":jinja2.__version__, "tokenizers":tokenizers.__version__, "probes":[]}
    sets = {}
    for name, (source, count) in DATA.items():
        prompts = [json.loads(line)["prompt"] for line in source.read_text().splitlines()]
        if len(prompts) != count:
            raise ValueError(f"Incomplete source for {name}")
        result[name+"_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        sets[name] = [[{"role":"user", "content":p}] for p in prompts]
    sets["tool_only"] = [sample("")]
    sets["tool_and_text"] = [sample("I will look it up.")]
    for name, items in sets.items():
        for thinking in (False, True):
            summary = dict(probe=name, thinking=thinking, count=len(items),
                           template_differences=0, tokenizer_only_differences=0, native_id_differences=0)
            for messages in items:
                texts = [t.render(messages=messages, tools=[TOOL] if name.startswith("tool") else [],
                                  bos_token="<bos>", enable_thinking=thinking,
                                  conversational_mode=False, add_generation_prompt=True) for t in renders]
                ids = [t.encode(s, add_special_tokens=False).ids for t,s in zip(token,texts)]
                summary["template_differences"] += texts[0] != texts[1]
                summary["tokenizer_only_differences"] += ids[0] != token[1].encode(texts[0], add_special_tokens=False).ids
                summary["native_id_differences"] += ids[0] != ids[1]
                if name == "tool_and_text":
                    summary["it_tail"], summary["bolt_tail"] = [s.split("record 4?")[-1] for s in texts]
            result["probes"].append(summary)
            print(name, thinking, summary["count"], "different native sequences", summary["native_id_differences"])
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT/"input_checks.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
