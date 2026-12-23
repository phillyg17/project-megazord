"""Deterministic local prompt inventory and preassigned discovery/confirmation split."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parent/'lfm3_long_context'
EXT=PROJECT/'third_party/liquid_eval'
FILES={'IFBench':(EXT/'IFBench/data/IFBench_test.jsonl',300),
       'IFEval':(PROJECT/'data/ifeval/input_data.jsonl',541)}
DATA=ROOT/'models/gate'
REPORT=ROOT/'reports/phase3'
PRIMARY={'IFBench':'prompt_loose','IFEval':'prompt_strict'}
CAP=4096
BATCH=64

def sha(x):
    return hashlib.sha256(x if isinstance(x,bytes) else x.encode()).hexdigest()

def inventory():
    lock=json.loads((ROOT/'reports/phase1/input_checks.json').read_text())
    items={}
    for suite,(source,n) in FILES.items():
        assert sha(source.read_bytes())==lock[suite+'_sha256']
        prompts=[json.loads(line)['prompt'] for line in source.read_text().splitlines()]
        assert len(prompts)==len(set(prompts))==n
        reserved=set(sorted(prompts,key=lambda p:sha('mz3-v1|'+p))[:n//3])
        for i,p in enumerate(prompts):
            items[f'{suite}-{i:03}']=dict(suite=suite,index=i,prompt=p,hash=sha(p),
                split='confirmation' if p in reserved else 'discovery')
    return items

def manifest():
    REPORT.mkdir(exist_ok=True,parents=True)
    record={k:{a:v for a,v in r.items() if a!='prompt'} for k,r in inventory().items()}
    path=REPORT/'split.json'
    if path.exists(): assert json.loads(path.read_text())==record
    else: path.write_text(json.dumps(record,indent=2)+'\n')
    print(len(record),'prompts, split',sha(path.read_bytes()))

if __name__=='__main__':
    manifest()
