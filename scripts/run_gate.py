"""Generate paired instruction-following responses on Apple Silicon."""
import json, time
from gate_data import DATA, REPORT, ROOT, CAP, BATCH, FILES, inventory, sha, manifest
from run_eval import template, encode, generate, load, mx

def tokens(prompt):
    text=template.render(messages=[{'role':'user','content':prompt}],tools=[],bos_token='<bos>',
        enable_thinking=True,conversational_mode=False,add_generation_prompt=True)
    assert text.startswith('<bos><|turn>system\n<|think|>') and text.endswith('<|turn>model\n')
    return encode(text)

def run_batch(model,name,suite,records):
    DATA.mkdir(parents=True,exist_ok=True)
    dst=DATA/f'{name}-{suite}.jsonl'
    rows=sorted([(k,tokens(r['prompt'])) for k,r in records.items()],key=lambda x:len(x[1]))
    signature=sha(json.dumps([rows,name,suite,CAP,BATCH,sha((ROOT/'protocols/phase3.md').read_bytes())]))
    done=[json.loads(line) for line in dst.read_text().splitlines()] if dst.exists() else []
    seen={r['id'] for r in done}
    assert len(seen)==len(done) and seen<=records.keys()
    assert all(r['signature']==signature and r['arm']==name for r in done)
    todo=[(k,t) for k,t in rows if k not in seen]
    if not todo: return
    print(time.strftime('%T'),name,suite,'starting',len(todo),'prompts',flush=True)
    start=time.monotonic()
    n=0
    with dst.open('a',buffering=1) as out:
        for r in generate(model,todo,CAP,BATCH):
            k=r['id']
            assert k not in seen
            seen.add(k)
            n+=r['tokens']
            dt=time.monotonic()-start
            out.write(json.dumps(dict(r,arm=name,signature=signature,prompt_sha256=records[k]['hash'],
                elapsed=dt))+'\n')
            if len(seen)%20==0 or len(seen)==len(rows) or len(seen)==1:
                print(time.strftime('%T'),name,suite,len(seen),'/',len(rows),'time_s',round(dt),
                    'tokens',n,'peak_GB',round(mx.get_peak_memory()/1e9,1),flush=True)
    assert seen==records.keys()

if __name__=='__main__':
    manifest()
    tasks=inventory()
    for suite in FILES:
        records={k:r for k,r in tasks.items() if r['suite']==suite}
        for name in ['it','bolt']:
            m=load(name)
            run_batch(m,name,suite,records)
            del m
            mx.clear_cache()
