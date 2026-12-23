"""Rerun every GPQA decision individually with identical prompts and the same projection."""
from run_eval import variants, load, gpqa, DATA, inputs, mx, hashlib, json, time

def single_run(name):
    rows=inputs('gpqa')
    signature=hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    with (DATA/f'{name}-gpqa.jsonl').open() as f:
        original={r['id']:r for r in map(json.loads,f)}
    assert len(original)==198 and all(r['prompts_sha256']==signature for r in original.values())
    model=load(name)
    start=time.monotonic()
    dst=DATA/f'{name}-individual.jsonl'
    done={}
    if dst.exists():
        with dst.open() as f:
            done={r['id']:r for r in map(json.loads,f)}
    with dst.open('a',buffering=1) as f:
        for i,(k,seq) in enumerate(rows,1):
            if k in done: continue
            result,=gpqa(model,[(k,seq)])
            assert result['id']==k and result['prompt_tokens']==original[k]['prompt_tokens']
            done[k]=result
            dt=time.monotonic()-start
            f.write(json.dumps(dict(result,prompts_sha256=signature,elapsed_s=dt))+'\n')
            if i%50==0 or i==198:
                print(time.strftime('%T'),name,i,round(dt,2),'s',flush=True)
    assert done.keys()==original.keys()
    print(name,'changed choices',sum(done[k]['answer']!=r['answer'] for k,r in original.items()),flush=True)

if __name__=='__main__':
    for v in variants:
        single_run(v)
        mx.clear_cache()
