"""Continue only truncated AIME responses, keeping their text fixed. Check individual GPQA logits."""
from run_eval import DATA, variants, encode, tok, load, inputs, generate, mx, time, json, hashlib, np
from mlx_lm.models.gemma4_text import logit_softcap

def read(file):
    with file.open() as stream:
        return {r['id']:r for r in map(json.loads,stream)}

def verify_single(m,name):
    # Independent, unpadded, one-at-a-time check at fixed sequence-length ranks.
    pool=inputs('gpqa')
    recorded=read(DATA/f'{name}-gpqa.jsonl')
    label_ids=[encode(a)[0] for a in 'ABCD']
    checks=[]
    for pos in [0,7,24,49,74,99,124,149,174,190,196,197]:
        key,seq=pool[pos]
        single=m.language_model.model(mx.array([seq]))[0,-1].astype(mx.float32)
        table=m.language_model.model.embed_tokens.weight
        products=mx.stack([mx.sum(single*table[i].astype(mx.float32)) for i in label_ids])
        values=logit_softcap(m.language_model.final_logit_softcapping,products).tolist()
        ref=recorded[key]
        checks.append(dict(id=key, same='ABCD'[np.argmax(values)]==ref['answer'],
            max_error=max(abs(x-y) for x,y in zip(values,ref['scores']))))
    (DATA/f'{name}-singles.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(name,'GPQA single vs batched',sum(x['same'] for x in checks),'/',len(checks),
          'max logit difference',max(x['max_error'] for x in checks),flush=True)

def extend(m,name):
    start=time.monotonic()
    old=read(DATA/f'{name}-aime.jsonl')
    dst=DATA/f'{name}-continued.jsonl'
    prompts=inputs('aime')
    sig=hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
    assert len(old)==30 and all(r['prompts_sha256']==sig for r in old.values())
    done=read(dst) if dst.exists() else {}
    pending=[]
    with dst.open('a',buffering=1) as f:
        for k,t in prompts:
            if k in done: continue
            original=old[k]
            if original['finish']=='stop':
                f.write(json.dumps(original)+'\n')
                continue
            assert original['finish']=='length' and original['tokens']==1024
            prefix=encode(original['answer'])
            assert tok.decode(prefix,skip_special_tokens=False)==original['answer']
            pending.append((k,t+prefix))
        print(time.strftime('%T'),name,'continuations',len(pending),flush=True)
        if not pending: return
        for i,r in enumerate(generate(m,pending,2048,48),1):
            k=r['id']
            ref=old[k]
            out=dict(ref,answer=ref['answer']+r['answer'],tokens=1024+r['tokens'],finish=r['finish'],
                     prefix_tokens=r['prompt_tokens']-ref['prompt_tokens'],extra_s=time.monotonic()-start)
            f.write(json.dumps(out)+'\n')
            if i%5==0 or i==len(pending):
                print(time.strftime('%T'),name,'finished',i,'/',len(pending),round(time.monotonic()-start,1),'s',flush=True)
    assert len(read(dst))==30

if __name__=='__main__':
    for name in variants:
        print(time.strftime('%T'),name,'loading',flush=True)
        model=load(name)
        verify_single(model,name)
        extend(model,name)
        del model
        mx.clear_cache()
