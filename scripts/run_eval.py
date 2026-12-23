"""Greedy local non-thinking evaluation of Gemma IT, Bolt and both transfers."""
import argparse, gzip, hashlib, json, time
import mlx.core as mx
import numpy as np
from mlx_lm.utils import load_model
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.gemma4_text import logit_softcap
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
from patches import transform, ROOT, OUT

DATA = ROOT / 'models/eval'
GP = ROOT.parent / 'wsp_scaling/data_v4/gpqa_diamond_final_pool.json'
IT = ROOT / 'models/it'
tok = Tokenizer.from_file(str(IT/'tokenizer.json'))
template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
    extensions=['jinja2.ext.loopcontrols']).from_string((IT/'chat_template.jinja').read_text())
caps = {'human':512, 'aime':1024}
counts = {'gpqa':198, 'human':164, 'aime':30}
variants = ['it','middle','early','bolt']

def encode(p):
    return tok.encode(p, add_special_tokens=False).ids

def prompt(p):
    text = template.render(messages=[dict(role='user',content=p)], tools=[],
        bos_token='<bos>', enable_thinking=False, conversational_mode=False,add_generation_prompt=True)
    assert text.startswith('<bos>') and text.endswith('<|turn>model\n') and '<|think|>' not in text
    return encode(text)

def inputs(suite):
    rows = []
    if suite=='gpqa':
        for i,r in enumerate(json.loads(GP.read_text())):
            assert len(r['options'])==4
            choices = '\n'.join(f'{a}. {b}' for a,b in zip('ABCD',r['options']))
            rows.append((str(i),prompt(r['question']+'\n'+choices+'\nRespond with only the letter of the correct option.')))
    elif suite=='human':
        with gzip.open(DATA/'HumanEval.jsonl.gz','rt') as f:
            for r in map(json.loads, f):
                p = ('Complete the Python function below. Return only the full Python implementation including imports and the function signature. '
                     'Omit the docstring, tests and explanation. Use a single Python code block.\n\n'+chr(96)*3+'python\n'+r['prompt']+'\n'+chr(96)*3)
                rows.append((r['task_id'],prompt(p)))
    else:
        for r in map(json.loads,(DATA/'aime2026.jsonl').read_text().splitlines()):
            p = r['statement'] + '\nGive a concise solution and put the final integer answer in \\boxed{}. Keep your solution under 350 words.'
            rows.append((r['problem_id'],prompt(p)))
    assert len(rows)==len(set(k for k,v in rows))==counts[suite]
    return sorted(rows, key=lambda x:len(x[1]))

def load(name):
    m,_=load_model(ROOT/'models'/('bolt' if name=='bolt' else 'it'))
    mx.eval(m.parameters())
    assert m.language_model.model.embed_tokens.weight.dtype==mx.bfloat16
    if name in ('middle','early'):
        spec=json.loads((OUT/'patches.json').read_text())['variants'][name]
        mods={f'model.language_model.layers.{i}.mlp.down_proj.weight': m.layers[i].mlp.down_proj for i in spec['layers']}
        original={k:np.array(v.weight.view(mx.uint16)) for k,v in mods.items()}
        for k,a in transform(name,original).items():
            mods[k].weight=mx.array(a).view(mx.bfloat16)
            assert np.array_equal(np.array(mods[k].weight.view(mx.uint16)),a)
    return m

def gpqa(m, rows):
    ids=[encode(x) for x in 'ABCD']
    assert all(len(i)==1 for i in ids)
    model=m.language_model.model
    w=model.embed_tokens.weight[mx.array([i[0] for i in ids])]
    while rows:
        n=1
        while n<min(8,len(rows)) and (n+1)*len(rows[n][1])<=2048:
            n+=1
        chunk,rows=rows[:n],rows[n:]
        width=len(chunk[-1][1])
        x=mx.array([t+[0]*(width-len(t)) for _,t in chunk])
        hidden=model(x)[mx.arange(n),mx.array([len(t)-1 for _,t in chunk])]
        scores=logit_softcap(m.language_model.final_logit_softcapping,hidden.astype(mx.float32)@w.astype(mx.float32).T)
        for (k,t),s in zip(chunk,scores.tolist()):
            assert np.isfinite(s).all()
            yield dict(id=k,answer='ABCD'[np.argmax(s)],scores=s,prompt_tokens=len(t),tokens=0)

class Head:
    """Project the last hidden state only. Earlier logits are unused in greedy decoding."""
    def __init__(self,m):
        self.m=m.language_model
        self.make_cache=m.make_cache
        self.layers=m.layers
    def __call__(self, inputs, cache=None):
        out=self.m.model(inputs,cache=cache)[:,-1:,:]
        return logit_softcap(self.m.final_logit_softcapping,self.m.model.embed_tokens.as_linear(out))

def generate(m,rows,cap,batch):
    gen=BatchGenerator(Head(m),stop_tokens=[[1],[106],[50]],max_tokens=cap,
        completion_batch_size=batch,prefill_batch_size=8,prefill_step_size=512)
    try:
        uids=gen.insert([t for k,t in rows],[cap]*len(rows))
        items=dict(zip(uids,rows))
        output={u:[] for u in uids}
        while responses:=gen.next_generated():
            for r in responses:
                tokens=output[r.uid]
                if r.finish_reason!='stop':
                    tokens.append(r.token)
                if r.finish_reason is not None:
                    k,t=items[r.uid]
                    yield dict(id=k,prompt_tokens=len(t),answer=tok.decode(tokens,skip_special_tokens=False),
                        tokens=len(tokens),finish=r.finish_reason)
    finally:
        gen.close()

def run(name,suites,batch):
    begin=time.monotonic()
    print(time.strftime('%T'),name,'loading',flush=True)
    m=load(name)
    for suite in suites:
        rows=inputs(suite)
        dst=DATA/f'{name}-{suite}.jsonl'
        done=[json.loads(line) for line in dst.read_text().splitlines()] if dst.exists() else []
        seen={r['id'] for r in done}
        signature=hashlib.sha256(json.dumps(rows).encode()).hexdigest()
        assert len(seen)==len(done) and seen<={k for k,t in rows} and all(r['prompts_sha256']==signature for r in done)
        rows=[r for r in rows if r[0] not in seen]
        if not rows: continue
        start=time.monotonic()
        print(time.strftime('%T'),name,suite,len(rows),'input',sum(len(t) for k,t in rows),'tokens',flush=True)
        it=gpqa(m,rows) if suite=='gpqa' else generate(m,rows,caps[suite],batch)
        total=0
        with dst.open('a',buffering=1) as f:
            for r in it:
                assert r['id'] not in seen
                seen.add(r['id'])
                total+=r['tokens']
                dt=time.monotonic()-start
                f.write(json.dumps(dict(r,prompts_sha256=signature,elapsed_s=dt))+'\n')
                if len(seen)%10==0 or len(seen)==counts[suite]:
                    print(time.strftime('%T'),name,suite,len(seen),round(dt,1),'s',total,'generated',round(mx.get_peak_memory()/1e9,2),'GB',flush=True)
        assert len(seen)==counts[suite]
    print(time.strftime('%T'),name,'complete',round(time.monotonic()-begin,1),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--variants',nargs='+',default=variants,choices=variants)
    ap.add_argument('--suites',nargs='+',default=list(counts),choices=list(counts))
    ap.add_argument('--batch',type=int,default=48)
    args=ap.parse_args()
    for name in args.variants:
        run(name,args.suites,args.batch)
        mx.clear_cache()
