"""Paired exact retrieval diagnostics on one deterministic dense ledger per length."""
from pathlib import Path
import copy, json, random, re, time, sys
from gate_data import ROOT, sha
from run_eval import Head, mx, load, prompt, encode, tok
from transfer_model import build

OUT=ROOT/'reports/phase4/prechecks/context'
LENGTHS=[8192,65536,98304,131072]
CAP=64
CHUNK=512
ARMS=['it','layers14_27','bolt']

def cases(length):
    rng=random.Random(41219+length)
    # Generate unique keys and values without replacement. Same format at every depth.
    n=length//12
    keys=rng.sample(range(100000,1000000),n)
    values=rng.sample(range(100000,1000000),n)
    marker='INSERTLEDGERHERE'
    intro="Read this ledger of six-digit IDs and their six-digit codes.\n"
    prefix=encode('<bos><|turn>user\n'+intro)
    line=lambda i:f"ID {keys[i]} code {values[i]}\n"
    sample=encode(line(0))
    depth=[.1,.5,.9]
    targets=[round((length*d-len(prefix))/len(sample)) for d in depth]
    suffixes=[]
    for query in [[0],[1],[2],[2,0,1]]:
        ids=', '.join(str(keys[targets[q]]) for q in query)
        tail=f"Return the codes for the following IDs in the given order: {ids}. Output only the six-digit codes separated by spaces."
        text=prompt(intro+marker+'\n'+tail)
        assert text[:len(prefix)]==prefix and text[len(prefix):][:len(encode(marker+'\n'))]==encode(marker+'\n')
        suffixes.append((query,text[len(prefix)+len(encode(marker+'\n')):]))
    size=length-CAP-max(len(t) for _,t in suffixes)
    count=(size-len(prefix))//len(sample)
    body=''.join(line(i) for i in range(count))
    common=prefix+encode(body)
    assert count<n and len(common)==len(prefix)+count*len(sample) and max(targets)<count
    # Exact total budgets, including a reserved generation allowance.
    for query,suffix in suffixes:
        pad=length-CAP-len(common)-len(suffix)
        assert 0<=pad<80
        tokens=common+encode('\n')*pad+suffix
        assert len(tokens)==length-CAP
        yield dict(key='-'.join(str(int(100*depth[q])) for q in query),
                   token_positions=[len(prefix)+targets[q]*len(sample) for q in query],
                   expected=[str(values[targets[q]]) for q in query],
                   sha256=sha(json.dumps(tokens)),prefix=common,suffix=tokens[len(common):])

def fork(cache):
    cloned=[copy.copy(c) for c in cache]
    for a,b in zip(cache,cloned):
        b.state=tuple(mx.array(v) if isinstance(v,mx.array) else v for v in a.state)
    return cloned

def answer(head,cache,tokens):
    output=[]
    state=fork(cache)
    for _ in range(CAP):
        token=mx.argmax(head(mx.array([tokens]),cache=state)[0,-1]).item()
        if token in (1,50,106): break
        output.append(token)
        tokens=[token]
    return tok.decode(output,skip_special_tokens=False).strip(),len(output)

def run(arm):
    model=None
    OUT.mkdir(parents=True,exist_ok=True)
    for length in LENGTHS[:2 if arm=='bolt' else 4]:
        dst=OUT/f'{arm}-{length}.json'
        rows=list(cases(length))
        if dst.exists():
            prev=json.loads(dst.read_text())
            assert [r['sha256'] for r in prev['items']]==[r['sha256'] for r in rows]
            continue
        if model is None:
            model=build('middle') if arm=='layers14_27' else load(arm)
        print(time.ctime(),arm,length,flush=True)
        head=Head(model)
        cache=head.make_cache()
        mx.clear_cache()
        mx.reset_peak_memory()
        start=time.monotonic()
        inputs=rows[0]['prefix']
        for i in range(0,len(inputs),CHUNK):
            h=model.language_model.model(mx.array([inputs[i:i+CHUNK]]),cache=cache)
            mx.eval(h,[c.state for c in cache])
            if (i+CHUNK)%8192==0 or i+CHUNK>=len(inputs):
                print(time.ctime(),arm,length,min(i+CHUNK,len(inputs)),round(time.monotonic()-start,2),flush=True)
        prefill=time.monotonic()-start
        for r in rows:
            r.pop('prefix')
            r['answer'],r['output_tokens']=answer(head,cache,r.pop('suffix'))
            assert all(c.offset==len(inputs) for c in cache)
            r['exact']=r['answer']==' '.join(r['expected'])
            r['ordered_codes']=re.findall(r'\d+',r['answer'])==r['expected']
        summary=dict(arm=arm,budget=length,input_tokens=length-CAP,reserved=CAP,common_tokens=len(inputs),
                     prefill_s=prefill,total_s=time.monotonic()-start,peak_mlx_gb=mx.get_peak_memory()/1e9,items=rows)
        tmp=dst.with_suffix('.part')
        tmp.write_text(json.dumps(summary,indent=2)+'\n')
        tmp.replace(dst)
        print(time.ctime(),dst.name,sum(r['exact'] for r in rows),'/ 4',flush=True)
        del cache,h
        mx.clear_cache()

if __name__=='__main__':
    assert sys.argv[1] in ARMS
    run(sys.argv[1])
