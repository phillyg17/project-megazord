"""Single-pass Stage 2 scoring under phase4_override_directive.md."""
import csv, fcntl, json, os, sys, time
from pathlib import Path
from phase4_queue import now, load, write
from gate_data import ROOT, inventory, sha
from qualify_phase4 import RAW as PRE, MLX, check_code, save_fixed, digest, MANIFEST
from grade_human import extract
from score_eval import DATA, lines, score_math, LOCK
from score_gate import final_answer

RAW=PRE.parent/'stage2'
OUT=MANIFEST.parent.parent/'stage2'
CAP={'MBPP':1024,'AIME':4096,'IFBench':4096,'IFEval':4096,'HumanEval':512}
SEED=41219
sys.path.insert(0,str(MLX))


def reuse():
    for suite,n in [('IFBench',300),('IFEval',541),('HumanEval',164)]:
        if suite=='HumanEval':
            path=DATA/'it-graded.json'
            grades={k:(v['status']=='pass') for k,v in load(path).items()}
            assert set(grades)=={f'HumanEval/{i}' for i in range(n)}
        else:
            path=ROOT/'reports/phase3'/(suite+'.csv')
            with path.open() as f:
                grades={r['id']:{k:int(r['it_'+k]) for k in ('prompt_strict','prompt_loose')} for r in csv.DictReader(f)}
            assert set(grades)=={k for k,r in inventory().items() if r['suite']==suite}
        save_fixed(OUT/('B0-'+suite+'.json'),dict(source=str(path.relative_to(ROOT)),sha256=sha(path.read_bytes()),
            cap=CAP[suite],thinking=suite!='HumanEval',schedule='archived batched, reused per directive',grades=grades))


def items(suite):
    from run_eval import prompt, inputs
    from run_gate import tokens
    if suite=='MBPP':
        tasks=load(PRE/'problems.json')
        assert {k:digest(t) for k,t in tasks.items()}==load(MANIFEST)['mbpp']
        return [(k,prompt(t['prompt'])) for k,t in tasks.items()]
    if suite=='AIME':
        for p in [DATA/'aime2026.jsonl', DATA/'aime_key.jsonl']:
            assert sha(p.read_bytes())==LOCK[p]
        return [(r['problem_id'],tokens(r['statement']+'\nGive your final integer answer in '+chr(92)+'boxed{}.'))
                for r in lines(DATA/'aime2026.jsonl')]
    if suite=='HumanEval':
        return inputs('human')
    return sorted([(k,tokens(v['prompt'])) for k,v in inventory().items() if v['suite']==suite],key=lambda r:len(r[1]))


def infer(m,arm,suite):
    from run_eval import generate, mx
    rows=items(suite)
    save_fixed(OUT/(suite+'-inputs.json'),dict(cap=CAP[suite],thinking=suite not in ('MBPP','HumanEval'),
        prompt_tokens={k:digest(ids) for k,ids in rows},serial=True,greedy=True,seed=SEED))
    path=RAW/(arm+'-'+suite+'.jsonl')
    previous=lines(path) if path.exists() else []
    assert [r['id'] for r in previous]==[k for k,_ in rows[:len(previous)]]
    mx.random.seed(SEED)
    mx.reset_peak_memory()
    with path.open('a',buffering=1) as f:
        for i,(k,ids) in enumerate(rows[len(previous):],len(previous)+1):
            start=time.monotonic()
            r,=generate(m,[(k,ids)],CAP[suite],1)
            mx.synchronize()
            r.update(seconds=time.monotonic()-start,peak_bytes=mx.get_peak_memory(),prompt_sha256=digest(ids))
            assert r['finish'] in ('stop','length')
            r['answer']=final_answer(r['answer'],r['finish'])
            f.write(json.dumps(r)+'\n')
            if i==1 or i%10==0 or i==len(rows) or suite=='AIME':
                print(now(),arm,suite,i,'/',len(rows),flush=True)
    return path


def score(path,arm,suite):
    records=lines(path)
    inputs=load(OUT/(suite+'-inputs.json'))['prompt_tokens']
    assert [r['id'] for r in records]==list(inputs)
    assert all(r['prompt_sha256']==inputs[r['id']] for r in records)
    if suite=='MBPP':
        tasks=load(PRE/'problems.json')
        assert len(tasks)==len(records)==257
        grades={r['id']:check_code(tasks[r['id']],extract(r['answer']))=='pass' if r['answer'] else False for r in records}
    elif suite=='AIME':
        key=lines(DATA/'aime_key.jsonl')
        assert len(key)==len(records)==30
        grades={r['id']:score_math(r)[0]==a['answer'] for r,a in zip(records,key)}
    elif suite=='HumanEval':
        from grade_human import check, SOURCE
        import gzip
        with gzip.open(SOURCE,'rt') as f:
            tasks={t['task_id']:t for t in map(json.loads,f)}
        grades={r['id']:check(tasks[r['id']],extract(r['answer']))=='pass' if r['answer'] else False for r in records}
    else:
        from score_gate import refs, grade
        lib,examples=refs()[suite]
        tasks=inventory()
        grades={}
        for r in records:
            k=r['id']
            meta=tasks[k]
            res=grade(lib,examples[meta['index']],r['answer'],int(meta['hash'][:8],16))
            grades[k]={key:res[key] for key in ('prompt_strict','prompt_loose')}
    elapsed=sum(r['seconds'] for r in records)
    n=sum(r['tokens'] for r in records)
    data=dict(grades=grades,sha256=sha(path.read_bytes()),n=len(records),seconds=elapsed,tokens=n,tok_s=n/elapsed,
              peak_GB=max(r['peak_bytes'] for r in records)/1e9,capped=sum(r['finish']=='length' for r in records),
              empty_stops=sum(r['finish']=='stop' and not r['answer'] for r in records))
    if suite in ('MBPP','HumanEval','AIME'):
        data['passed']=sum(grades.values())
    write(OUT/(arm+'-'+suite+'.json'),data)
    print(arm,suite,{k:v for k,v in data.items() if k!='grades'},flush=True)


def baseline():
    from run_eval import load as model
    OUT.mkdir(parents=True,exist_ok=True)
    RAW.mkdir(parents=True,exist_ok=True)
    reuse()
    m=model('it')
    for suite in ('MBPP','AIME'):
        path=infer(m,'B0',suite)
        score(path,'B0',suite)
    print('Step A complete',now(),flush=True)


if __name__=='__main__':
    assert __debug__
    with (PRE.parent/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        baseline()
