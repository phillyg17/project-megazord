"""Check the locked IFBench selection on IFEval and the Phase 2 HumanEval setup."""
import csv, json, time
from pathlib import Path
from gate_data import REPORT, ROOT, inventory, sha, DATA
from transfer_plan import targets

def selected():
    record=json.loads((REPORT/'transfers.json').read_text())
    assert record['suite']=='IFBench' and record['selected']
    return record['interventions'][record['selected']]

def selected_model():
    from transfer_model import build
    plan=selected()
    return build(plan['kind'],plan['layers'])

def generate_guard():
    from run_eval import DATA as H, inputs, generate, caps
    from run_gate import run_batch
    m=selected_model()
    spec=selected()
    source=json.loads((ROOT/'checkpoints.json').read_text())
    names=[n for _,n,_ in targets(spec['kind'],spec['layers'])]
    with (ROOT/'reports/phase1/tensors.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['tensor'] in names]
    assert len(names)==len(rows) and spec['kind']=='middle'
    manifest=dict(parent=source['it']['revision'],donor=source['bolt']['revision'],
        kind=spec['kind'],layers=spec['layers'],tensors=names,dtype='BF16',
        replaced=sum(int(r['n']) for r in rows),different=sum(int(r['n_changed']) for r in rows))
    (REPORT/'selected.json').write_text(json.dumps(manifest,indent=2)+'\n')
    code=inputs('human')
    sig=sha(json.dumps(code))
    previous=list(map(json.loads,(H/'it-human.jsonl').read_text().splitlines()))
    assert len(previous)==164 and all(r['prompts_sha256']==sig for r in previous)
    output=H/'mz3-human.jsonl'
    entries=list(map(json.loads,output.read_text().splitlines())) if output.exists() else []
    done={r['id'] for r in entries}
    assert len(done)==len(entries) and all(r['prompts_sha256']==sig for r in entries)
    pending=[r for r in code if r[0] not in done]
    if pending:
        start=time.monotonic()
        with output.open('a',buffering=1) as f:
            for r in generate(m,pending,caps['human'],48):
                assert r['id'] not in done
                done.add(r['id'])
                f.write(json.dumps(dict(r,prompts_sha256=sig,elapsed_s=time.monotonic()-start))+'\n')
                if len(done)%40==0 or len(done)==164:print('HumanEval',len(done),flush=True)
    assert len(done)==164
    run_batch(m,'mz3','IFEval',{k:r for k,r in inventory().items() if r['suite']=='IFEval'})

def grade_guards():
    from score_gate import refs,checked_file,compare,aggregate
    from score_eval import keys,read_rows,score,paired
    from transfer import rows_for_baseline
    tasks={k:r for k,r in inventory().items() if r['suite']=='IFEval'}
    base=rows_for_baseline('IFEval')
    test=checked_file('mz3','IFEval',tasks,refs())
    result={'IFEval':dict(it=aggregate(base),mz3=aggregate(test),paired=compare(base,test,'prompt_strict'))}
    gold=keys()['human']
    comparison={}
    code={}
    for name in ('it','mz3'):
        r=read_rows(name,'human',gold)
        code[name]=r
        comparison[name],_=score(name,'human',gold,r)
    assert all(code['it'][k]['prompts_sha256']==code['mz3'][k]['prompts_sha256'] for k in gold)
    result['HumanEval']=dict(n=164,it=sum(comparison['it'].values()),mz3=sum(comparison['mz3'].values()),
        caps={m:sum(r['finish']=='length' for r in code[m].values()) for m in code},
        paired=paired(comparison['it'],comparison['mz3']))
    with (REPORT/'checks.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['suite','id','it','mz3'])
        for k in tasks:w.writerow(['IFEval',k,base[k]['prompt_strict'],test[k]['prompt_strict']])
        for k in sorted(gold):w.writerow(['HumanEval',k,int(comparison['it'][k]),int(comparison['mz3'][k])])
    (REPORT/'checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)

if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--score']:grade_guards()
    else:generate_guard()
