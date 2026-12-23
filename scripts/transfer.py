"""Conditional inference-only study. The gate must pass before any model loads."""
import argparse, csv, json, os, subprocess, sys
from pathlib import Path

from gate_data import DATA,REPORT,ROOT,PRIMARY,PROJECT,inventory,sha
from transfer_plan import COARSE,targets,selection

def evaluate_scores(name,suite,records):
    # Keep the grading environment separate from the MLX Python runtime.
    env=os.environ.copy()
    env.pop('PYTHONPATH',None)
    proc=subprocess.run([str(PROJECT/'.venv/bin/python'),'-B',str(Path(__file__).resolve()),
        '--grade',name,suite],input=json.dumps(list(records)),text=True,check=True,env=env)
    return json.loads((DATA/f'{name}-{suite}.scores.json').read_text())

def grade(name,suite):
    from score_gate import checked_file,refs
    items=inventory()
    rows={k:items[k] for k in json.loads(sys.stdin.read())}
    table=checked_file(name,suite,rows,refs())
    (DATA/f'{name}-{suite}.scores.json').write_text(json.dumps(table))

def rows_for_baseline(suite):
    with (REPORT/f'{suite}.csv').open() as f:
        return {r['id']:{k[3:]:int(v) for k,v in r.items() if k.startswith('it_')} for r in csv.DictReader(f)}

def study():
    gate=json.loads((REPORT/'gate.json').read_text())
    assert gate['protocol_sha256']==sha((ROOT/'protocols/phase3.md').read_bytes())
    suite=gate['selected']
    if not suite:
        print('Gate closed. No weight interventions.')
        return
    assert gate['suites'][suite]['passed']
    from score_gate import compare,aggregate
    from transfer_model import build
    from run_gate import run_batch,mx
    field=PRIMARY[suite]
    tasks={k:r for k,r in inventory().items() if r['suite']==suite}
    baseline=rows_for_baseline(suite)
    groups=json.loads((DATA/'discovery.json').read_text())
    ids=[k for values in groups.values() for k in values]
    assert ids and len(ids)==len(set(ids)) and all(tasks[k]['split']=='discovery' for k in ids)
    screen={k:r for k,r in tasks.items() if k in ids}
    ref={k:baseline[k] for k in screen}
    output=dict(suite=suite,primary=field,groups=gate['screen_counts'],interventions={},selected=None)
    def save():
        (REPORT/'transfers.json').write_text(json.dumps(output,indent=2)+'\n')

    def test(label,kind,indices,items):
        if not (DATA/f'{label}-{suite}.jsonl').exists() or len((DATA/f'{label}-{suite}.jsonl').read_text().splitlines())<len(items):
            m=build(kind,indices)
            run_batch(m,label,suite,items)
            del m
            mx.clear_cache()
        return evaluate_scores(label,suite,items)

    def screen_one(kind,layers=None):
        if layers is None:
            layers=sorted({i for i,n,s in targets(kind)}) if kind!='rebatched' else []
            label='screen-'+kind
        else:
            label='screen-'+kind+'-'+'-'.join(map(str,layers))
        scores=test(label,kind,layers,screen)
        stats=compare(ref,scores,field)
        output['interventions'][label]=dict(kind=kind,layers=layers,stats=stats,
            correct={g:sum(scores[k][field] for k in group) for g,group in groups.items()})
        save()
        print(label,stats,flush=True)
        return label,stats

    _,control=screen_one('rebatched')
    controls=[{'net':0},control]
    candidates=dict(screen_one(kind) for kind in COARSE)
    best=selection(controls,{k:v for k,v in candidates.items() if not k.startswith('screen-rank')})
    while best:
        plan=output['interventions'][best]
        layers=plan['layers']
        if len(layers)==1: break
        mid=len(layers)//2
        children=dict(screen_one(plan['kind'],subset) for subset in [layers[:mid],layers[mid:]])
        child=selection(controls,children)
        if child is None or children[child]['net']<candidates[best]['net']: break
        candidates={k:v for k,v in candidates.items() if k!=best}
        candidates[child]=children[child]
        best=child
    winner=selection(controls,candidates)
    output['selected']=winner
    save()
    if not winner:
        print('No positive edit beyond both controls.',flush=True)
        return
    plan=output['interventions'][winner]
    screened=json.loads((DATA/f'{winner}-{suite}.scores.json').read_text())
    remaining={k:r for k,r in tasks.items() if k not in screened}
    rest=test('confirm-'+winner,plan['kind'],plan['layers'],remaining)
    all_rows={**screened,**rest}
    assert set(all_rows)==set(tasks)
    output['evaluation']={}
    for split in ['confirmation','discovery','all']:
        keys=[k for k in tasks if split=='all' or tasks[k]['split']==split]
        a,b=[{k:t[k] for k in keys} for t in [baseline,all_rows]]
        output['evaluation'][split]=dict(baseline=aggregate(a),variant=aggregate(b),paired=compare(a,b,field))
    with (REPORT/'winner.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','split','it',winner])
        for k,r in tasks.items(): w.writerow([k,r['split'],baseline[k][field],all_rows[k][field]])
    save()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--grade',nargs=2)
    args=ap.parse_args()
    if args.grade: grade(*args.grade)
    else: study()
