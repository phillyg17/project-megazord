"""Recompute counts and paired comparisons from report tables. No evaluation libraries or weights."""
import csv,json,math
from gate_data import REPORT,ROOT,sha
from score_eval import paired

def read(name):
    return json.loads((REPORT/(name+'.json')).read_text())

def table(name,n):
    with (REPORT/(name+'.csv')).open() as f: rows=list(csv.DictReader(f))
    assert len(rows)==len({r['id'] for r in rows})==n
    return {r['id']:r for r in rows}

def col(rows,key):
    return {k:int(r[key]) for k,r in rows.items()}

def verify_pair(a,b,result):
    assert set(a.values())<={0,1} and set(b.values())<={0,1}
    assert paired(a,b)==result
    assert sum(b.values())-sum(a.values())==result['net']

def main():
    gate=read('gate')
    assert gate['split_sha256']==sha((REPORT/'split.json').read_bytes())
    assert gate['protocol_sha256']==sha((ROOT/'protocols/phase3.md').read_bytes())
    split=read('split')
    for suite,n in [('IFBench',300),('IFEval',541)]:
        rows=table(suite,n)
        assert all(split[k]['split']==r['split'] for k,r in rows.items())
        assert sum(r['split']=='confirmation' for r in rows.values())==n//3
        obj=gate['suites'][suite]
        assert obj['n']==n
        for m in ['it','bolt']:
            for f,t in obj['models'][m]['totals'].items():
                assert sum(col(rows,m+'_'+f).values())==t
        for f,stats in obj['pairs'].items():
            verify_pair(col(rows,'it_'+f),col(rows,'bolt_'+f),stats)
        p=obj['pairs'][obj['primary']]
        assert obj['passed']==(10*p['net']>=n and p['exact_two_sided_p']<0.01)
    assert gate['selected']=='IFBench'
    initial=table('IFBench',300)
    exp=read('transfers')
    config=read('selected')
    plan=exp['interventions'][exp['selected']]
    assert config['kind']==plan['kind'] and config['layers']==plan['layers']==list(range(14,28))
    lock=json.loads((ROOT/'checkpoints.json').read_text())
    assert config['parent']==lock['it']['revision'] and config['donor']==lock['bolt']['revision']
    with (ROOT/'reports/phase1/tensors.csv').open() as f:
        tensors=[r for r in csv.DictReader(f) if r['layer'] and int(r['layer']) in config['layers'] and r['group']!='unused_kv']
    assert [r['tensor'] for r in tensors]==config['tensors']
    assert sum(int(r['n']) for r in tensors)==config['replaced']
    assert sum(int(r['n_changed']) for r in tensors)==config['different']
    assert exp['groups']==gate['screen_counts']
    for r in exp['interventions'].values():
        assert r['correct']['gain']==r['stats']['wins']
        assert r['stats']['net']==sum(r['correct'].values())-exp['groups']['loss']-exp['groups']['stable']
    winner=table('winner',300)
    matched=table('matched_batches',300)
    assert col(winner,'it')==col(initial,'it_prompt_loose')
    assert col(winner,exp['selected'])==col(matched,'transfer')
    for k in winner:
        assert initial[k]['split']==winner[k]['split']==matched[k]['split']
    for rows,summary,label,left,right in [(winner,exp['evaluation'],exp['selected'],'baseline','variant'),
            (matched,read('matched_batches'),'transfer','it','transfer')]:
        for part,stats in summary.items():
            subset={k:r for k,r in rows.items() if part=='all' or r['split']==part}
            a,b=col(subset,'it'),col(subset,label)
            verify_pair(a,b,stats['paired'])
            assert sum(a.values())==stats[left]['totals']['prompt_loose']
            assert sum(b.values())==stats[right]['totals']['prompt_loose']
    checks=read('checks')
    rows=table('checks',705)
    for name,n in [('IFEval',541),('HumanEval',164)]:
        sub={k:r for k,r in rows.items() if r['suite']==name}
        assert len(sub)==n
        a,b=col(sub,'it'),col(sub,'mz3')
        verify_pair(a,b,checks[name]['paired'])
        if name=='IFEval':
            assert a==col(table('IFEval',541),'it_prompt_strict')
            assert sum(b.values())==checks[name]['mz3']['totals']['prompt_strict']
        else:
            assert sum(a.values())==checks[name]['it'] and sum(b.values())==checks[name]['mz3']
    print('Verified gate, split, 226 tensors, all IFBench pairs, batch control and 705 downstream comparisons.')

if __name__=='__main__':main()
