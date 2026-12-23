"""Offline reconciliation and paired scoring. Emit no questions, keys or answer text."""
import argparse, collections, csv, gzip, hashlib, json, math, re
from pathlib import Path
from grade_human import DATA, SOURCE, extract

ROOT=DATA.parents[1]
REPORT=ROOT/'reports'/'phase2'
GP=ROOT.parent/'wsp_scaling/data_v4/gpqa_diamond_final_pool.json'
VERSIONS=['it','middle','early','bolt']
LOCK={
    SOURCE:'b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef',
    DATA/'aime2026.jsonl':'26ff9483c7d5ff81ce0299a3f5c763c06eb182774a08ad1241ed6af3259dae0b',
    DATA/'aime_key.jsonl':'52822957957a3f577d1e9706c36a66a8108a3f99b6aff424cfb72dff0094a9ee',
    GP:'25e054d0b82dda4c0b9aedf041b4cd9871ccbbbe20052666822c79c82788b6b8',
}

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def lines(file):
    return list(map(json.loads,file.read_text().splitlines()))

def score_math(row):
    if row['finish']!='stop':
        return None,'truncated'
    text=row['answer'].strip()
    if r'\boxed' in text:
        last=text.rsplit(r'\boxed',1)[1]
        m=re.match(r'\s*\{\s*([0-9]{1,3})\s*\}',last)
        if m:
            return int(m[1]),'boxed'
    # Only a terminal integer in a final equation, explicit answer, or standalone line.
    # No arbitrary search for the gold anywhere in the solution.
    end=re.sub(r'(?:\s|[.$*!]|\\\]|\\\))+$','',text.splitlines()[-1] if text else '').strip()
    end=re.sub(r'\s*\\pmod\s*\{1000\}$','',end)
    m=re.search(r'(?:^|=|\\equiv|\bis\b|(?:answer|result|total|sum|remainder)(?:\s+is)?\s*:?)[\s$*]*(\d{1,3})$',end,re.I)
    return (int(m[1]),'terminal') if m else (None,'unparsed')

def keys():
    for f,h in LOCK.items():
        assert sha(f.read_bytes())==h,f
    gp=json.loads(GP.read_text())
    with (GP.parent/'GPQA/gpqa_diamond.csv').open() as f:
        raw=list(csv.DictReader(f))
    assert len(raw)==len(gp)==198 and len({r['id'] for r in gp})==198
    for p,r in zip(raw,gp):
        assert p['Question'].strip()==r['question']
        assert p['Correct Answer'].strip()==r['options']['ABCD'.index(r['answer_letter'])]
        assert sorted(r['options'])==sorted(p[k].strip() for k in
             ['Correct Answer','Incorrect Answer 1','Incorrect Answer 2','Incorrect Answer 3'])
    questions,answers=lines(DATA/'aime2026.jsonl'),lines(DATA/'aime_key.jsonl')
    assert len(questions)==len(answers)==30
    math_key={}
    for i,(q,a) in enumerate(zip(questions,answers)):
        assert q['problem_id']==f"AIME2026-{'I' if i<15 else 'II'}-{i%15+1:02}"
        assert a['id']==i+1 and 0<=a['answer']<=999
        assert q['statement']==a['problem'] or i in (9,12)
        math_key[q['problem_id']]=a['answer']
    with gzip.open(SOURCE,'rt') as f:
        problems=list(map(json.loads,f))
    h_ids={r['task_id'] for r in problems}
    assert h_ids=={f'HumanEval/{i}' for i in range(164)}
    reference=json.loads((DATA/'reference-graded.json').read_text())
    assert set(reference)==h_ids
    for r in problems:
        c=reference[r['task_id']]
        assert c['status']=='pass' and c['code_sha256']==sha((r['prompt']+r['canonical_solution']).encode())
    gpkey={str(i):r['answer_letter'] for i,r in enumerate(gp)}
    return {'gpqa':gpkey,'human':dict.fromkeys(h_ids),'individual':gpkey,
        'aime':math_key,'continued':math_key}

def read_rows(model,suite,key):
    rows=lines(DATA/f'{model}-{suite}.jsonl')
    assert len(rows)==len(key) and {r['id'] for r in rows}==set(key)
    assert len({r['prompts_sha256'] for r in rows})==1
    return {r['id']:r for r in rows}

def score(model,suite,key,rows):
    passed={}
    extra={}
    if suite=='human':
        grades=json.loads((DATA/f'{model}-graded.json').read_text())
        assert set(grades)==set(rows)
    for k,r in rows.items():
        if suite in ('gpqa','individual'):
            assert len(r['scores'])==4 and all(math.isfinite(x) for x in r['scores'])
            assert r['answer']=='ABCD'[r['scores'].index(max(r['scores']))]
            correct=r['answer']==key[k]
            detail=r['answer']
        elif suite=='human':
            assert grades[k]['code_sha256']==sha(extract(r['answer']).encode())
            detail=grades[k]['status']
            correct=detail=='pass'
        else:
            answer,detail=score_math(r)
            correct=answer==key[k]
        if suite not in ('gpqa','individual'):
            cap={'human':512,'aime':1024,'continued':3072}[suite]
            assert r['finish'] in ('stop','length') and 0<=r['tokens']<=cap
            assert (r['tokens']==cap)==(r['finish']=='length')
        passed[k]=correct
        extra[k]=detail
    return passed,extra

def paired(a,b):
    assert a.keys()==b.keys()
    wins=sum(b[k] and not a[k] for k in a)
    losses=sum(a[k] and not b[k] for k in a)
    n=wins+losses
    p=min(1.,2*sum(math.comb(n,j) for j in range(min(wins,losses)+1))/2**n)
    return dict(wins=wins,losses=losses,net=wins-losses,delta_pp=100*(wins-losses)/len(a),
        exact_two_sided_p=p)

def main(extended):
    gold=keys()
    result={'inputs':{f.name:h for f,h in LOCK.items()},'scores':{},'pairs':{},'checks':{}}
    table=[]
    for suite,key in gold.items():
        if not extended and suite in ('individual','continued'): continue
        scores=result['scores'][suite]={}
        comparisons=result['pairs'][suite]={}
        aln={}
        for name in VERSIONS:
            rows=read_rows(name,suite,key)
            mapping={k:(v['prompts_sha256'],v['prompt_tokens']) for k,v in rows.items()}
            if name=='it': original=mapping
            assert mapping==original
            if suite=='individual':
                batch=read_rows(name,'gpqa',key)
                assert all((r['prompts_sha256'],r['prompt_tokens'])==mapping[k] for k,r in batch.items())
                prior,_=score(name,'gpqa',key,batch)
                now,_=score(name,suite,key,rows)
                result['checks'][name]=dict(changed_choices=sum(batch[k]['answer']!=r['answer'] for k,r in rows.items()),
                    individual_vs_batch=paired(prior,now))
            if suite=='continued':
                prefix=read_rows(name,'aime',key)
                for k,r in rows.items():
                    prior=prefix[k]
                    assert r['prompts_sha256']==prior['prompts_sha256']
                    if prior['finish']=='stop': assert r==prior
                    else:
                        assert r['answer'].startswith(prior['answer'])
                        assert r['tokens']>=1024 and r['prefix_tokens']>0
                check=json.loads((DATA/f'{name}-singles.json').read_text())
                assert len({r['id'] for r in check})==len(check)==12
                result['checks'][name].update(matches=sum(r['same'] for r in check),count=len(check),
                    max_logit_difference=max(r['max_error'] for r in check),
                    retokenized_length_changes=sum(r.get('prefix_tokens',1024)!=1024 for r in rows.values()))
            passed,info=score(name,suite,key,rows)
            aln[name]=passed
            hits=sum(passed.values())
            scores[name]=dict(correct=hits,n=len(rows),percent=100*hits/len(rows),
                details=dict(collections.Counter(info.values())),
                capped=sum(r.get('finish')=='length' for r in rows.values()),
                output_tokens=sum(r['tokens'] for r in rows.values()),
                prompt_sha256=next(iter(rows.values()))['prompts_sha256'],
                responses_sha256=sha((DATA/f'{name}-{suite}.jsonl').read_bytes()))
            print(suite,name,hits,'/',len(rows),'caps',scores[name]['capped'],scores[name]['details'])
            if name!='it':
                comparisons[name+'_vs_it']=paired(aln['it'],passed)
        comparisons['middle_vs_early']=paired(aln['early'],aln['middle'])
        for k in sorted(key):
            table.append([suite,k]+[int(aln[name][k]) for name in VERSIONS])
    REPORT.mkdir(exist_ok=True,parents=True)
    tag='final' if extended else 'initial'
    (REPORT/f'{tag}.json').write_text(json.dumps(result,indent=2)+'\n')
    with (REPORT/f'{tag}_paired.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['suite','item']+VERSIONS)
        writer.writerows(table)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--extended',action='store_true')
    main(parser.parse_args().extended)
