"""Run the pinned reference graders on completed files. No question or answer text exported."""
import csv, json, math, os, random, re, sys, copy
from pathlib import Path
from gate_data import DATA, PROJECT, EXT, REPORT, FILES, PRIMARY, ROOT, CAP, BATCH, inventory, sha
from score_eval import paired

def final_answer(answer, finish):
    if finish!='stop':
        return ''
    # The Gemma template doesn't prefill the thought channel. Only consume complete channels.
    cleaned=re.sub(r'<\|channel>.*?<channel\|>', '',answer,flags=re.S)
    if '<|channel>' in cleaned or '<channel|>' in cleaned:
        return ''
    return cleaned.strip()

def refs():
    os.environ['NLTK_DATA']=str(PROJECT/'data/nltk_data')
    sys.path[:0]=[str(EXT),str(EXT/'deps'),str(EXT/'IFBench')]
    from instruction_following_eval import evaluation_lib as google
    import evaluation_lib as allen
    from langdetect import DetectorFactory
    DetectorFactory.seed=0
    return {s:(lib,lib.read_prompt_list(FILES[s][0])) for s,lib in [('IFBench',allen),('IFEval',google)]}

def grade(lib,ref,final,seed):
    random.seed(seed)
    ref=copy.deepcopy(ref)
    d={'instructions':len(ref.instruction_id_list)}
    for method in ('strict','loose'):
        result=getattr(lib,'test_instruction_following_'+method)(ref,{ref.prompt:final})
        d['prompt_'+method]=int(result.follow_all_instructions)
        d['instruction_'+method]=sum(map(int,result.follow_instruction_list))
        assert len(result.follow_instruction_list)==d['instructions']
        assert d['prompt_'+method]==int(d['instruction_'+method]==d['instructions'])
    return d

def checked_file(name,suite,items,libraries):
    src=DATA/f'{name}-{suite}.jsonl'
    lib,examples=libraries[suite]
    raw=list(map(json.loads,src.read_text().splitlines()))
    assert len(raw)==len(items) and {r['id'] for r in raw}==items.keys()
    assert len({r['signature'] for r in raw})==1
    per_item={}
    for r in raw:
        k=r['id']
        meta=items[k]
        ref=examples[meta['index']]
        assert meta['suite']==suite and ref.prompt==meta['prompt']
        assert r['arm']==name and meta['hash']==r['prompt_sha256']
        assert r['finish'] in ('stop','length') and 0<=r['tokens']<=CAP
        assert (r['tokens']==CAP)==(r['finish']=='length')
        final=final_answer(r['answer'],r['finish'])
        metrics=grade(lib,ref,final,int(meta['hash'][:8],16))
        per_item[k]=dict(**metrics,input=r['prompt_tokens'],output=r['tokens'],
            capped=int(r['finish']=='length'),empty=int(not final),thought=int('<|channel>' in r['answer']))
    return per_item

def aggregate(rows):
    n=len(rows)
    total={field:sum(row[field] for row in rows.values()) for field in next(iter(rows.values()))}
    return dict(count=n,totals=total,percentages={f:100*v/(total['instructions'] if f.startswith('instruction_') else n)
            for f,v in total.items() if f.startswith(('instruction_','prompt_'))})

def compare(a,b,field):
    assert a.keys()==b.keys()
    for k in a:
        assert a[k]['instructions']==b[k]['instructions'] and a[k]['input']==b[k]['input']
    return paired({k:r[field] for k,r in a.items()},{k:r[field] for k,r in b.items()})

def qualifies(pair,n):
    return 10*pair['net']>=n and pair['exact_two_sided_p']<0.01

def discovery(tasks,baseline,donor,field):
    order=sorted([k for k in tasks if tasks[k]['split']=='discovery'],
        key=lambda k:sha('mz3-v1|'+tasks[k]['prompt']))
    good=[k for k in order if donor[k][field] and not baseline[k][field]]
    lost=[k for k in order if baseline[k][field] and not donor[k][field]]
    stable=[k for k in order if baseline[k][field] and donor[k][field]][:len(good)]
    return {'gain':good,'loss':lost,'stable':stable}

def score_suite(suite,items,libraries):
    summary=dict(primary=PRIMARY[suite],models={},sources={})
    table={}
    for name in ['it','bolt']:
        data=checked_file(name,suite,items,libraries)
        summary['models'][name]=aggregate(data)
        summary['sources'][name]=sha((DATA/f'{name}-{suite}.jsonl').read_bytes())
        table[name]=data
    summary['pairs']={metric:compare(table['it'],table['bolt'],metric) for metric in ['prompt_strict','prompt_loose']}
    delta=summary['pairs'][PRIMARY[suite]]
    summary['passed']=qualifies(delta,len(items))
    summary['n']=len(items)
    print(suite,PRIMARY[suite],{arm:out['totals'][PRIMARY[suite]] for arm,out in summary['models'].items()},delta,summary['passed'],flush=True)
    return table,summary

def main():
    tasks=inventory()
    libs=refs()
    split=json.loads((REPORT/'split.json').read_text())
    assert split=={k:{a:v for a,v in row.items() if a!='prompt'} for k,row in tasks.items()}
    summary={'split_sha256':sha((REPORT/'split.json').read_bytes()),'protocol_sha256':sha((ROOT/'protocols/phase3.md').read_bytes()),
        'cap':CAP,'batch':BATCH,'suites':{},'selected':None}
    table={}
    for suite in FILES:
        items={k:r for k,r in tasks.items() if r['suite']==suite}
        table[suite],result=score_suite(suite,items,libs)
        summary['suites'][suite]=result
        if result['passed'] and summary['selected'] is None:
            summary['selected']=suite
            groups=discovery(items,table[suite]['it'],table[suite]['bolt'],PRIMARY[suite])
            summary['screen_counts']={k:len(v) for k,v in groups.items()}
            (DATA/'discovery.json').write_text(json.dumps(groups,indent=2)+'\n')
    for suite in FILES:
        with (REPORT/f'{suite}.csv').open('w',newline='') as f:
            rows=[dict(id=k,split=t['split'],**{arm+'_'+metric:v for arm,data in table[suite].items()
                for metric,v in data[k].items()}) for k,t in tasks.items() if t['suite']==suite]
            writer=csv.DictWriter(f,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    (REPORT/'gate.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('Selected',summary['selected'],flush=True)

if __name__=='__main__':
    main()
