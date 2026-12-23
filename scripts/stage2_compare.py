"""Group-based selection, single-attempt evaluation, and paired Stage 2 decisions."""
import json, itertools, math, random, re, sys, time
from phase4_queue import load, write, now
from stage2_eval import RAW, OUT, CAP, SEED, infer, score
from stage1_data import RAW as TRAIN, checksum
from stage1_repair import TOOLS, rollout
from stage1_generate import CODE_INSTRUCTION, DEV
from stage2_train import trained, ARMS, POLICY
from qualify_phase4 import check_code, save_fixed, digest
from score_gate import final_answer
from grade_human import extract

ALL=('B0',*ARMS)


def coding(arm,group):
    from mlx_lm.tool_parsers.gemma4 import parse_tool_call
    from run_eval import template,encode,generate,mx
    if group=='dev':
        ids=load(TRAIN/'dev.json')['ids']
        pool={t['id']:t for t in load(TRAIN/'pool.json') if t['split']=='dev'}
        cases=[pool[k] for k in ids]
    else:
        assert (OUT/'selection.json').exists() and group=='repo'
        cases=load(TRAIN/'held.json')
    model=trained(arm)
    mx.random.seed(SEED)
    path=RAW/(arm+'-'+group+'.jsonl')
    rows=list(map(json.loads,path.read_text().splitlines())) if path.exists() else []
    assert [r['id'] for r in rows]==[t['id'] for t in cases[:len(rows)]]
    with path.open('a',buffering=1) as f:
        for t in cases[len(rows):]:
            k=t['id']
            stats=dict(id=k,kind=t['kind'],tokens=0,seconds=0,turns=0,passed=False)
            def complete(messages,tools):
                text=template.render(messages=messages,tools=tools,bos_token='<bos>',enable_thinking=False,
                                     conversational_mode=False,add_generation_prompt=True)
                ids=encode(text)
                before=time.monotonic()
                item,=generate(model,[(k,ids)],1024,1)
                mx.synchronize()
                stats['seconds']+=time.monotonic()-before
                stats['tokens']+=item['tokens']
                stats['turns']+=1
                return final_answer(item['answer'],item['finish'])
            if t['kind']=='single':
                text=complete([dict(role='user',content=CODE_INSTRUCTION+t['prompt'])],[])
                stats.update(passed=bool(text) and check_code(t,extract(text))=='pass',answer=text)
            else:
                def respond(msgs):
                    out=complete(msgs,TOOLS)
                    match=re.fullmatch(r'<\|tool_call>(.*?)<tool_call\|>',out,re.S)
                    if not match:
                        return None
                    try:
                        fn=parse_tool_call(match[1])
                        if not isinstance(fn,dict) or not isinstance(fn.get('arguments'),dict) or not fn.get('name'):
                            return None
                        return fn
                    except (KeyError,TypeError,ValueError,IndexError):
                        return None
                try:
                    msgs,events=rollout(t,respond)
                except ValueError as e:
                    stats['reason']=str(e)
                else:
                    stats.update(passed=True,events=events)
            rows.append(stats)
            f.write(json.dumps(stats)+'\n')
            if len(rows)%10==0 or len(rows)==len(cases):
                print(now(),arm,group,len(rows),'/',len(cases),flush=True)
    summary=dict(grades={r['id']:r['passed'] for r in rows},raw=checksum(path),
                 latency=sum(r['seconds'] for r in rows)/max(1,sum(r['tokens'] for r in rows)))
    for kind in ('single','repair','repo'):
        subset=[r for r in rows if r['kind']==kind]
        if subset:
            summary[kind]=dict(passed=sum(r['passed'] for r in subset),total=len(subset))
    write(OUT/(arm+'-'+group+'.json'),summary)


def select():
    scores={a:load(OUT/(a+'-dev.json')) for a in ALL}
    for a,v in scores.items():
        assert all(v[k]['total']==n for k,n in DEV.items())
        assert list(v['grades'])==load(TRAIN/'dev.json')['ids']
    order=lambda a:(scores[a]['single']['passed'],scores[a]['repair']['passed'],-scores[a]['latency'],a=='A1')
    choice=max(('A1','A2'),key=order)
    save_fixed(OUT/'selection.json',dict(selected=choice,dev=scores,policy=POLICY))
    print('Selected',choice,flush=True)


def pair(a,b):
    assert a.keys()==b.keys()
    n=len(a)
    w=sum(bool(a[k]) and not b[k] for k in a)
    l=sum(bool(b[k]) and not a[k] for k in a)
    m=w+l
    p=min(1.,2*sum(math.comb(m,j) for j in range(min(w,l)+1))/(1<<m))
    rng=random.Random(SEED)
    # Percentile paired bootstrap. Resample outcome pairs, preserving ties.
    samples=sorted(100*sum(rng.choices([1,-1,0],weights=[w,l,n-m],k=n))/n for _ in range(10000))
    return dict(n=n,wins=w,losses=l,net=w-l,delta_pp=100*(w-l)/n,p=p,ci95=[samples[249],samples[9749]])


def decision():
    chosen=load(OUT/'selection.json')['selected']
    counts=dict(MBPP=257,AIME=30,HumanEval=164,IFBench=300,IFEval=541,repo=len(load(TRAIN/'held.json')))
    grades={}
    totals={a:{} for a in ALL}
    perf={}
    for a in ALL:
        for suite,n in counts.items():
            row=load(OUT/(a+'-'+suite+'.json'))
            if suite=='MBPP':
                perf[a]={k:row[k] for k in ('tok_s','peak_GB','seconds')}
            assert len(row['grades'])==n
            for mode in (('prompt_loose','prompt_strict') if suite in ('IFBench','IFEval') else (None,)):
                key=suite+('-'+mode.split('_')[1] if mode else '')
                values={k:(v[mode] if mode else v) for k,v in row['grades'].items()}
                grades.setdefault(key,{})[a]=values
                totals[a][key]=sum(values.values())
    paired={s:{a+'-vs-'+b:pair(g[a],g[b]) for b,a in itertools.combinations(ALL,2)} for s,g in grades.items()}
    for a in ALL:
        perf[a].update(latency_ratio=perf['B0']['tok_s']/perf[a]['tok_s'],memory_ratio=perf[a]['peak_GB']/perf['B0']['peak_GB'])
    def eligible(a):
        m=paired['MBPP'][a+'-vs-B0']
        return (m['net']>=8 and m['p']<.05 and
                all(totals['B0'][s]-totals[a][s]<=limit for s,limit in
                    [('IFBench-loose',6),('IFEval-loose',8),('AIME',1)]) and
                perf[a]['latency_ratio']<=1.15 and perf[a]['memory_ratio']<=1.10)
    advantage=paired['MBPP'][chosen+'-vs-C0']
    promote=eligible(chosen) and advantage['net']>=6 and advantage['p']<.05
    keep=chosen if promote else ('C0' if eligible('C0') else 'B0')
    result=dict(selected=chosen,adopt=keep,proceed_to_12B_validation=promote,totals=totals,resources=perf,
                paired=paired,policy=POLICY,limitation='B0 IFBench, IFEval and HumanEval reused from batched runs.')
    write(OUT/'decision.json',result)
    table=['# Stage 2 matched evaluation','',f'Grouped development selected **{chosen}**. The adoption rule retains **{keep}**.',
           '',('Advance to separate 12B validation.' if promote else 'Keep the existing architecture. Do not scale to 12B.'),
           '', '| Arm | '+' | '.join(grades)+' | MBPP tokens/s | Peak GB |',
           '|---|'+'---:|'*(len(grades)+2)]
    for a in ALL:
        table.append('| '+a+' | '+' | '.join(str(totals[a][s]) for s in grades)+
            f" | {perf[a]['tok_s']:.2f} | {perf[a]['peak_GB']:.2f} |")
    table.extend(['','B0 instruction following and HumanEval use archived batched results. The deployment guards use the override’s reuse rule. '
        'The twelve paired repairs exercise extracted functions in two modules each. They do not measure performance on entire upstream suites.',
        '', 'AutomationBench remains at the accepted B0 floor. No additional workflow skill is claimed.',
        '', '[Paired comparisons, resource ratios and exact tests](decision.json)'])
    for b in ['B0','C0']:
        p=paired['MBPP'][chosen+'-vs-'+b]
        table.append(f"\nAgainst {b}, {chosen} gained {p['wins']} problems and lost {p['losses']} (net {p['net']:+d}, exact p = {p['p']:.5g}).")
    (OUT/'results.md').write_text('\n'.join(table)+'\n')
    link=f"**[Stage 2 results](stage2/results.md)** · {chosen} was selected on development. Retain {keep}. "+(
         'Proceed to separate 12B validation.' if promote else 'Do not scale to 12B.')
    for file in ('architecture_decision.md','README.md'):
        path=OUT.parent/file
        lines=path.read_text().splitlines()
        lines[2]=link
        path.write_text('\n'.join(lines)+'\n')
    print('Decision',keep,flush=True)


if __name__=='__main__':
    action,*args=sys.argv[1:]
    if action=='coding':
        coding(*args)
    elif action=='select':
        select()
    elif action=='infer':
        a,s=args
        assert a in ARMS and (OUT/'selection.json').exists()
        infer(trained(a),a,s)
    elif action=='score':
        a,s=args
        score(RAW/(a+'-'+s+'.jsonl'),a,s)
    elif action=='decision':
        decision()
    else:
        raise ValueError(action)
