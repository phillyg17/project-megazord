"""Generate verified examples in the locked group order. Only visible targets survive."""
import contextlib, json, random, re, sys
from pathlib import Path
from urllib import request
from stage1_data import RAW, REPORT, exclusion, checksum, MARK, RISK, shingles
from phase4_queue import load, write, now
from stage1_repair import TOOLS, rollout, execute, files
from stage2_eval import SEED, MLX
from qualify_phase4 import save_fixed, check_code, digest
from grade_human import extract
from teacher_smoke import HTTP, verify_files
from score_gate import final_answer
import phase4_pilot as pilot

TARGETS={'cascade':{'single':1425,'repair':475},'muse':{'single':75,'repair':25},'it':{'anchor':500}}
DEV={'single':100,'repair':30}
LIMIT=2048
CODE_INSTRUCTION='Return a complete Python implementation including imports in one Python code block. Omit tests and explanations.\n\n'


def scan(payload,refs):
    reason=exclusion(payload,refs)
    if reason:
        raise ValueError('Overlap or reserved material: '+reason)


def sequence(messages,tools):
    from run_eval import template, tok, encode
    from mlx_lm.tool_parsers.gemma4 import parse_tool_call
    text=template.render(messages=messages,tools=tools,bos_token='<bos>',enable_thinking=False,
                         conversational_mode=False,add_generation_prompt=False)
    if '<|channel>' in text or '<think>' in text or 'reasoning_content' in text:
        raise ValueError('Unexpected thought channel')
    encoded=tok.encode(text,add_special_tokens=False)
    ids=encoded.ids
    if not 2<=len(ids)<=LIMIT:
        raise ValueError('Sequence length')
    # Only the rendered model spans contribute. Tool responses and all role headers are masked.
    spans=[]
    if tools:
        spans=list(re.finditer(r'<\|tool_call>(.*?)<tool_call\|>(?:<\|tool_response>)?',text,re.S))
        functions=[m['tool_calls'][0]['function'] for m in messages if m['role']=='assistant']
        if len(spans)!=len(functions) or len(spans)<2:
            raise ValueError('Call count mismatch')
        for match,fn in zip(spans,functions):
            try:
                parsed=parse_tool_call(match[1])
            except (ValueError,KeyError,TypeError,IndexError):
                raise ValueError('Tool parse failed')
            if parsed!=fn:
                raise ValueError('Tool round trip')
        intervals=[m.span() for m in spans]
    else:
        prefix=template.render(messages=messages[:1],tools=[],bos_token='<bos>',enable_thinking=False,
                               conversational_mode=False,add_generation_prompt=True)
        if not text.startswith(prefix) or not text.endswith('<turn|>\n'):
            raise ValueError('Unexpected text rendering')
        intervals=[(len(prefix),len(text)-1)]
    mask=[int(any(a<=i<j<=b for a,b in intervals)) for i,j in encoded.offsets]
    if not sum(mask) or mask[0]:
        raise ValueError('Missing labels')
    for a,b in intervals:
        picked=[x for x,(i,j) in zip(ids,encoded.offsets) if a<=i<j<=b]
        if tok.decode(picked,skip_special_tokens=False)!=text[a:b]:
            raise ValueError('Label boundary mismatch')
    return dict(tokens=ids,mask=mask)


def ask(url,teacher,messages,tools=False):
    body=dict(model='default_model',temperature=0.0,max_tokens=1536,messages=messages)
    if tools:
        body['tools']=TOOLS
    if teacher=='muse':
        body['chat_template_kwargs']={'reasoning_effort':'high'}
    req=request.Request(url+'/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
    with HTTP.open(req,timeout=540) as r:
        choice=json.load(r)['choices'][0]
    if choice.get('finish_reason')=='length':
        raise ValueError('Teacher length limit')
    msg=choice['message']
    if not tools:
        return msg.get('content') or ''
    calls=msg.get('tool_calls') or []
    if len(calls)!=1:
        raise ValueError('Expected one action')
    fn=calls[0]['function']
    args=fn.get('arguments')
    if isinstance(args,str):
        args=json.loads(args)
    if not isinstance(args,dict) or not isinstance(fn.get('name'),str):
        raise ValueError('Malformed action')
    return dict(name=fn['name'],arguments=args)


def student(model,prompt):
    from run_eval import prompt as render,generate
    r,=generate(model,[('anchor',render(prompt))],384,1)
    return final_answer(r['answer'],r['finish'])


def example(t,teacher,handle,refs):
    kind=t['kind']
    events=[]
    if kind=='repair':
        messages,events=rollout(t,lambda msgs:ask(handle,teacher,msgs,True))
        scan([m['content'] for m in messages if m.get('content')]+
             [json.dumps(e['function'],sort_keys=True) for e in events],refs)
        seq=sequence(messages,TOOLS)
    else:
        user=(CODE_INSTRUCTION if kind=='single' else '')+t['prompt']
        messages=[dict(role='user',content=user)]
        if kind=='anchor':
            answer=student(handle,user)
        else:
            code=extract(ask(handle,teacher,messages)).strip()
            scan([user,code],refs)
            if not code or check_code(t,code)!='pass':
                raise ValueError('Failed unit tests')
            answer=chr(96)*3+'python\n'+code+'\n'+chr(96)*3
        if not answer.strip() or re.search(r'</?(think|analysis|reasoning)>',answer,re.I):
            raise ValueError('No complete answer')
        scan([user,answer],refs)
        messages.append(dict(role='assistant',content=answer))
        seq=sequence(messages,[])
    return dict(id=t['id'],origin=t['origin'],kind=kind,teacher=teacher,messages=messages,
                events=events,**seq)


def reference_ok(t):
    if check_code(t,t['code'])!='pass':
        return False
    if t['kind']=='repair':
        return execute(t,{})['status']=='NotImplementedError'
    return True


def dev_lock(pool):
    dev=[]
    rejected=[]
    for kind,n in DEV.items():
        found=0
        for t in pool:
            if t['split']!='dev' or t['kind']!=kind:
                continue
            if reference_ok(t):
                dev.append(t['id'])
                found+=1
            else:
                rejected.append(t['id'])
            if found==n:
                break
        if found<n:
            raise RuntimeError('Insufficient eligible grouped development '+kind)
    for t in load(RAW/'held.json'):
        restored={f['path']:f['source'].splitlines()[f['line']].strip() for f in files(t)}
        initial=execute(t,{})
        if (len(initial.get('errors',[]))!=2 or any(e[2]!='NotImplementedError' for e in initial['errors'])
                or not execute(t,restored)['passed']):
            raise RuntimeError('Invalid held-out snapshot '+t['id']+' '+str(initial))
    save_fixed(RAW/'dev.json',dict(ids=dev,removed=rejected))
    return dev


@contextlib.contextmanager
def backend(name):
    if name=='it':
        from run_eval import load as model
        yield model('it')
    else:
        verify_files(name)
        pilot.RAW=RAW
        with pilot.server(name) as (url,peak):
            yield url


def generate(name):
    from collections import Counter
    from run_eval import tok
    plan=load(RAW/'plan.json')
    for name_in_lock,value in plan['code'].items():
        assert checksum(Path(__file__).parent/name_in_lock)==value
    for key,value in plan['inputs'].items():
        assert checksum(RAW/key)==value
    pool=load(RAW/'pool.json')
    if not (RAW/'dev.json').exists():
        dev_lock(pool)
    b=(RAW/'blocklist.bin').read_bytes()
    refs=dict.fromkeys((b[i:i+12] for i in range(0,len(b),12)),'locked reference')
    journal=RAW/'attempts.jsonl'
    rows=[json.loads(s) for s in journal.read_text().splitlines()] if journal.exists() else []
    used={r['id'] for r in rows}
    assert len(used)==len(rows)
    counts=Counter((r['teacher'],r['kind']) for r in rows if r['accepted'])
    ready=RAW/'verified'
    ready.mkdir(exist_ok=True)
    with backend(name) as handle,journal.open('a',buffering=1) as log:
        for kind,target in TARGETS[name].items():
            key=name,kind
            consecutive=Counter()
            for t in pool:
                if counts[key]>=target:
                    break
                if t['id'] in used or t['split']!='train' or t['kind']!=kind:
                    continue
                k=t['id']
                row=dict(id=k,teacher=name,kind=kind,accepted=False)
                try:
                    if kind!='anchor' and check_code(t,t['code'])!='pass':
                        raise ValueError('Invalid source reference')
                    obj=example(t,name,handle,refs)
                except ValueError as e:
                    reason=str(e)[:100]
                    row.update(reason=reason)
                    consecutive[reason]+=1
                else:
                    path=ready/(digest(k)+'.json')
                    write(path,obj)
                    row.update(accepted=True,sha256=checksum(path),tokens=len(obj['tokens']),targets=sum(obj['mask']))
                    counts[key]+=1
                    consecutive.clear()
                used.add(k)
                log.write(json.dumps(row)+'\n')
                if (row['accepted'] and (counts[key]==1 or counts[key]%10==0)) or len(used)%25==0:
                    print(now(),name,kind,counts[key],'/',target,'verified, attempts',len(used),flush=True)
                if sum(consecutive.values())>=60:
                    raise RuntimeError('No accepted example in 60 attempts '+str(consecutive))
            if counts[key]<target:
                raise RuntimeError('Candidate pool exhausted '+str(key))


def finalize():
    from collections import Counter
    rows=list(map(json.loads,(RAW/'attempts.jsonl').read_text().splitlines()))
    accepted=[r for r in rows if r['accepted']]
    plan=load(RAW/'plan.json')
    dev=load(RAW/'dev.json')
    assert set(dev['ids']).isdisjoint(r['id'] for r in accepted)
    assert len(set(r['id'] for r in accepted))==len(accepted)==2500
    assert Counter((r['teacher'],r['kind']) for r in accepted)==Counter({(t,k):v for t,g in TARGETS.items() for k,v in g.items()})
    random.Random(SEED).shuffle(accepted)
    for row in accepted:
        path=RAW/'verified'/(digest(row['id'])+'.json')
        assert checksum(path)==row['sha256']
    save_fixed(RAW/'stream.json',accepted)
    plan.update(status='locked',targets=TARGETS,dev_ids=dev['ids'],dev_excluded=dev['removed'],
                stream=accepted,stream_sha256=checksum(RAW/'stream.json'),training_tokens=sum(x['tokens'] for x in accepted),
                loss_tokens=sum(x['targets'] for x in accepted),attempts=len(rows),
                generation_removals=[r for r in rows if not r['accepted']],
                masking='Native Gemma assistant text or tool calls and stop tokens only. Other tokens zero loss.',
                generation=dict(temperature=0,teacher_cap=1536,anchor_cap=384,muse='high',
                                cascade=dict(enable_thinking=True,truncate_history_thinking=True)),
                teacher_terms=dict(cascade='OpenMDW v1.1',muse='Apache 2.0'),
                caveat='Automatic overlap filters cannot rule out semantic duplicates. Respect source data terms.')
    write(REPORT,plan)
    print('Locked',len(accepted),'items',plan['training_tokens'],'tokens',flush=True)


if __name__=='__main__':
    if sys.argv[1]=='lock':
        finalize()
    else:
        generate(sys.argv[1])
