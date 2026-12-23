"""Offline replay of interrupted local AutomationBench turns. No benchmark scores."""
import copy
import json
import re
import sys
from collections import Counter
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime
from gate_data import ROOT, sha

RAW=ROOT/'models/phase4/automation'
OUT=ROOT/'reports/phase4/prechecks'
FIXTURES=RAW/'diagnostic-turns.json'

def audit_time():
    log=(OUT/'automation-it.log').read_text()
    attempts=re.findall(r"(\w{3} \w{3} +\d+ \d+:\d+:\d+ \d{4}) \{'prompt_tokens': (\d+), 'completion_tokens': 1, .*?\} stop ([\d.]+)",log)
    groups=[]
    for size,group in groupby(attempts,key=lambda a:a[1]):
        items=list(group)
        dt=lambda i:datetime.strptime(items[i][0],'%a %b %d %H:%M:%S %Y')
        groups.append(dict(prompt_tokens=int(size),attempts=len(items),first=items[0][0],last=items[-1][0],
                           span_s=int((dt(-1)-dt(0)).total_seconds()),server_s=round(sum(float(a[2]) for a in items),2)))
    job=json.loads((OUT/'queue.json').read_text())['automation-it']
    duration=(datetime.fromisoformat(job['finished'])-datetime.fromisoformat(job['started'])).total_seconds()
    assert len(groups)==12 and all(g['attempts']==40 for g in groups)
    record=dict(wall_seconds=duration,within_retry_groups_seconds=sum(g['span_s'] for g in groups),
                one_token_requests=len(attempts),groups=groups)
    (OUT/'automation_retry_time.json').write_text(json.dumps(record,indent=2)+'\n')

def reconstruct():
    ab=ROOT.parent/'lfm3_long_context/third_party/AutomationBench'
    sys.path.insert(0,str(ab))
    from automationbench.tools.api import api_search,get_current_time
    base=json.loads((RAW/'it.json').read_text())
    checkpoint_file=RAW/'layers14_27.json.ckpt/results.jsonl'
    if not checkpoint_file.exists() and FIXTURES.exists():
        print('Reusing the archived diagnostic histories after checkpoint cleanup.')
        return
    checkpoint=[json.loads(line) for line in checkpoint_file.read_text().splitlines()]
    tools=[dict(type='function',function=t) for t in checkpoint[0]['tool_defs']]
    cases=[]
    def restore(arm,name,messages,now):
        history=[]
        for m in messages:
            msg=dict(role=m['role'],content=m.get('content') or '')
            if m.get('tool_calls'):
                msg['tool_calls']=[]
                for c in m['tool_calls']:
                    f=json.loads(c)
                    msg['tool_calls'].append(dict(type='function',id=f['id'],function=dict(name=f['name'],arguments=f['arguments'])))
            if m['role']=='tool':
                msg['tool_call_id']=m['tool_call_id']
            history.append(msg)
        last=history[-1]['tool_calls']
        assert len(last)==1
        fn=last[0]['function']
        if fn['name']=='api_search':
            result=api_search(**json.loads(fn['arguments']))
        elif fn['name']=='get_current_time':
            result=get_current_time(SimpleNamespace(meta=SimpleNamespace(current_time=datetime.fromisoformat(now))))
        else:
            raise ValueError('Replay permits only simulated search and clock observations')
        history.append(dict(role='tool',content=result,tool_call_id=last[0]['id']))
        cases.append(dict(arm=arm,name=name,messages=history))
    for t in base['tasks']:
        if t['name'] in base['summary']['aborted_tasks']:
            restore('it',t['name'],t['messages'],t['end_state']['meta']['current_time'])
    for t in checkpoint:
        if (t.get('error') or {}).get('error')=='EmptyModelResponseError':
            restore('layers14_27',t['info']['task_name'],t['prompt']+t['completion'],t['info']['initial_state']['meta']['current_time'])
            break
    assert len(cases)==5
    FIXTURES.write_text(json.dumps(dict(tools=tools,cases=cases)))

def run(mode):
    from phase4_automation import Decoder,render_it as render,normalize,template,encode,mx,tok,CHUNK
    data=json.loads(FIXTURES.read_text())
    tools=data['tools']
    rows=[]
    decoder=None
    for t in data['cases']:
        arm=t['arm']
        messages=t['messages']
        log=(OUT/f'automation-{arm}.log').read_text()
        sizes=Counter(map(int,re.findall(r"prompt_tokens': (\d+), 'completion_tokens': 1,",log)))
        def ids(variant,history):
            x=normalize(history)
            original=render(x,tools)
            if variant=='native':return original
            if variant=='structured':
                packed=[]
                for m in x:
                    if m['role']=='tool':
                        prev=packed[-1]
                        fn=next(c['function'] for c in prev['tool_calls'] if c['id']==m['tool_call_id'])
                        prev.setdefault('tool_responses',[]).append(dict(name=fn['name'],response=json.loads(m['content'])))
                    else:packed.append(m)
                x=packed
            return encode(template.render(messages=x,tools=tools,bos_token='<bos>',enable_thinking=variant=='thinking',
                                          conversational_mode=False,add_generation_prompt=True))
        original=ids('native',messages)
        print(arm,t['name'],len(original),sizes[len(original)],'tail',original[-4:],flush=True)
        if mode=='sizes':continue
        assert sizes[len(original)]>=40
        if decoder is None or decoder.arm!=arm:
            del decoder
            mx.clear_cache()
            decoder=Decoder(arm)
        def probe(variant,warm=False):
            decoder.clear()
            prefix=[]
            full=ids(variant,messages)
            splits=[ids(variant,messages[:i]) for i in range(2,len(messages)) if messages[i-1]['role'] in ('user','tool')] if warm else []
            for seq in splits+[full]:
                if seq[:len(prefix)]!=prefix:
                    decoder.clear()
                    prefix=[]
                for i in range(len(prefix),len(seq),CHUNK):
                    x=mx.array([seq[i:i+CHUNK]])
                    logits=decoder.head(x,cache=decoder.cache)[0,-1]
                    mx.eval(logits,[c.state for c in decoder.cache])
                cached=len(prefix)
                prefix=seq
            prob=mx.softmax(logits.astype(mx.float32))
            top=int(mx.argmax(logits).item())
            return dict(tokens=len(full),cached=cached,first_token=top,stop=top in (1,50,106),
                        first_probability=round(float(prob[top].item()),5),
                        p_tool_call=round(float(prob[48].item()),5),p_end_turn=round(float(prob[106].item()),5))
        row=dict(arm=arm,task=t['name'],prompt_sha256=sha(json.dumps(original)),one_token_requests=sizes[len(original)],
                 cold=probe('native'),incremental=probe('native',True),structured=probe('structured'),thinking=probe('thinking'))
        print(row,flush=True)
        rows.append(row)
    if mode=='probe':
        (OUT/'automation_diagnosis.json').write_text(json.dumps(rows,indent=2)+'\n')

if __name__=='__main__':
    if sys.argv[1]=='reconstruct':reconstruct()
    elif sys.argv[1]=='time':audit_time()
    elif sys.argv[1] in ('probe','sizes'):run(sys.argv[1])
    else:raise SystemExit('Expected reconstruct, sizes, probe or time')
