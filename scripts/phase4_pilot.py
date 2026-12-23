"""Non-training pilot. Only constrained local edits on disposable snapshots."""
import argparse, contextlib, json, os, socket, subprocess, sys, time, threading, re
from urllib import request, error
from pathlib import Path
from teacher_smoke import HOST, HTTP, MLX, ROOT, OUT, start_args, verify_files
from pilot_replay import test, CHECK
from pilot_fixtures import LOCK, load_tasks, change, MARK, sha

RAW=ROOT/'models/phase4/pilot'
def tool(name,description,properties):
    return dict(type='function',function=dict(name=name,description=description,
        parameters=dict(type='object',properties=properties,required=list(properties),additionalProperties=False)))
TOOLS=[tool('inspect_failure','Show the function with the missing line and its failing doctest.',{}),
       tool('replace_line','Replace the missing line with a single unindented Python statement and run the tests.',
            {'statement':{'type':'string','description':'One line of Python. No markdown.'}})]
CAP=1024

def translate(call):
    from run_eval import template, tok, encode
    from mlx_lm.tool_parsers.gemma4 import parse_tool_call
    text=template.render(messages=[dict(role='user',content='Check'),dict(role='assistant',content='',tool_calls=[call])],
                         tools=TOOLS,bos_token='<bos>',enable_thinking=False,add_generation_prompt=False)
    decoded=tok.decode(encode(text),skip_special_tokens=False)
    payload=decoded.split('<|tool_call>')[-1].split('<tool_call|>')[0]
    return parse_tool_call(payload)==call['function'] and decoded==text

def act(t,fn,inspected):
    name,args=fn['name'],fn['arguments']
    if name=='inspect_failure' and args=={}:
        result=test(t['name'],MARK)
        if result.get('failed')!=t['initial_failures']: raise RuntimeError('broken fixture differs')
        return dict(source=change(t,MARK),failure=result),True
    if inspected and name=='replace_line' and isinstance(args,dict) and set(args)=={'statement'}:
        stmt=args['statement']
        if isinstance(stmt,str) and 0<len(stmt)<=256 and len(stmt.splitlines())==1:
            return test(t['name'],stmt.strip()),True
    return {'error':'Invalid action'},False

def complete(url,teacher,effort,messages):
    body=dict(model='default_model',temperature=0.0,max_tokens=CAP,tools=TOOLS,messages=messages)
    if teacher=='muse':
        body['chat_template_kwargs']={'reasoning_effort':effort}
    req=request.Request(url+'/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
    with HTTP.open(req,timeout=420) as r:
        result=json.load(r)
    return result['choices'][0],result['usage']

def attempt(t,teacher,effort,url):
    task=t['name']
    user=(f"Restore one missing line of more_itertools.{task} in {t['module']}.py. "
          'First call inspect_failure. Then call replace_line with a single Python statement '
          'to replace the raise NotImplementedError("missing line") placeholder. '
          'The tester supplies indentation. Use existing imports. One tool per turn. '
          'If tests fail, correct the replacement. No commentary.')
    messages=[dict(role='user',content=user)]
    events=[]
    start=time.monotonic()
    row=dict(task=task,teacher=teacher,effort=effort,attempts=0,accepted=False,turns=0,
             input_tokens=0,output_tokens=0,calls=0,valid_translations=0,patched=False,replay=False)
    inspected=False
    for turn in range(4):
        choice,usage=complete(url,teacher,effort,messages)
        row['turns']+=1
        row['input_tokens']+=usage['prompt_tokens']
        row['output_tokens']+=usage['completion_tokens']
        calls=choice['message'].get('tool_calls') or []
        row['calls']+=len(calls)
        row['stop']=choice.get('finish_reason')
        if len(calls)!=1 or choice.get('finish_reason')=='length': break
        call=calls[0]
        try:
            fn=call['function']
            if isinstance(fn['arguments'],str):
                fn['arguments']=json.loads(fn['arguments'])
            if not translate(call):break
            row['valid_translations']+=1
        except (KeyError,ValueError,TypeError,IndexError):
            row['stop']='translation_error'
            break
        obs,valid=act(t,fn,inspected)
        if not valid:
            row['stop']='invalid_action'
            break
        if fn['name']=='replace_line':row['attempts']+=1
        else:inspected=True
        events.append(dict(function=fn,observation_sha256=sha(json.dumps(obs,sort_keys=True))))
        messages.append(dict(role='assistant',content='',tool_calls=[call]))
        messages.append(dict(role='tool',tool_call_id=call['id'],name=fn['name'],content=json.dumps(obs)))
        if obs.get('passed'):
            row['patched']=True
            seen=False
            for event in events:
                result,valid=act(t,event['function'],seen)
                if not valid or sha(json.dumps(result,sort_keys=True))!=event['observation_sha256']:break
                if event['function']['name']=='inspect_failure':seen=True
            else:
                row['replay']=seen and result.get('passed') is True
                row['accepted']=row['replay']
            break
    row['seconds']=time.monotonic()-start
    row['events_sha256']=sha(json.dumps(events,sort_keys=True))
    return row,events

@contextlib.contextmanager
def server(teacher):
    with socket.socket() as sock:
        sock.bind((HOST,0))
        port=sock.getsockname()[1]
    url=f'http://{HOST}:{port}'
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    if teacher=='cascade':env['PYTHONPATH']=MLX
    with (RAW/f'{teacher}.log').open('a') as log:
        p=subprocess.Popen(start_args(teacher,port),env=env,cwd=ROOT,stdout=log,stderr=log)
        peak=[0]
        done=threading.Event()
        def sample():
            import ctypes
            lib=ctypes.CDLL('/usr/lib/libproc.dylib')
            info=(ctypes.c_uint64*64)()
            while not done.wait(0.5):
                if lib.proc_pidinfo(p.pid,4,0,info,ctypes.sizeof(info))>0:
                    peak[0]=max(peak[0],info[1])
        thread=threading.Thread(target=sample,daemon=True)
        thread.start()
        try:
            for _ in range(240):
                if p.poll() is not None:raise RuntimeError(f'{teacher} exited, see {log.name}')
                try:
                    with HTTP.open(url+'/v1/models',timeout=3) as r:
                        if json.load(r).get('data'):break
                except (error.URLError,TimeoutError):pass
                time.sleep(.5)
            else: raise TimeoutError('server startup')
            yield url,peak
        finally:
            done.set()
            thread.join()
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()

def summarize(rows):
    s=sum(x['seconds'] for x in rows)
    n=len(rows)
    return dict(n=n,seconds=s,accepted=sum(r['accepted'] for r in rows),
                accepted_per_hour=3600*sum(r['accepted'] for r in rows)/s,
                retry_fraction=sum(r['attempts']>1 for r in rows)/n,
                calls=sum(r['calls'] for r in rows),translated=sum(r['valid_translations'] for r in rows),
                patched=sum(r['patched'] for r in rows),replayed=sum(r['replay'] for r in rows),
                peak_server_rss_GB=max(r['server_peak_bytes'] for r in rows)/1e9)

def run(teacher):
    RAW.mkdir(parents=True,exist_ok=True)
    controls=json.loads((OUT/'pilot_controls.json').read_text())
    assert controls['tasks_sha256']==sha(LOCK.read_bytes()) and controls['checker_sha256']==sha(CHECK.read_bytes())
    tasks=list(load_tasks())
    assert len(tasks)==len(controls['rows'])==50 and all(r['valid'] for r in controls['rows'].values())
    signature=sha(''.join(sha(p.read_bytes()) for p in [LOCK,CHECK,Path(__file__),OUT/'teacher_files.json']))
    dest=OUT/f'pilot-{teacher}.jsonl'
    rows=[json.loads(l) for l in dest.read_text().splitlines()] if dest.exists() else []
    assert all(r['signature']==signature for r in rows)
    assert [r['task'] for r in rows]==[t['name'] for t in tasks[:len(rows)]]
    if len(rows)<len(tasks):
        verify_files(teacher)
        with server(teacher) as (url,peak),dest.open('a',buffering=1) as stream:
            for i,t in enumerate(tasks[len(rows):],len(rows)):
                effort='thinking' if teacher=='cascade' else ['high','xhigh'][i%2]
                row,events=attempt(t,teacher,effort,url)
                row.update(server_peak_bytes=peak[0],signature=signature)
                (RAW/f"{teacher}-{t['name']}.json").write_text(json.dumps(events))
                stream.write(json.dumps(row)+'\n')
                rows.append(row)
                print(time.ctime(),teacher,len(rows),row['task'],row['accepted'],row['stop'],round(row['seconds'],2),flush=True)
                if len(rows)==3 and not sum(r['valid_translations'] for r in rows):
                    raise RuntimeError('No valid tool calls in first three tasks. Inspect server configuration.')
    summary={'all':summarize(rows)}
    for effort in sorted(set(r['effort'] for r in rows)):
        summary[effort]=summarize([r for r in rows if r['effort']==effort])
    (OUT/f'pilot-{teacher}.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('teacher',choices=['cascade','muse'])
    run(parser.parse_args().teacher)
