"""Run local Step 0 prechecks serially. Never launch a training run."""
import argparse, datetime, fcntl, json, os, subprocess, sys, time
from pathlib import Path
from gate_data import ROOT,sha

OUT=ROOT/'reports/phase4/prechecks'
RUNTIME=ROOT/'models/phase4'
RUN_ID='bolt-thinking-v2'
AUTO_RAW=RUNTIME/'automation'/RUN_ID
AUTO_OUT=OUT/RUN_ID
ARMS=('it','layers14_27','bolt')
GRAPH=('C0','A1','A2')
TEACHERS=('cascade','muse')
JOBS=([('context',ARMS[0])]+[('graph',x) for x in GRAPH]+
      [('context',x) for x in ARMS[1:]]+[('pilot',x) for x in TEACHERS]+
      [('automation',x) for x in ARMS])

def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def write(dst,data):
    tmp=dst.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(dst)
def load(path):return json.loads(path.read_text())

def automation_issues(raw):
    summary=raw['summary']
    problems=set(summary['aborted_tasks'])
    problems.update(t['name'] for t in raw['tasks'] if t.get('errors') or t.get('empty_responses'))
    return sorted(problems)

def audit_automation(arm):
    data=load(AUTO_OUT/f'automation-{arm}.json')
    source=AUTO_RAW/f'{arm}.json'
    assert sha(source.read_bytes())==data['raw_sha256']
    raw=load(source)
    assert data['config']['run_id']==RUN_ID and data['config']['thinking'] is True
    assert data['config']['template']==sha((ROOT/'models/bolt/chat_template.jinja').read_bytes())
    assert data['meta']['model']==arm and len(data['items'])==30
    issues=set(automation_issues(raw))|set(data['interrupted_tasks'])
    if issues or data['errors']:
        raise ValueError(f'{arm}: {len(issues)} interrupted or errored tasks')
    assert {r['task'] for r in data['items']}=={r['name'] for r in raw['tasks']}
    if arm!='it':
        ref=load(AUTO_OUT/'automation-it.json')
        assert {r['task'] for r in data['items']}=={r['task'] for r in ref['items']}
        assert dict(ref['config'],arm=arm)==data['config']

def check(kind,arm):
    if kind=='context':
        for n in ([8192,65536] if arm=='bolt' else [8192,65536,98304,131072]):
            rows=[]
            for a in [arm,'it']:
                data=load(OUT/'context'/f'{a}-{n}.json')
                assert data['input_tokens']==n-64 and len(data['items'])==4 and data['arm']==a
                rows.append([(r['key'],r['sha256'],r['expected']) for r in data['items']])
            assert rows[0]==rows[1]
        return
    if kind=='automation':
        return audit_automation(arm)
    data=load(OUT/f'{kind}-{arm}.json')
    if kind=='graph':
        assert data['prefill_max_diff']==data['cached_max_diff']==0 and len(data['steps'])==2
    elif kind=='pilot':
        assert data['all']['n']==50 and data['all']['peak_server_rss_GB']>0
        rows=[json.loads(l) for l in (OUT/f'pilot-{arm}.jsonl').read_text().splitlines()]
        assert [r['task'] for r in rows]==[r['name'] for r in load(OUT/'pilot_tasks.json')['tasks']]
        for row in rows:
            events=load(RUNTIME/'pilot'/f"{arm}-{row['task']}.json")
            assert row['events_sha256']==sha(json.dumps(events,sort_keys=True))

def start(kind,arm,batched=False):
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    cmd=[sys.executable,'-B','-u']
    if kind=='graph':
        cmd+=['tests/test_phase4_arch.py']
        env.update(ARM=arm,MEGAZORD_HARDWARE='1')
    elif kind=='automation' and batched:
        cmd+=['scripts/phase4_batched.py',arm]
    else:
        cmd+=[f'scripts/phase4_{kind}.py',arm]
    folder=AUTO_OUT if kind=='automation' else OUT
    with (folder/f'{kind}-{arm}.log').open('a') as log:
        subprocess.run(cmd,cwd=ROOT,env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
    check(kind,arm)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--join-it',action='store_true',help='Wait for the already running Gemma baseline')
    parser.add_argument('--automation-only',action='store_true')
    parser.add_argument('--batched',action='store_true',help='Resume unfinished AutomationBench tasks with continuous batching')
    args=parser.parse_args()
    if args.batched and not args.automation_only:
        parser.error('--batched requires --automation-only and the existing baseline')
    OUT.mkdir(exist_ok=True,parents=True)
    RUNTIME.mkdir(exist_ok=True,parents=True)
    AUTO_OUT.mkdir(exist_ok=True,parents=True)
    lock=(RUNTIME/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state={f'{k}-{a}':dict(status='queued') for k,a in JOBS}
    path=OUT/'queue.json'
    if args.automation_only:
        prior=load(path)
        for kind,arm in JOBS:
            if kind!='automation':
                key=f'{kind}-{arm}'
                assert prior[key]['status']=='verified'
                check(kind,arm)
                state[key]=prior[key]
    for arm in ARMS:
        state['automation-'+arm]['run_id']=RUN_ID
    for kind,arm in JOBS:
        if args.automation_only and kind!='automation':continue
        job=f'{kind}-{arm}'
        row=state[job]
        if args.batched:
            previous=prior[job]
            assert previous['run_id']==RUN_ID
            if previous['status']=='verified':
                check(kind,arm)
                state[job]=previous
                continue
            assert state['automation-it']['status']=='verified'
            row.update(engine='mlx_lm.BatchGenerator',batch_started=now(),started=previous.get('started',now()))
        row.update(status='running',started=row.get('started',now()))
        print(now(),job,flush=True)
        write(path,state)
        if job=='context-it' and args.join_it:
            log=OUT/'context-it.log'
            while not (OUT/'context/it-131072.json').exists():
                if 'Traceback' in log.read_text() or time.time()-log.stat().st_mtime>600:
                    raise RuntimeError('Initial context process stopped producing progress')
                time.sleep(5)
            time.sleep(5)
        try:
            if job=='context-it' and args.join_it:
                check(kind,arm)
            else:
                start(kind,arm,args.batched)
        except Exception as e:
            row.update(status='failed',error=str(e))
            print(now(),job,repr(e),flush=True)
        else:row.update(status='verified')
        row.update(finished=now())
        write(path,state)
    if any(r['status']!='verified' for r in state.values()):
        raise SystemExit('Some jobs need inspection')
    files=sorted(p for p in OUT.rglob('*.json*') if p.name not in ('checksums.json','audited_queue.json') and 'archive' not in p.parts)
    write(OUT/'checksums.json',{str(p.relative_to(OUT)):sha(p.read_bytes()) for p in files})
    print(now(),'Verified all prechecks',flush=True)

if __name__=='__main__':main()
