"""Run the original HumanEval tests once per answer inside the local macOS sandbox."""
import argparse, collections, ctypes, gzip, hashlib, json, os, re, secrets, shutil, subprocess, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

DATA=Path(__file__).resolve().parents[1]/'models/eval'
CHILD=Path(__file__).with_name('isolated_check.py').resolve()
PYTHON=shutil.which("python3.11")
FENCE=chr(96)*3
SOURCE=DATA/'HumanEval.jsonl.gz'

def extract(answer):
    m=re.search(FENCE+r'(?:python3?|py)?[ \t]*\r?\n(.*?)(?:'+FENCE+r'|\Z)',answer,re.I|re.S)
    return m[1] if m else answer

def check(problem, code):
    proof=secrets.token_hex(16)
    entry=problem['entry_point']
    prefix=problem['prompt'].split('def '+entry+'(',1)[0]
    payload=dict(code=code,entry=entry,prefix=prefix,test=problem['test'],proof=proof)
    proc=subprocess.Popen([PYTHON,'-IBS',str(CHILD)],cwd='/',env={'LANG':'en_US.UTF-8'},
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,close_fds=True)
    start=time.monotonic()
    data=json.dumps(payload).encode()
    info=(ctypes.c_uint64*64)()
    lib=ctypes.CDLL('/usr/lib/libproc.dylib')
    try:
        while True:
            try:
                out,err=proc.communicate(data,timeout=0.15)
                break
            except subprocess.TimeoutExpired:
                data=None
                if time.monotonic()-start>=5:
                    return 'Timeout'
                if lib.proc_pidinfo(proc.pid,4,0,info,ctypes.sizeof(info))>0 and info[1]>512*1024**2:
                    return 'MemoryLimit'
        if b'Isolation check failed' in err or b'Traceback' in err and proof.encode() not in out:
            raise RuntimeError('Isolated grader error '+err[:700].decode(errors='replace'))
        if proc.returncode<0:
            return 'Signal'+str(-proc.returncode)
        status=out.decode(errors='replace').splitlines()
        if not status or not status[-1].startswith(proof+' '):
            return 'NoResult'
        return status[-1].split(' ',1)[1]
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

def grade(name):
    with gzip.open(SOURCE,'rt') as f:
        tasks={r['task_id']:r for r in map(json.loads,f)}
    assert set(tasks)=={f'HumanEval/{i}' for i in range(164)}
    if name=='reference':
        code={k:r['prompt']+r['canonical_solution'] for k,r in tasks.items()}
    else:
        raw=list(map(json.loads,(DATA/f'{name}-human.jsonl').read_text().splitlines()))
        assert len(raw)==164 and set(tasks)=={r['id'] for r in raw}
        code={r['id']:extract(r['answer']) for r in raw}
    with ThreadPoolExecutor(max_workers=3) as pool:
        values=list(pool.map(lambda k:check(tasks[k],code[k]),tasks))
    results={k:dict(status=v,code_sha256=hashlib.sha256(code[k].encode()).hexdigest())
        for k,v in zip(tasks,values)}
    print(name,collections.Counter(values),flush=True)
    if name=='reference' and any(v!='pass' for v in values):
        raise RuntimeError([(k,r['status']) for k,r in results.items() if r['status']!='pass'])
    (DATA/f'{name}-graded.json').write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('names',nargs='+',choices=['reference','it','middle','early','bolt','mz3'])
    args=parser.parse_args()
    for name in args.names:
        if name!='reference':
            controls=json.loads((DATA/'reference-graded.json').read_text())
            assert len(controls)==164 and all(c['status']=='pass' for c in controls.values())
        grade(name)
