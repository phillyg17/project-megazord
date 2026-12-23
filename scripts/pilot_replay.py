"""Bounded, stateless one-line repair tool for the local-only calibration pilot."""
import json, sys, time, subprocess, tempfile, ctypes, os
from pathlib import Path
from pilot_fixtures import MARK, ROOT, OUT, load_tasks, change, sha, LOCK
CHECK=Path(__file__).with_name('pilot_check.py').resolve()

def test(name,statement):
    data=json.dumps([name,statement]).encode()
    with tempfile.TemporaryDirectory() as temp:
        with subprocess.Popen([sys.executable,'-IBS',str(CHECK)],cwd=temp,env={'LANG':'en_US.UTF-8','TERM':'dumb'},
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as p:
            begin=time.monotonic()
            info=(ctypes.c_uint64*64)()
            lib=ctypes.CDLL('/usr/lib/libproc.dylib')
            while True:
                try:
                    out,err=p.communicate(data,timeout=.1)
                    break
                except subprocess.TimeoutExpired:
                    data=None
                    if time.monotonic()-begin>6 or (lib.proc_pidinfo(p.pid,4,0,info,ctypes.sizeof(info))>0 and info[1]>384*1024**2):
                        p.kill()
                        return dict(passed=False,error='resource limit')
            if p.returncode in (-9,-14,-24):
                return dict(passed=False,error='resource limit')
            if p.returncode:
                raise RuntimeError(err.decode(errors='replace')[-1200:])
            return json.loads(out)

def validate():
    tasks=list(load_tasks())
    total=sum(t['tests'] for t in tasks)
    assert len({t['name'] for t in tasks})==50
    rows={}
    for t in tasks:
        name=t['name']
        bad=test(name,MARK)
        good=test(name,t['source'].splitlines()[t['line']].strip())
        ok=bad.get('failed')==t['initial_failures'] and good==dict(passed=True,total=total)
        rows[name]=dict(broken_failed=bad.get('failed'),restored_passed=good.get('passed'),valid=ok)
        if not ok: print(name,bad,good,flush=True)
    assert all(r['valid'] for r in rows.values())
    payload=dict(tasks_sha256=sha(LOCK.read_bytes()),checker_sha256=sha(CHECK.read_bytes()),tests=total,rows=rows)
    (OUT/'pilot_controls.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(len(rows),'paired controls verified',total,'regression checks')

if __name__=='__main__':
    validate()
