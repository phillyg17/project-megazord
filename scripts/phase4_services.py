"""Run paired service-label tasks under the original API harness on Metal."""
import fcntl
import os
import json
import secrets
import subprocess
import threading
from contextlib import ExitStack

import phase4_automation as ab
import phase4_batched as batch
from service_labels import RAW, REPORT, PLAN, MAP, VARIANTS, TASKS, annotate
from phase4_queue import load, write, sha, now, automation_issues


class LabelGateway(batch.Gateway):
    def reply(self, body):
        return super().reply(dict(body, messages=annotate(body['messages'], ROUTES)))


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def launch(stack, engine, arm, variant):
    folder = RAW / variant
    folder.mkdir(parents=True,exist_ok=True)
    raw = folder / f'{arm}.json'
    key = secrets.token_hex(16)
    server = stack.enter_context(batch.Server(('127.0.0.1', 0), ab.Handler))
    server.key = key
    gateway = LabelGateway if variant=='labelled' else batch.Gateway
    server.decoder = gateway(arm, engine.incoming)
    server.events = folder / f'{arm}-turns.jsonl'
    server.failed = False
    server.overflows = 0
    threading.Thread(target=server.serve_forever,daemon=True).start()
    stack.callback(server.shutdown)
    cmd = [str(ab.AB/'.venv/bin/python'),'-B',str(ab.CLIENT),'--model',arm,
           '--base-url',f'http://127.0.0.1:{server.server_port}/v1','--domains','simple',
           '--tasks',','.join(TASKS),'--toolset','api','--max-steps','50','--max-concurrent',str(len(TASKS)),
           '--extra-body',json.dumps(dict(temperature=0,max_tokens=ab.CAP)),
           '--export-json',str(raw),'--save-every','1','--no-ensure-complete']
    env = {k:v for k,v in os.environ.items() if k in ('HOME','LANG','PATH','TMPDIR','USER')}
    env.update(OPENAI_API_KEY=key, PYTHON_DOTENV_DISABLED='1', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               PYTHONUNBUFFERED='1', NO_PROXY='127.0.0.1,localhost', DO_NOT_TRACK='1',
               AUTOMATIONBENCH_STRICT_ASSERTIONS='1')
    log = stack.enter_context((folder/f'{arm}-client.log').open('x'))
    proc = subprocess.Popen(cmd,cwd=ab.AB,env=env,stdout=log,stderr=subprocess.STDOUT)
    stack.callback(stop,proc)
    return proc,server


def run(arm):
    done = REPORT / f'{arm}.json'
    if done.exists():
        assert load(done)['plan_sha256']==sha(PLAN.read_bytes())
        return
    for variant in VARIANTS:
        if list((RAW/variant).glob(arm+'[.-]*')):
            raise RuntimeError(f'Existing partial run for {arm}. Preserve it for review.')
    started = now()
    decoder = ab.Decoder(arm)
    engine = batch.Engine(decoder)
    try:
        with ExitStack() as stack:
            jobs = [launch(stack,engine,arm,v) for v in VARIANTS]
            while True:
                status = [p.poll() for p,s in jobs]
                if any(rc not in (0,None) for rc in status) or any(s.failed or s.overflows for p,s in jobs):
                    raise RuntimeError(f'Check {arm} client logs')
                if all(rc==0 for rc in status):
                    break
                engine.step()
            assert not engine.jobs
    finally:
        engine.gen.close()
    variants = {}
    for variant in VARIANTS:
        path = RAW / variant / f'{arm}.json'
        data = load(path)
        assert len(data['tasks'])==len(TASKS) and {t['name'] for t in data['tasks']}==set(TASKS)
        variants[variant] = dict(raw_sha256=sha(path.read_bytes()),
            events_sha256=sha((path.parent/f'{arm}-turns.jsonl').read_bytes()),
            issues=automation_issues(data), passes=sum(t['passed'] for t in data['tasks']))
    write(done,dict(arm=arm,started=started,finished=now(),variants=variants,plan_sha256=sha(PLAN.read_bytes())))
    print(now(),arm,variants,flush=True)


if __name__ == '__main__':
    plan = load(PLAN)
    ROUTES = load(MAP)
    assert sha(json.dumps(ROUTES,sort_keys=True))==plan['routes_sha256']
    assert all(sha((ab.ROOT/'scripts'/k).read_bytes())==v for k,v in plan['sources'].items())
    assert sha(ab.BOLT.read_bytes())==plan['template_sha256']
    assert ab.CAP==plan['cap'] and ab.WINDOW==plan['window'] and 2*len(TASKS)<=batch.WIDTH
    with (ab.ROOT/'models/phase4/queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for arm in plan['arms']:
            run(arm)
            ab.mx.clear_cache()
