"""One locked Step 2 qualification. No training, selective retries or branch selection."""
import ast
import asyncio
import builtins
import fcntl
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

from gate_data import ROOT, PROJECT, EXT, FILES, inventory, sha
from phase4_queue import AUTO_RAW, load, write, now

SCRIPT = Path(__file__).resolve()
AB = PROJECT/'third_party/AutomationBench'
MLX = Path('/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages')
PY = Path(sys.executable)
CLIENT = AB/'.venv/bin/python'
GRADER = PROJECT/'.venv/bin/python'
RUN = 'qualification-v1'
RAW = ROOT/'models/phase4'/RUN
OUT = ROOT/'reports/phase4'/RUN
MANIFEST = OUT/'manifest.json'
DATA = RAW.parent/'mbpp-sanitized.parquet'
DIGEST = 'e9e9efa2c0d59ef5e55537a9d126b8f875d5ac010a8d75628d76824884e15850'
TOOLS = AUTO_RAW.parent/'diagnostic-turns.json'
CAP = {'MBPP':1024, 'IFBench':4096}
ARMS = {'it-1':'it', 'it-2':'it', 'transfer':'layers14_27', 'bolt':'bolt'}
JOBS = list(ARMS) + [f'{suite}-{i}' for suite in CAP for i in (1,2)]


def digest(value):
    return sha(json.dumps(value, allow_nan=False))


def tree(root, pattern='*'):
    entries = {str(p.relative_to(root)):sha(p.read_bytes()) for p in sorted(root.rglob(pattern))
               if p.is_file() and '__pycache__' not in p.parts and '.git' not in p.parts and p.name!='.DS_Store'}
    assert entries, root
    return dict(files=len(entries), sha256=digest(entries))


def save_fixed(path, obj):
    if path.exists():
        if digest(load(path)) != digest(obj):
            raise ValueError(f'Frozen input changed: {path}')
    else:
        write(path, obj)


def child(python, *args, metal=False):
    env = {k:v for k,v in os.environ.items() if k in ('HOME','LANG','PATH','TMPDIR','USER')}
    env.update(PYTHONHASHSEED='0', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               DO_NOT_TRACK='1', AUTOMATIONBENCH_STRICT_ASSERTIONS='1', PYTHON_DOTENV_DISABLED='1',
               TOKENIZERS_PARALLELISM='false')
    if metal:
        env['PYTHONPATH'] = str(MLX)
    subprocess.run([str(python),'-B','-u',str(SCRIPT),*args], cwd=ROOT, env=env, check=True)


def inputs():
    import qualification_world as world
    import pyarrow.parquet as parquet
    assert sha(DATA.read_bytes()) == DIGEST
    rows = parquet.read_table(DATA).to_pylist()
    problems = {}
    for task in rows:
        tests = task['test_list']
        checks = ast.parse('\n'.join(tests))
        assert len(checks.body) == len(tests) >= 3 and all(isinstance(t, ast.Assert) for t in checks.body)
        calls = [c for c in ast.walk(checks) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)]
        names = {c.func.id for c in calls}
        entry, = names - set(vars(builtins)) or names
        example = next(c for c in calls if c.func.id == entry)
        prompt = ('Write a complete Python function including any imports. Return only a single Python '
                  'code block without tests or explanation.\n\n' + task['prompt'] +
                  '\nExample call: ' + ast.unparse(example))
        test = '\n'.join(task['test_imports'] + tests + ['def check(_candidate): pass'])
        problems[str(task['task_id'])] = dict(prompt=prompt, entry=entry, test=test, reference=task['code'])
    assert len(rows) == len(problems) == 257
    save_fixed(RAW/'problems.json', problems)
    fixtures = asyncio.run(world.inventory())
    assert list(fixtures) == [r['name'] for r in load(AUTO_RAW/'it.json')['tasks']]
    save_fixed(RAW/'worlds.json', fixtures)
    print('Verified full MBPP inventory and all 30 simulator fixtures.')


def instructions():
    return {k:v for k,v in inventory().items() if v['suite']=='IFBench'}


def check_ifbench():
    from score_gate import refs
    lib, examples = refs()['IFBench']
    assert len(examples) == len(instructions()) == 300
    for r in instructions().values():
        assert examples[r['index']].prompt == r['prompt']
    print('Verified IFBench reference grader and 300 prompts.')


def prepare():
    from checkpoints import check, folder, SPECS
    assert sys.version_info[:2] == (3,11) and platform.machine() == 'arm64'
    for model in ('it','bolt'):
        for name, meta in SPECS[model]['files'].items():
            check(folder(model)/name, meta)
    child(CLIENT, 'inputs')
    child(GRADER, 'check-ifbench')
    site = PROJECT/'.venv/lib/python3.14/site-packages'
    absite = AB/'.venv/lib/python3.13/site-packages'
    packages = {k:tree(MLX/k) for k in ('mlx','mlx_lm','jinja2','tokenizers')}
    packages.update({k:tree(absite/k) for k in ('verifiers','openai','pydantic','datasets','pyarrow')})
    for label, directory in [('automationbench',AB/'automationbench'),('IFBench',EXT/'IFBench'),
                             ('deps',EXT/'deps'),('NLTK',PROJECT/'data/nltk_data')]:
        packages[label] = tree(directory)
    for label, directory in [('if',site),('ab',absite),('mlx',MLX)]:
        packages[label+'-packages'] = tree(directory,'*.dist-info/METADATA')
    manifest = dict(version=RUN, jobs=JOBS, settings=dict(precision='BF16', greedy=True, serial=True,
        stop_ids=[1,106,50], hash_seed=0, api=dict(template='bolt', thinking=True, max_steps=50,
        window=65536, cap=2048, tools=digest(load(TOOLS)['tools']), arms=ARMS),
        text=dict(template='it', caps=CAP, thinking=['IFBench'])),
        source=tree(ROOT/'scripts','*.py'), lock=sha((ROOT/'checkpoints.json').read_bytes()),
        checkpoints={k:SPECS[k]['revision'] for k in ('it','bolt')},
        tensors=sha((ROOT/'reports/phase1/tensors.csv').read_bytes()),
        runtimes={str(p):sha(p.read_bytes()) for p in (PY, CLIENT, GRADER)},
        system=platform.platform(), packages=packages,
        repository_split=dict(held_out={'networkx-3.7':tree(site/'networkx','*.py'),
                                       'sympy-1.14.0':tree(site/'sympy','*.py')},
                              excluded=['more-itertools'], scope='whole repositories and corresponding families'),
        mbpp_sha256=DIGEST, mbpp={k:digest(v) for k,v in load(RAW/'problems.json').items()},
        ifbench_sha256=sha(FILES['IFBench'][0].read_bytes()),
        ifbench={k:v['hash'] for k,v in instructions().items()}, workflows=load(RAW/'worlds.json'))
    save_fixed(MANIFEST, manifest)
    print('Locked evaluation inputs', sha(MANIFEST.read_bytes()))


def check_code(task, code):
    from grade_human import check
    return check(dict(prompt='', entry_point=task['entry'], test=task['test']), code)


def controls():
    problems = load(RAW/'problems.json')
    results = {}
    for k, task in problems.items():
        results[k] = dict(reference=check_code(task, task['reference']),
                          negative=check_code(task, 'def '+task['entry']+'(*a, **kw): raise NotImplementedError'))
    write(OUT/'controls.json', results)
    failed = {k:v for k,v in results.items() if v != dict(reference='pass',negative='NotImplementedError')}
    if failed:
        raise ValueError(f'MBPP reference or negative controls failed: {failed}')
    print('All 257 reference solutions passed and all 257 negative controls failed as expected.')


def generate_text(job):
    from run_eval import load as model, prompt, generate
    from run_gate import tokens
    from score_gate import final_answer
    suite = job.split('-')[0]
    if suite == 'MBPP':
        rows = [(k,prompt(v['prompt'])) for k,v in load(RAW/'problems.json').items()]
    else:
        rows = [(k,tokens(v['prompt'])) for k,v in instructions().items()]
    hashes = {k:digest(ids) for k,ids in rows}
    save_fixed(OUT/(suite+'-tokens.json'),hashes)
    m = model('it')
    with (RAW/(job+'.jsonl')).open('x') as output:
        for i,(k,ids) in enumerate(rows,1):
            r, = generate(m, [(k,ids)], CAP[suite], 1)
            assert r['id']==k and r['finish'] in ('stop','length')
            assert (r['tokens']==CAP[suite]) == (r['finish']=='length')
            r['answer'] = final_answer(r['answer'],r['finish'])
            r['prompt_sha256'] = hashes[k]
            output.write(json.dumps(r)+'\n')
            output.flush()
            if i%10==0 or i==len(rows):
                print(now(),job,i,'/',len(rows))


def score_text(job):
    suite = job.split('-')[0]
    if suite=='MBPP':
        from grade_human import extract
        source = load(RAW/'problems.json')
    else:
        from score_gate import refs, grade
        lib, examples = refs()['IFBench']
        source = instructions()
    tokens = load(OUT/(suite+'-tokens.json'))
    path = RAW/(job+'.jsonl')
    rows = list(map(json.loads,path.read_text().splitlines()))
    assert [r['id'] for r in rows] == list(source) == list(tokens)
    grades, empty, capped = {}, [], []
    for r in rows:
        k,answer = r['id'],r['answer']
        assert tokens[k] == r['prompt_sha256']
        if r['finish']=='length':
            capped.append(k)
        elif not answer:
            empty.append(k)
        if suite=='MBPP':
            status = check_code(source[k],extract(answer)) if answer else 'empty'
            if status == 'NoResult':
                raise RuntimeError('Missing isolated verdict on '+k)
            grades[k] = dict(passed=status=='pass')
        else:
            item = source[k]
            metrics = grade(lib,examples[item['index']],answer,int(item['hash'][:8],16))
            assert answer or not (metrics['prompt_strict'] or metrics['prompt_loose'])
            grades[k] = metrics
    write(OUT/(job+'.json'), dict(grades=grades,empty_stops=empty,capped=capped,raw=sha(path.read_bytes())))


def workflows(job):
    import phase4_automation as ab
    ab.RAW = RAW/job
    ab.OUT = RAW/job
    ab.CLIENT = SCRIPT.with_name('qualification_world.py')
    ab.RUN_ID = RUN
    # No auxiliary model prompts. The simulator and input checks run before inference.
    ab.smoke = lambda decoder: None
    tools = load(TOOLS)['tools']
    original = ab.Decoder.reply
    def reply(self, body):
        assert body['tools'] == tools
        response = original(self, body)
        for i, call in enumerate(response['choices'][0]['message'].get('tool_calls',[])):
            call['id'] = 'call_'+sha(self.last_digest+'|'+str(i))[:16]
        return response
    ab.Decoder.reply = reply
    try:
        ab.run(ARMS[job])
    except RuntimeError:
        # Retain a complete but flagged export for the independent audit.
        if not (ab.RAW/f'automation-{ARMS[job]}.json').exists():
            raise


def audit(job):
    import qualification_world as world
    from diagnose_prompts import history, BOLT, TOKENIZER, ImmutableSandboxedEnvironment, Tokenizer
    arm = ARMS[job]
    path = RAW/job/f'{arm}.json'
    summary = load(RAW/job/f'automation-{arm}.json')
    data = load(path)
    tasks = world.wf.task_inventory()
    assert summary['raw_sha256'] == sha(path.read_bytes()) and data['meta']['model'] == arm
    assert [r['name'] for r in data['tasks']] == list(load(MANIFEST)['workflows'])
    events = [json.loads(s) for s in (RAW/job/f'{arm}-turns.jsonl').read_text().splitlines()]
    assert len(events) == len({e['request_id'] for e in events})
    template = ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True,
            extensions=['jinja2.ext.loopcontrols']).from_string(BOLT.read_text())
    tok = Tokenizer.from_file(str(TOKENIZER))
    tools = load(TOOLS)['tools']
    grades, empty, capped = {}, [], []
    index = 0
    for r in data['tasks']:
        k = r['name']
        start = index
        for prefix, msg in history(r['messages']):
            text = template.render(messages=prefix,tools=tools,bos_token='<bos>',enable_thinking=True,
                                   conversational_mode=False,add_generation_prompt=True)
            e = events[index]
            index += 1
            assert digest(tok.encode(text,add_special_tokens=False).ids) == e['prompt_sha256'], (job,k,index)
            assert len(msg.get('tool_calls') or []) == e['calls']
            assert e['empty'] == (not (msg.get('tool_calls') or msg.get('content')))
            if e['finish']=='length':
                capped.append(k)
            elif e['empty']:
                empty.append(k)
        assert index-start == r['num_model_calls']
        grades[k] = world.replay(tasks[k],r)
    assert index==len(events) and len(empty)==summary['empty_stops']
    write(OUT/(job+'.json'),dict(grades=grades,empty_stops=empty,capped=capped,raw=sha(path.read_bytes()),
                                 errors=summary['errors'],turns=index))


def report(jobs):
    results = {}
    failures = []
    for job in jobs:
        data = load(OUT/(job+'.json'))
        grades = data['grades']
        suite = 'workflows' if job in ARMS else job.split('-')[0].lower()
        assert list(grades) == list(load(MANIFEST)[suite])
        path = RAW/job/(ARMS[job]+'.json') if job in ARMS else RAW/(job+'.jsonl')
        assert sha(path.read_bytes()) == data['raw']
        stats = results[job] = dict(n=len(grades),empty_stops=data['empty_stops'], capped=len(data['capped']),
                                    errors=data.get('errors',0))
        if stats['empty_stops'] or stats['errors']:
            failures.append(job+' has unresolved empty stops or harness errors')
        else:
            if job in ARMS:
                mean = sum(g['partial'] for g in grades.values())/len(grades)
                stats.update(partial_credit=mean, floor=mean==0)
            for key in ('passed','prompt_loose','prompt_strict'):
                if key in next(iter(grades.values())):
                    stats[key] = sum(g[key] for g in grades.values())
        if job.endswith('-2'):
            first = load(OUT/(job[:-1]+'1.json'))['grades']
            delta = [k for k in grades if grades[k]!=first[k]]
            stats.update(disagreements=len(delta),disagreement_ids=delta)
            if delta:
                failures.append(f'{job} has {len(delta)} per-item grade disagreements')
    state = 'failed' if failures else ('qualified' if jobs==JOBS else 'incomplete')
    result = dict(state=state, manifest=sha(MANIFEST.read_bytes()), completed=results,
                  failures=failures, architecture='unchanged',
                  next_step='Step 3 data validation' if state=='qualified' else 'hold')
    write(OUT/'results.json',result)
    print(json.dumps(result,indent=2))
    return state


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    RAW.mkdir(exist_ok=True,parents=True)
    lock = (RAW.parent/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    status = OUT/'status.json'
    stage = 'input verification'
    def update(state):
        write(status,dict(stage=stage,state=state,time=now()))
        print(now(),stage,state,flush=True)
    if status.exists() and load(status)['state'] in ('failed','qualified'):
        print('Cycle closed.',load(status))
        return
    try:
        update('running')
        prepare()
        if '--prepare' in sys.argv:
            update('prepared')
            return
        stage = 'isolated MBPP grader controls'
        update('running')
        controls()
        done = []
        for job in JOBS:
            stage = job
            update('running')
            if not (OUT/(job+'.json')).exists():
                if job in ARMS:
                    if (RAW/job).exists():
                        raise ValueError('Incomplete export retained. No task retries.')
                    child(PY,'workflows',job,metal=True)
                    child(CLIENT,'audit',job)
                else:
                    if (RAW/(job+'.jsonl')).exists():
                        raise ValueError('Incomplete answers retained. No task retries.')
                    child(PY,'generate',job,metal=True)
                    child(GRADER if job.startswith('IFBench') else PY,'score',job)
            done.append(job)
            state = report(done)
            if state=='failed':
                update(state)
                return
        assert state=='qualified'
        update(state)
    except BaseException:
        update('blocked')
        raise


if __name__=='__main__':
    raise SystemExit('Qualification closed by protocols/phase4_override_directive.md. Use stage2_eval.py.')
