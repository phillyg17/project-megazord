"""Host-controlled disposable source workspaces. No generated shell commands or filesystem paths."""
import ast, json, os, secrets, subprocess, tempfile
from pathlib import Path
from phase4_pilot import tool
from stage1_data import MARK, RISK
from qualify_phase4 import check_code, GRADER, digest

TOOLS=[tool('inspect_failure','Run the unmodified tests and inspect the incomplete source files.',{}),
       tool('replace_line','Replace the marked line in one file, rerun all tests and show failures.',
            {'file':{'type':'string','description':'The exact displayed file name.'},
             'statement':{'type':'string','description':'A single unindented Python statement.'}})]


def instruction(task):
    return (task['prompt']+'\nRestore the missing Python statement in each file. First call inspect_failure. '
            'Use replace_line once per file and correct any errors. The tester supplies indentation. '
            'Use one tool per turn without commentary. Stop when all tests pass.')


def files(task):
    if task['kind']=='repo':
        return task['files']
    return [dict(path='solution.py',name=task['entry'],description=task['prompt'],
                 source=task['code'],line=task['line'])]


def edit(file,stmt):
    src=file['source'].splitlines()
    i=file['line']
    src[i]=src[i][:len(src[i])-len(src[i].lstrip())]+stmt
    return '\n'.join(src)+'\n'


def allowed(file,stmt):
    if not isinstance(stmt,str) or not 1<=len(stmt)<=240 or len(stmt.splitlines())!=1 or RISK.search(stmt):
        return False
    try:
        node,=ast.parse(stmt).body
        ast.parse(edit(file,stmt))
    except (ValueError,SyntaxError):
        return False
    if not isinstance(node,(ast.Return,ast.Assign,ast.AugAssign)):
        return False
    if file['path']!='solution.py' and not isinstance(node,ast.Return):
        return False
    for n in ast.walk(node):
        if isinstance(n,ast.Attribute) and (n.attr.startswith('__') or n.attr==file['name']):
            return False
        if isinstance(n,ast.Name) and (n.id.startswith('__') or n.id in ('eval','exec','globals','locals','open','getattr','compile','vars','breakpoint')):
            return False
        if isinstance(n,(ast.NamedExpr,ast.Await,ast.Yield,ast.YieldFrom)):
            return False
    return True


def repo_grade(task,sources,folder):
    key=secrets.token_hex(16)
    payload=json.dumps(dict(key=key,files=files(task),sources=sources))
    try:
        proc=subprocess.run([str(GRADER),'-IBS',str(Path(__file__).with_name('stage1_repo_worker.py').resolve())],
            cwd=folder,env={'LANG':'en_US.UTF-8'},input=payload,text=True,capture_output=True,timeout=15)
    except subprocess.TimeoutExpired:
        return dict(passed=False,error='timeout')
    if proc.returncode in (-9,-14,-24):
        return dict(passed=False,error='resource limit')
    if proc.returncode or not proc.stdout.startswith(key+' '):
        raise RuntimeError('Repository isolation or grader failure '+proc.stderr[-750:])
    return json.loads(proc.stdout[len(key)+1:])


def execute(task,changes):
    # Recreate the exact snapshot for every action. A candidate cannot write tests or other files.
    with tempfile.TemporaryDirectory() as name:
        folder=Path(name)
        records=files(task)
        tests=folder/'tests.json'
        tests.write_text(json.dumps(task.get('test') or [f['mode'] for f in records]))
        tests.chmod(0o400)
        before=tests.read_bytes()
        paths=[]
        for f in records:
            path=folder/f['path']
            assert folder in path.resolve().parents
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(edit(f,changes.get(f['path'],MARK)))
            paths.append(path)
        sources=[path.read_text() for path in paths]
        if task['kind']=='repo':
            verdict=repo_grade(task,sources,folder)
        else:
            status=check_code(task,sources[0])
            verdict=dict(passed=status=='pass',status=status)
        assert tests.read_bytes()==before
        return verdict


def action(task,fn,changes,turn):
    args=fn['arguments']
    fs={f['path']:f for f in files(task)}
    if turn==0 and fn['name']=='inspect_failure' and args=={}:
        initial=execute(task,{})
        if initial['passed']:
            raise ValueError('No initial failure')
        if task['kind']=='repo':
            if len(initial.get('errors',[]))!=2 or any(e[2]!='NotImplementedError' for e in initial['errors']):
                raise RuntimeError('Repository target not exercised: '+task['id']+' '+str(initial))
        elif initial['status']!='NotImplementedError':
            raise ValueError('Mutation did not fail at target')
        return dict(files={k:dict(code=edit(f,MARK),description=f['description']) for k,f in fs.items()},
                    failure=initial,passed=False)
    if turn>0 and fn['name']=='replace_line' and isinstance(args,dict) and set(args)=={'file','statement'}:
        path=args['file']
        if isinstance(path,str) and path in fs and isinstance(args['statement'],str):
            stmt=args['statement'].strip()
            if allowed(fs[path],stmt):
                changes[path]=stmt
                return execute(task,changes)
    raise ValueError('Invalid action')


def rollout(task,respond):
    messages=[dict(role='user',content=instruction(task))]
    changes={}
    events=[]
    for turn in range(6):
        fn=respond(messages)
        if not fn:
            raise ValueError('Missing tool call')
        result=action(task,fn,changes,turn)
        events.append(dict(function=fn,observation=digest(result)))
        call=dict(id='call_'+str(turn),type='function',function=fn)
        messages.extend([dict(role='assistant',content='',tool_calls=[call]),
            dict(role='tool',name=fn['name'],tool_call_id=call['id'],content=json.dumps(result))])
        if result['passed']:
            fresh={}
            for j,event in enumerate(events):
                replay=action(task,event['function'],fresh,j)
                if digest(replay)!=event['observation']:
                    raise ValueError('Replay discrepancy')
            if not replay['passed'] or fresh!=changes or len(fresh)!=len(files(task)):
                raise ValueError('Incomplete replay')
            return messages,events
    raise ValueError('Unsolved after turn limit')
