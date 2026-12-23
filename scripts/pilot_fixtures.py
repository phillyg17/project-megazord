"""Pilot-only function restoration from the installed more-itertools 10.8.0 doctests."""
import ast, doctest, hashlib, importlib, io, json, random, sys, sysconfig, tokenize
from pathlib import Path
from gate_data import ROOT,sha

VENDOR=Path(sysconfig.get_path('purelib'))/'setuptools/_vendor'
PKG=VENDOR/'more_itertools'
OUT=ROOT/'reports/phase4/prechecks'
LOCK=OUT/'pilot_tasks.json'
MARK='raise NotImplementedError("missing line")'

def library():
    sys.path.insert(0,str(VENDOR))
    import more_itertools as pkg
    assert pkg.__version__=='10.8.0' and Path(pkg.__file__).resolve().parent==PKG.resolve()
    return pkg

def candidates():
    pkg=library()
    for module in ('more','recipes'):
        file=PKG/(module+'.py')
        src=file.read_text()
        lines=src.splitlines()
        mod=importlib.import_module('more_itertools.'+module)
        for f in ast.parse(src).body:
            if not isinstance(f,ast.FunctionDef) or f.decorator_list or f.name.startswith('_'):continue
            name=f.name
            if not hasattr(mod,name) or getattr(mod,name).__module__!=mod.__name__: continue
            doc=ast.get_docstring(f) or ''
            if len(doc)>2400 or len(f.body)<2 or not isinstance(f.body[0],ast.Expr): continue
            if any(word in doc for word in ['import more_itertools','import recipes','import more','random.','sleep(','# doctest: +SKIP']):continue
            source='\n'.join(lines[f.lineno-1:f.end_lineno])
            if len(source)>3100:continue
            choices=[]
            for node in ast.walk(f):
                if not isinstance(node,(ast.Assign,ast.Return,ast.AugAssign,ast.Expr)): continue
                if isinstance(node,ast.Expr) and not isinstance(node.value,(ast.Yield,ast.YieldFrom,ast.Call)): continue
                if node.lineno!=node.end_lineno or node.lineno<=f.body[0].end_lineno: continue
                row=lines[node.lineno-1]
                if row[:node.col_offset].strip() or len(row)>130 or len(row.strip())<6:continue
                if row[node.end_col_offset:].strip() and not row[node.end_col_offset:].strip().startswith('#'): continue
                choices.append((node.lineno-f.lineno,node.col_offset))
            if not choices: continue
            tests=doctest.DocTestParser().get_examples(doc)
            if not tests or not any(name+'(' in t.source and t.want for t in tests):continue
            yield dict(module=module,name=name,source=source,doc=doc,choices=choices)

def change(t,stmt):
    lines=t['source'].splitlines()
    lines[t['line']]=' '*t['indent']+stmt
    return '\n'.join(lines)

def trial(t,source):
    pkg=library()
    mod=importlib.import_module('more_itertools.'+t['module'])
    scope={**vars(mod)}
    name=t['name']
    exec(compile(source,'library.py','exec'),scope)
    tests=doctest.DocTestParser().get_doctest(t['doc'],{**vars(pkg),name:scope[name]},name,'tests.txt',0)
    runner=doctest.DocTestRunner(optionflags=doctest.ELLIPSIS|doctest.NORMALIZE_WHITESPACE)
    output=io.StringIO()
    random.seed(41219)
    result=runner.run(tests,out=output.write)
    return result.attempted,result.failed,output.getvalue()

def load_tasks():
    lock=json.loads(LOCK.read_text())
    assert lock['files']==hashes()
    lookup={t['name']:t for t in candidates()}
    for r in lock['tasks']:
        t={**lookup[r['name']],**r}
        assert sha(t['source'])==r['source_sha256']
        yield t

def hashes():
    return {p.name:sha(p.read_bytes()) for p in sorted(PKG.glob('*.py'))}

def freeze():
    rows=[]
    for t in sorted(candidates(),key=lambda t:sha('pilot-v1:'+t['name'])):
        count,fail,_=trial(t,t['source'])
        if fail:continue
        for line,indent in sorted(t['choices'],key=lambda pair:sha(t['name']+str(pair))):
            t.update(line=line,indent=indent)
            try:
                _,failed,log=trial(t,change(t,MARK))
            except SyntaxError:
                continue
            if failed and 'NotImplementedError: missing line' in log:
                rows.append(dict(name=t['name'],module=t['module'],line=line,indent=indent,
                                 source_sha256=sha(t['source']),tests=count,initial_failures=failed))
                break
    print(len(rows),'usable functions',flush=True)
    assert len(rows)>=50
    record=dict(source='more-itertools 10.8.0, vendored by setuptools',license='MIT',files=hashes(),
                split='pilot only; exclude this entire package from training, dev, and held-out repair',
                tasks=rows[:50])
    if LOCK.exists(): assert json.loads(LOCK.read_text())==record
    else: LOCK.write_text(json.dumps(record,indent=2)+'\n')

if __name__=='__main__':
    freeze()
