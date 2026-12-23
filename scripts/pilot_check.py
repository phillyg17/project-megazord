"""Run the mutation and all repairs inside a fresh deny-by-default macOS process."""
import ast, contextlib, io, json, os, signal, sys
from pathlib import Path
assert sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode
sys.path.insert(0,str(Path(__file__).resolve().parent))
from isolated_check import restrict
import pilot_fixtures as pf
import importlib, itertools, operator, functools, math, collections, random, decimal, statistics
from fractions import Fraction

def run():
    task,stmt=json.load(sys.stdin)
    pkg=pf.library()
    tasks=list(pf.load_tasks())
    t=next(t for t in tasks if t['name']==task)
    module=importlib.import_module('more_itertools.'+t['module'])
    restrict()
    signal.alarm(4)
    if not isinstance(stmt,str) or not 0<len(stmt)<=256 or len(stmt.splitlines())!=1:
        return {'passed':False,'error':'Expected one statement on one line'}
    code=pf.change(t,stmt)
    try:
        tree=ast.parse(code)
        line=t['line']+1
        statements=[n for n in ast.walk(tree) if isinstance(n,ast.stmt) and n.lineno==line]
        if len(statements)!=1 or not isinstance(statements[0],(ast.Assign,ast.Return,ast.AugAssign,ast.Expr,ast.Raise)):
            raise ValueError('invalid statement')
        known={n.id for n in ast.walk(ast.parse(pf.change(t,pf.MARK))) if isinstance(n,ast.Name)}
        known.update(n.arg for n in ast.walk(tree) if isinstance(n,ast.arg))
        known.update(k for k in vars(module) if not k.startswith('__'))
        known.update('all any bool bytes chr dict divmod enumerate filter float frozenset int iter len list map max min next object ord pow range reversed round set slice sorted str sum tuple zip NotImplementedError'.split())
        for n in ast.walk(statements[0]):
            if isinstance(n,ast.Name) and (n.id.startswith('__') or (isinstance(n.ctx,ast.Load) and n.id not in known)):
                if not any(isinstance(v,ast.Name) and v.id==n.id and isinstance(v.ctx,ast.Store) for v in ast.walk(statements[0])):
                    raise ValueError('unsupported name')
            if isinstance(n,ast.Attribute) and n.attr.startswith('_'):
                raise ValueError('private attribute')
            if isinstance(n,(ast.Lambda,ast.NamedExpr,ast.Await,ast.YieldFrom)) and stmt!=pf.MARK:
                raise ValueError('unsupported syntax')
        exec(compile(tree,'library.py','exec'),vars(module))
        candidate=getattr(module,task)
        setattr(pkg,task,candidate)
        for m in ('more','recipes'):
            other=importlib.import_module('more_itertools.'+m)
            if hasattr(other,task):
                setattr(other,task,candidate)
        count,fail,log=pf.trial(t,code)
        if fail:
            return dict(passed=False,failed=fail,total=count,detail=log[:550])
        for peer in tasks:
            if peer['name']==task:continue
            n,f,_=pf.trial(peer,peer['source'])
            count+=n
            if f:return dict(passed=False,error='regression in '+peer['name'])
        return dict(passed=True,total=count)
    except Exception as e:
        return dict(passed=False,error=type(e).__name__)

with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
    result=run()
print(json.dumps(result))
