"""One immutable repository case. Preload trusted local Python packages, then deny all external access."""
import ast, contextlib, ctypes, importlib, io, json, os, resource, signal, socket, sys
from pathlib import Path
assert sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode and sys.platform=='darwin'
base=Path(__file__).resolve().parents[2]/'lfm3_long_context/.venv/lib/python3.14/site-packages'
sys.path.insert(0,str(base))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage1_repo import NX, SY
sys.path[:]=[p for p in sys.path if 'framework-mlx-base' not in p]


def cases(pkg,mode):
    if pkg=='networkx':
        import networkx as nx
        graphs=[nx.path_graph(5),nx.cycle_graph(4),nx.complete_graph(4),nx.star_graph(5),
                nx.wheel_graph(6),nx.barbell_graph(3,1)]
        if mode=='g, [0,1]':
            return [(g,[0,1]) for g in graphs]
        return [(g,) for g in graphs]
    choices={'positive':[(n,) for n in (7,10,81,132,202,1001,9669)],
             'rotation':[([1,3,4,7,9],n) for n in (1,-1,2,-3,7,12)],
             'small':[(i,) for i in (1,2,3,4,7,10)],
             'roots':[(16,2),(25,2),(26,2),(123,3),(125,3),(1000,3)],
             'seq':[(list(s),) for s in ('ab','abcba','abcd','aaa','xxzz','aabcaa')],
             'large':[(i,) for i in (2,5,16,101,125,250,10**35+8)],
             'nested':[([1,[2,[3]]],),([[],[4]],),([1],),([[1],[1]],),([[['x']]],)]}
    return choices[mode]


def isolate():
    for key,limit in [(resource.RLIMIT_CPU,6),(resource.RLIMIT_FSIZE,0),
                      (resource.RLIMIT_CORE,0),(resource.RLIMIT_NOFILE,32)]:
        resource.setrlimit(key,(limit,limit))
    lib=ctypes.CDLL('/usr/lib/libsandbox.dylib')
    err=ctypes.c_char_p()
    if lib.sandbox_init(b'(version 1)(deny default)',0,ctypes.byref(err)):
        raise RuntimeError('Seatbelt unavailable')
    try:
        open('/etc/hosts','rb')
    except PermissionError:
        pass
    else:
        raise RuntimeError('File sandbox failed')
    signal.alarm(6)


def run(req):
    specs=req['files']
    trials=[]
    for file,code in zip(specs,req['sources'],strict=True):
        pkg,sub=file['module'].split('.',1)
        name,mode=file['name'],file['mode']
        assert pkg in ('networkx','sympy') and (sub,name,mode) in (NX if pkg=='networkx' else SY)
        mod=importlib.import_module(file['module'])
        original=getattr(mod,name)
        args=cases(pkg,mode)
        expected=[original(*a) for a in args]
        trials.append((file,code,vars(mod).copy(),cases(pkg,mode),expected))
    isolate()
    errors=[]
    total=0
    for file,code,scope,inputs,expected in trials:
        name=file['name']
        try:
            exec(compile(code,file['path'],'exec'),scope)
            for j,(args,ref) in enumerate(zip(inputs,expected)):
                total+=1
                value=scope[name](*args)
                if value!=ref:
                    errors.append([name,j,'AssertionError'])
                    break
        except BaseException as e:
            errors.append([name,-1,type(e).__name__])
    return dict(passed=not errors,errors=errors,total=total)


request=json.load(sys.stdin)
key=request.pop('key')
with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
    verdict=run(request)
print(key+' '+json.dumps(verdict))
