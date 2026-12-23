"""One HumanEval submission per process. Fail closed if Seatbelt cannot be applied."""
import ctypes, sys, os, json, resource, socket, signal, secrets
from pathlib import Path
import hashlib, typing, math, functools, itertools, random, re, decimal, collections, fractions
import string, copy, statistics, operator, bisect, heapq, dataclasses, pprint

def restrict():
    if sys.platform!='darwin' or not sys.flags.isolated or not sys.flags.no_site:
        raise RuntimeError('Requires macOS and isolated Python -IBS')
    std = Path(os.__file__).resolve().parent
    assert str(std).startswith('/opt/homebrew/Cellar/python@')
    profile = f"""(version 1)
    (deny default)
    (allow file-read* file-map-executable
      (subpath "{std}")
      (subpath "/usr/lib")
      (subpath "/System/Library")
      (literal "/dev/urandom"))"""
    for key,limit in [(resource.RLIMIT_CPU,3),(resource.RLIMIT_FSIZE,0),
                       (resource.RLIMIT_CORE,0),(resource.RLIMIT_NOFILE,32)]:
        resource.setrlimit(key,(limit,limit))
    sb=ctypes.CDLL('/usr/lib/libsandbox.dylib')
    err=ctypes.c_char_p()
    if sb.sandbox_init(profile.encode(),0,ctypes.byref(err)):
        raise RuntimeError(f'sandbox unavailable {err.value}')
    def loopback():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(('127.0.0.1',0))
    for attempt in (lambda:open('/etc/hosts','rb'),loopback):
        try:
            attempt()
        except PermissionError:
            continue
        raise RuntimeError('Isolation check failed')

def main():
    restrict()
    request=json.load(sys.stdin)
    proof=request.pop('proof')
    entry=request['entry']
    test=request['test']
    code=request['code']
    signal.alarm(4)
    try:
        scope={'__name__':'candidate'}
        random.seed(42)
        exec(compile(request['prefix'],'<prompt>','exec'),scope)
        exec(compile(code,'<candidate>','exec'),scope)
        candidate=scope[entry]
        checks=scope.copy()
        exec(compile(test,'<test>','exec'),checks)
        checks['check'](candidate)
    except BaseException as e:
        outcome=type(e).__name__
    else:
        outcome='pass'
    sys.stdout.write('\n'+proof+' '+outcome+'\n')
    sys.stdout.flush()

if __name__=='__main__':
    main()
