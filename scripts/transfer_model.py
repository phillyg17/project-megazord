"""Apply a reversible intervention in memory, without modifying any checkpoint."""
from contextlib import ExitStack
import json
import math

import mlx.core as mx
import numpy as np

from compare import tensors
from patches import raw
from gate_data import ROOT,DATA,sha
from transfer_plan import targets,factors
from run_eval import load

def factor_cache(name,source,donor):
    lock=sha((ROOT/'checkpoints.json').read_bytes())
    dst=DATA/'factors'/(sha(lock+name+'-v1')+'.npz')
    if not dst.exists():
        dst.parent.mkdir(exist_ok=True)
        a=np.array(source.astype(mx.float32))
        delta=(donor.astype(np.uint32)<<16).view(np.float32)-a
        u,v=factors(delta,int(sha('mz3-v1|'+name)[:16],16))
        assert np.all(np.isfinite(u)) and np.all(np.isfinite(v))
        temp=dst.with_suffix('.part.npz')
        np.savez(temp,u=u,v=v)
        temp.replace(dst)
    with np.load(dst,allow_pickle=False) as f:
        return mx.array(f['u']),mx.array(f['v'])

def build(kind,allowed=None):
    m=load('it')
    if kind=='rebatched': return m
    entries=list(targets(kind,allowed))
    assert entries
    changed=0
    with ExitStack() as stack:
        bolt=tensors('bolt',stack)
        for i,name,shape in entries:
            parent=m.layers[i]
            path=name.removeprefix(f'model.language_model.layers.{i}.').split('.')
            for part in path[:-1]:
                parent=getattr(parent,part)
            key=path[-1]
            original=getattr(parent,key)
            donor=raw(bolt[name])
            assert donor.shape==shape and original.size==math.prod(shape)
            if kind.startswith('rank'):
                k=int(kind[4:])
                u,v=factor_cache(name,original,donor)
                delta=u[:,:k]@v[:k]
                dest=(original.astype(mx.float32)+delta).astype(mx.bfloat16)
                assert mx.all(mx.isfinite(dest)).item()
            else:
                dest=mx.array(donor).view(mx.bfloat16).reshape(original.shape)
                assert np.array_equal(np.array(dest.view(mx.uint16)).reshape(shape),donor)
            assert dest.shape==original.shape and dest.dtype==original.dtype
            setattr(parent,key,dest)
            mx.eval(getattr(parent,key))
            changed+=int(mx.sum(dest!=original).item())
    assert changed
    print(kind,len(entries),'tensors,',changed,'changed BF16 values',flush=True)
    return m
