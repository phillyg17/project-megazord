"""Build Phase 4 decoder interventions from the Phase 1 tensor inventory."""
import csv
from gate_data import ROOT, sha

COARSE=['attention','mlp','global','sliding','early','middle','late','rank8','rank16']
BLOCKS={k:list(range(14*i,14*(i+1))) for i,k in enumerate(['early','middle','late'])}

def targets(kind,allowed=None):
    assert kind in COARSE
    with (ROOT/'reports/phase1/tensors.csv').open() as f:
        for row in csv.DictReader(f):
            group=row['group']
            if row['layer']=='' or group=='unused_kv': continue
            i=int(row['layer'])
            if allowed is not None and i not in allowed: continue
            name=row['tensor']
            assert name.startswith(f'model.language_model.layers.{i}.')
            if kind=='attention' and '.self_attn.' not in name: continue
            if kind=='mlp' and '.mlp.' not in name: continue
            if kind=='global' and row['attention']!='full_attention': continue
            if kind=='sliding' and row['attention']!='sliding_attention': continue
            if kind in BLOCKS and i not in BLOCKS[kind]: continue
            if kind.startswith('rank') and not group.startswith(('mlp.','self_attn.')): continue
            yield i,name,tuple(map(int,row['shape'].split('x'))) if row['shape'] else ()

def factors(delta,seed):
    import numpy as np
    # One rank-32 basis for both nested approximations, two power iterations.
    rng=np.random.default_rng(seed)
    omega=rng.standard_normal((delta.shape[1],32),dtype=np.float32)
    def orthogonal(x):
        return np.linalg.qr(x,mode='reduced')[0]
    q=orthogonal(delta@omega)
    for _ in range(2):
        q=orthogonal(delta@orthogonal(delta.T@q))
    u,s,vt=np.linalg.svd(q.T@delta,full_matrices=False)
    return (q@u[:,:16])*s[:16],vt[:16]

def selection(controls,results):
    # Secondary key breaks ties on lower disruption, then preserves insertion order.
    threshold=max(v['net'] for v in controls)
    return max((k for k,v in results.items() if v['net']>threshold),
               key=lambda k:(results[k]['net'],-results[k]['losses']),default=None)
