"""One matched, deterministic epoch, frozen BF16 Gemma base. Only adapter weights are saved."""
import json, math, sys, time
from pathlib import Path
from stage2_eval import RAW, OUT, SEED
from stage1_data import RAW as TRAIN, REPORT, checksum
from phase4_queue import load, write, now
from qualify_phase4 import digest, save_fixed

ARMS=('C0','A1','A2')
POLICY=dict(optimizer='AdamW',learning_rate=1e-5,weight_decay=0.,betas=[0.9,0.999],eps=1e-8,
            schedule='constant',epochs=1,checkpoint='last',max_tokens=2048,batch=1,seed=SEED,
            selection=['development single passes','development repair passes','lower development latency per token','A1'],
            path='A',vs_B0=8,vs_C0=6,alpha=0.05,resource_workload='MBPP')


def model(arm):
    from run_eval import load as base, mx
    from phase4_arch import attach,COUNTS
    from mlx.utils import tree_flatten
    mx.random.seed(SEED)
    m=base('it')
    if arm!='B0':
        lm=attach(m.language_model,arm)
        params=dict(tree_flatten(lm.trainable_parameters()))
        assert sum(t.size for t in params.values())==COUNTS[arm]
        assert all(t.dtype==mx.float32 and k.rsplit('.',1)[1] in ('left','output','down','gate','up','router')
                   for k,t in params.items())
    return m


def parameters(m):
    from mlx.utils import tree_flatten
    return dict(tree_flatten(m.language_model.trainable_parameters()))


def restore(m,path):
    import mlx.core as mx
    params=parameters(m)
    saved=mx.load(str(path))
    assert saved.keys()==params.keys()
    assert all(saved[k].shape==v.shape and saved[k].dtype==v.dtype for k,v in params.items())
    m.language_model.load_weights(list(saved.items()),strict=False)
    mx.eval(m.language_model.parameters())
    assert all(mx.array_equal(v,saved[k]).item() for k,v in parameters(m).items())


def trained(arm):
    m=model(arm)
    if arm!='B0':
        path=RAW/(arm+'.safetensors')
        meta=load(OUT/(arm+'-training.json'))
        assert meta['sha256']==checksum(path) and meta['policy']==POLICY
        assert meta['stream']==checksum(TRAIN/'stream.json')
        restore(m,path)
    return m


def train(arm):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten,tree_unflatten
    from phase4_arch import COUNTS
    assert arm in ARMS
    manifest=load(REPORT)
    stream=load(TRAIN/'stream.json')
    sig=checksum(TRAIN/'stream.json')
    assert manifest['status']=='locked' and sig==manifest['stream_sha256']
    assert stream==manifest['stream'] and len(stream)==2500
    save_fixed(OUT/'training-policy.json',dict(stream=sig,policy=POLICY,parameters=COUNTS))
    destination=RAW/(arm+'.safetensors')
    report=OUT/(arm+'-training.json')
    if report.exists():
        assert load(report)['stream']==sig and load(report)['sha256']==checksum(destination)
        return
    mx.set_cache_limit(2*1024**3)
    m=model(arm)
    lm=m.language_model
    opt=optim.AdamW(learning_rate=POLICY['learning_rate'],weight_decay=0.,betas=POLICY['betas'],eps=POLICY['eps'])
    def loss(x,mask):
        logits=lm(x[:,:-1])
        ce=nn.losses.cross_entropy(logits.astype(mx.float32),x[:,1:],reduction='none')
        return (ce*mask[:,1:]).sum()/mask[:,1:].sum()
    grad=nn.value_and_grad(lm,loss)
    cursor=RAW/(arm+'-resume.json')
    start=0
    metrics=[]
    if cursor.exists():
        prior=load(cursor)
        assert prior['stream']==sig and prior['policy']==POLICY
        start=prior['completed']
        metrics=prior['metrics']
        folder=RAW/(arm+'-'+str(start))
        for file,h in prior['files'].items():
            assert checksum(folder/file)==h
        restore(m,folder/'model.safetensors')
        opt.state=tree_unflatten(list(mx.load(str(folder/'optimizer.safetensors')).items()))
    for i,r in enumerate(stream[start:],start+1):
        path=TRAIN/'verified'/(digest(r['id'])+'.json')
        assert checksum(path)==r['sha256']
        sample=load(path)
        assert len(sample['tokens'])==len(sample['mask'])==r['tokens']<=2048
        assert sum(sample['mask'])==r['targets']>0 and set(sample['mask'])=={0,1}
        x=mx.array([sample['tokens']])
        mask=mx.array([sample['mask']],dtype=mx.float32)
        mx.reset_peak_memory()
        then=time.monotonic()
        value,grads=grad(x,mask)
        opt.update(lm,grads)
        mx.eval(value,lm.trainable_parameters(),opt.state)
        if not math.isfinite(value.item()):
            raise RuntimeError(f'Nonfinite training loss {arm} {i}')
        metrics.append(dict(loss=value.item(),seconds=time.monotonic()-then,peak_bytes=mx.get_peak_memory()))
        del value,grads
        if i%25==0 or i==1:
            print(now(),arm,i,'/',len(stream),'loss',round(metrics[-1]['loss'],4),flush=True)
        if i%100==0:
            folder=RAW/(arm+'-'+str(i))
            folder.mkdir(exist_ok=True)
            mx.save_safetensors(str(folder/'model.safetensors'),parameters(m))
            mx.save_safetensors(str(folder/'optimizer.safetensors'),dict(tree_flatten(opt.state)))
            write(cursor,dict(completed=i,metrics=metrics,stream=sig,policy=POLICY,
                    files={p.name:checksum(p) for p in folder.glob('*.safetensors')}))
            if i>=200:
                older=RAW/(arm+'-'+str(i-100))
                for file in ('model.safetensors','optimizer.safetensors'):
                    (older/file).unlink(missing_ok=True)
            mx.clear_cache()
    assert len(metrics)==len(stream)
    assert all(mx.all(mx.isfinite(v)).item() for v in parameters(m).values())
    mx.save_safetensors(str(destination),parameters(m))
    write(report,dict(arm=arm,steps=len(stream),tokens=manifest['training_tokens'],loss_tokens=manifest['loss_tokens'],
                      stream=sig,sha256=checksum(destination),policy=POLICY,trainable=COUNTS[arm],
                      peak_GB=max(t['peak_bytes'] for t in metrics)/1e9,seconds=sum(t['seconds'] for t in metrics),
                      metrics=metrics))


if __name__=='__main__':
    train(sys.argv[1])
