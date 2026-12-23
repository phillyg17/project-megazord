"""Local hardware integration checks. No gradient step is saved."""
import json, math, os, sys, time, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
OUT=ROOT/'reports/phase4/prechecks'
N=2048

@unittest.skipUnless(os.getenv('MEGAZORD_HARDWARE')=='1','requires real BF16 checkpoint and Metal')
class GraphTest(unittest.TestCase):
    def test_forward_and_gradients(self):
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_flatten
        from run_eval import load, encode
        from phase4_arch import attach, COUNTS
        arm=os.environ['ARM']
        mx.random.seed(41219)
        mx.set_cache_limit(2*1024**3)
        m=load('it').language_model
        tokens=encode('The quick brown fox jumps over the lazy dog.\n')
        def observe():
            cache=m.make_cache()
            pre=m(mx.array([[2]+tokens]),cache=cache)
            mx.eval(pre,[c.state for c in cache])
            dec=m(mx.array([[tokens[0]]]),cache=cache)
            mx.eval(dec)
            self.assertTrue(all(c.offset==len(tokens)+2 for c in cache))
            return pre,dec
        b=observe()
        attach(m,arm)
        params=dict(tree_flatten(m.trainable_parameters()))
        count=sum(t.size for t in params.values())
        self.assertEqual(count,COUNTS[arm])
        self.assertTrue(all(k.split('.')[-1] in ('output','left','gate','up','router','down') for k in params))
        diffs=[mx.max(mx.abs(x-y)).item() for x,y in zip(b,observe())]
        self.assertEqual(diffs,[0.,0.])
        print(arm,'initial parity',diffs,count,flush=True)
        del b
        data=mx.array([[2]+(tokens*N)[:N]])
        def loss():
            logits=m(data[:,:-1])
            return nn.losses.cross_entropy(logits.astype(mx.float32),data[:,1:],reduction='mean')
        grad_fn=nn.value_and_grad(m,loss)
        opt=optim.AdamW(learning_rate=1e-5,weight_decay=0.)
        steps=[]
        for i in [1,2]:
            mx.clear_cache()
            mx.reset_peak_memory()
            start=time.monotonic()
            value,grads=grad_fn()
            opt.update(m,grads)
            mx.eval(value,grads,m.trainable_parameters(),opt.state)
            seconds=time.monotonic()-start
            peak=mx.get_peak_memory()/1e9
            maxima={name:mx.max(mx.abs(g)) for name,g in tree_flatten(grads)}
            mx.eval(maxima)
            maxima={k:v.item() for k,v in maxima.items()}
            self.assertTrue(math.isfinite(value.item()))
            self.assertEqual(params.keys(),maxima.keys())
            for k,v in maxima.items():
                self.assertTrue(math.isfinite(v),k)
                if i==2 or k.endswith('.output'):
                    self.assertGreater(v,0.,k)
                else:
                    self.assertEqual(v,0.,k)
            steps.append(dict(step=i,seconds=seconds,peak_mlx_GB=peak,loss=value.item(),max_abs_grad=maxima))
            print(arm,i,value.item(),seconds,peak,flush=True)
            del grads
        report=dict(arm=arm,tokens=N,batch=1,seed=41219,optimizer='AdamW',lr=1e-5,weight_decay=0.,
                    trainable=count,prefill_max_diff=diffs[0],cached_max_diff=diffs[1],steps=steps)
        OUT.mkdir(parents=True,exist_ok=True)
        (OUT/f'graph-{arm}.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    unittest.main()
