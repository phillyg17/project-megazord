import sys,unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from gate_data import inventory, FILES
from score_gate import final_answer,qualifies,discovery
from score_eval import paired
from transfer_plan import targets,factors,selection

class Gate(unittest.TestCase):
    def test_final(self):
        self.assertEqual(final_answer('<|channel>thought\nexample<channel|>OK','stop'),'OK')
        self.assertEqual(final_answer(' OK\n','stop'),'OK')
        self.assertEqual(final_answer('<|channel>thought\nexample','stop'),'')
        self.assertEqual(final_answer('OK','length'),'')
        self.assertEqual(final_answer('example<channel|>OK','stop'),'')

    def test_qualification(self):
        a={i:False for i in range(300)}
        for hits,expected in [(29,False),(30,True)]:
            self.assertEqual(qualifies(paired(a,{i:i<hits for i in a}),300),expected)
        self.assertFalse(qualifies({'net':30,'exact_two_sided_p':0.01},300))

    def test_sets(self):
        group=lambda k:{n for i,n,s in targets(k)}
        a,b=group('global'),group('sliding')
        self.assertFalse(a&b)
        self.assertEqual(a|b,group('early')|group('middle')|group('late'))
        self.assertEqual(group('rank8'),group('rank16'))
        self.assertEqual(len(group('rank16')),258)
        self.assertTrue(group('rank8')<=group('attention')|group('mlp'))
        self.assertEqual(len({i for i,_,_ in targets('global')}),7)

    def test_rank(self):
        rng=np.random.default_rng(21)
        a=(rng.normal(size=(66,8))@rng.normal(size=(8,48))).astype('float32')
        u,v=factors(a,42)
        self.assertLess(np.linalg.norm(a-u[:,:8]@v[:8])/np.linalg.norm(a),1.e-5)

    def test_controls(self):
        controls=[{'net':0},{'net':1}]
        r={'first':dict(net=1,losses=1)}
        self.assertIsNone(selection(controls,r))
        r.update(second=dict(net=2,losses=3),third=dict(net=2,losses=2))
        self.assertEqual(selection(controls,r),'third')

    def test_discovery(self):
        for suite,(_,n) in FILES.items():
            tasks={k:r for k,r in inventory().items() if r['suite']==suite}
            self.assertEqual(sum(r['split']=='confirmation' for r in tasks.values()),n//3)
            a={k:dict(pass_=int(i%2)) for i,k in enumerate(tasks)}
            b={k:dict(pass_=int((i//2)%2)) for i,k in enumerate(tasks)}
            groups=discovery(tasks,a,b,'pass_')
            ids=[k for v in groups.values() for k in v]
            self.assertTrue(all(tasks[k]['split']=='discovery' for k in ids))
            self.assertEqual(len(ids),len(set(ids)))
