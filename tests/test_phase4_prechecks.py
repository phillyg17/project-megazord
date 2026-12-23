"""Fixture integrity, deterministic prompts, tool serialization, and fail-closed checks."""
import json, os, sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import phase4_pilot as pilot

class PilotTest(unittest.TestCase):
    def test_aborts_override_clean_error_count(self):
        from phase4_queue import automation_issues
        export={'summary':{'aborted_tasks':['t1'],'tasks_with_errors':0},
                'tasks':[{'name':'t1'},{'name':'t2'}]}
        self.assertEqual(automation_issues(export),['t1'])
        export['summary']['aborted_tasks']=[]
        self.assertEqual(automation_issues(export),[])
    def test_controls(self):
        tasks=json.loads(pilot.LOCK.read_text())['tasks']
        controls=json.loads((pilot.OUT/'pilot_controls.json').read_text())
        self.assertEqual(50,len(set(t['name'] for t in tasks)))
        self.assertEqual(pilot.sha(pilot.LOCK.read_bytes()),controls['tasks_sha256'])
        self.assertEqual(pilot.sha(pilot.CHECK.read_bytes()),controls['checker_sha256'])
        self.assertEqual(controls['tests'],sum(t['tests'] for t in tasks))
        for t in tasks:
            r=controls['rows'][t['name']]
            self.assertGreater(r['broken_failed'],0)
            self.assertTrue(r['restored_passed'] and r['valid'])

    def test_invalid_tool(self):
        for name,arguments,seen in [('read_file',{'path':'x'},False),('replace_line',{'statement':'return 2'},False),
                                    ('replace_line',{'statement':'return 2\npass'},True)]:
            _,valid=pilot.act({},dict(name=name,arguments=arguments),seen)
            self.assertFalse(valid)

    @unittest.skipUnless(os.getenv('MEGAZORD_SANDBOX_TEST')=='1','requires independent Seatbelt sandbox')
    def test_clean_replay(self):
        t=next(t for t in pilot.load_tasks() if t['name']=='take')
        fn=dict(name='inspect_failure',arguments={})
        first,ok=pilot.act(t,fn,False)
        self.assertTrue(ok)
        self.assertGreater(first['failure']['failed'],0)
        fix=dict(name='replace_line',arguments={'statement':t['source'].splitlines()[t['line']].strip()})
        self.assertTrue(pilot.act(t,fix,True)[0]['passed'])
        self.assertEqual(first,pilot.act(t,fn,False)[0])

@unittest.skipUnless(os.getenv('MEGAZORD_MLX_TEST')=='1','requires MLX runtime')
class RuntimeTest(unittest.TestCase):
    def test_batch_routing_and_limits(self):
        from types import SimpleNamespace
        from concurrent.futures import Future
        from unittest.mock import patch
        import phase4_batched as b
        class FakeGenerator:
            def __init__(self,*args,**kwargs):
                self.limits=[]
            def insert(self,rows,limits):
                self.limits.extend(limits)
                return [len(self.limits)]
            def next(self):
                return [],[SimpleNamespace(uid=2,token=106,finish_reason='stop'),
                           SimpleNamespace(uid=1,token=b.ab.encode('A')[0],finish_reason='length')]
        decoder=SimpleNamespace(arm='it',head=SimpleNamespace(layers=[],make_cache=None))
        with patch.object(b,'BatchGenerator',FakeGenerator):
            engine=b.Engine(decoder)
        first,second,duplicate,overflow,replay=[Future() for _ in range(5)]
        body=dict(messages=[dict(role='user',content='test')])
        with patch.object(b.ab,'render',side_effect=[[1]*(b.ab.WINDOW-1),[2],[2],[3]*b.ab.WINDOW,[2]]):
            for f in [first,second,duplicate,overflow]:
                engine.add(body,f)
            engine.step()
            engine.add(body,replay)
        self.assertEqual(engine.gen.limits,[1,b.ab.CAP])
        self.assertIsInstance(overflow.exception(timeout=0),OverflowError)
        self.assertIs(second.result(timeout=0)[0],duplicate.result(timeout=0)[0])
        self.assertIs(second.result()[0],replay.result(timeout=0)[0])
        self.assertTrue(second.result()[1]['empty'])
        self.assertEqual(second.result()[1]['stop_id'],106)
        self.assertEqual(first.result(timeout=0)[1]['finish'],'length')
        self.assertFalse(first.result()[1]['empty'])
        self.assertEqual(first.result()[0]['usage']['total_tokens'],b.ab.WINDOW)
        self.assertFalse(engine.pending or engine.jobs)

    def test_bolt_mixed_turn_order(self):
        from phase4_automation import render,tok,THOUGHT
        msgs=[dict(role='user',content='Show label'),
              dict(role='assistant',content='Looking.',tool_calls=[dict(id='u',type='function',
                   function=dict(name='lookup',arguments='{}'))]),
              dict(role='tool',tool_call_id='u',content='XYZ')]
        text=tok.decode(render(msgs,[]),skip_special_tokens=False)
        self.assertIn('<|think|>',text)
        self.assertLess(text.index('Looking.'),text.index('<|tool_call>'))
        self.assertTrue(text.endswith('<tool_response|>'+THOUGHT))

    def test_thinking_boundary(self):
        from phase4_automation import encode,visible_output,THOUGHT,END_THOUGHT
        for prefilled in (True,False):
            prefix='' if prefilled else THOUGHT
            hidden=encode(prefix+'internal')
            self.assertEqual(visible_output(hidden,prefilled),('',len(hidden),True))
            emitted=encode(prefix+'internal'+END_THOUGHT+'XYZ')
            text,n,open_channel=visible_output(emitted,prefilled)
            self.assertEqual(text,'XYZ')
            self.assertGreater(n,0)
            self.assertFalse(open_channel)

    def test_render(self):
        from phase4_automation import parse,render
        m=parse('<|tool_call>call:lookup_bin{number:47}<tool_call|>')
        f=m['tool_calls'][0]['function']
        self.assertEqual(json.loads(f['arguments']),{'number':47})
        basic=[dict(role='user',content='Look up bin 47.')]
        prefix=render(basic,[])
        rendered=render(basic+[m,dict(role='tool',tool_call_id=m['tool_calls'][0]['id'],content='test')],[])
        self.assertEqual(prefix,rendered[:len(prefix)])
        for k,v in [('inspect_failure',{}),('replace_line',dict(statement='return "x"'))]:
            self.assertTrue(pilot.translate(dict(type='function',id='123',function=dict(name=k,arguments=v))))

    def test_ledgers(self):
        from phase4_context import cases,LENGTHS,CAP,tok
        for size in LENGTHS:
            rows=list(cases(size))
            self.assertEqual(len(rows),4)
            self.assertEqual(len(set(r['sha256'] for r in rows)),4)
            self.assertEqual(rows[-1]['expected'],[rows[i]['expected'][0] for i in [2,0,1]])
            for row in rows:
                self.assertEqual(len(row['prefix'])+len(row['suffix'])+CAP,size)
                for start,expected in zip(row['token_positions'],row['expected']):
                    line=tok.decode(row['prefix'][start:start+24]).splitlines()[0]
                    self.assertEqual(line.split()[-1],expected)
                    self.assertIn(line.split()[1],tok.decode(row['suffix']))
if __name__=='__main__':unittest.main()
