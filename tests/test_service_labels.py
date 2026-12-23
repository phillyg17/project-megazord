"""Label isolation and complete-pair invariants. No MLX or simulator required."""
from pathlib import Path
import json
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from service_labels import annotate, REPORT, PLAN, TASKS, VARIANTS
from phase4_queue import ARMS, ROOT, load, sha


class ServiceLabelsTest(unittest.TestCase):
    def test_label_only_search_results(self):
        routes = dict(services={'A':'gmail','B':'other'}, by_prompt={sha('test'):['gmail']})
        content = '{"results":[{"url":"B","id":2},{"url":"A","id":1}],"count":2}'
        messages = [
            dict(role='user',content='test'),
            dict(role='assistant',tool_calls=[
                dict(id='f',function=dict(name='api_fetch')),
                dict(id='s',function=dict(name='api_search'))]),
            dict(role='tool',tool_call_id='s',content=content),
            dict(role='tool',tool_call_id='f',content=content)]
        labelled = annotate(messages,routes)
        self.assertEqual(messages[2]['content'],content)
        self.assertEqual(labelled[3],messages[3])
        data = json.loads(labelled[2]['content'])
        self.assertEqual([e.pop('connection_status') for e in data['results']],['disconnected','connected'])
        self.assertEqual(json.dumps(data,separators=(',',':')),content)
        self.assertEqual(annotate(messages[:2],routes),messages[:2])
        with self.assertRaises(KeyError):
            annotate(messages,dict(routes,services={}))

    def test_plan(self):
        plan = load(PLAN)
        self.assertTrue(plan['diagnostic_only'])
        self.assertEqual(plan['tasks'],TASKS)
        self.assertEqual(plan['arms'],list(ARMS))
        self.assertEqual(plan['variants'],list(VARIANTS))
        self.assertEqual(len(set(TASKS)),6)
        for file,digest in plan['sources'].items():
            self.assertEqual(sha((ROOT/'scripts'/file).read_bytes()),digest)

    @unittest.skipUnless((REPORT/'audit.json').is_file(),'awaiting the complete paired audit')
    def test_pairs(self):
        report = load(REPORT/'audit.json')
        self.assertEqual(report['plan_sha256'],sha(PLAN.read_bytes()))
        self.assertEqual(report['source_sha256'],sha((ROOT/'scripts/audit_services.py').read_bytes()))
        comparisons = report['comparisons']
        self.assertEqual(len(comparisons['pairs']),18)
        self.assertEqual(sum(comparisons[k] for k in ('wins','losses','ties')),18)
        self.assertEqual({(p['arm'],p['task']) for p in comparisons['pairs']},
                         {(arm,task) for arm in ARMS for task in TASKS})
        for pair in comparisons['pairs']:
            a,b=[report['runs'][pair['arm']][v][pair['task']] for v in VARIANTS]
            self.assertEqual(a['first_prompt'],b['first_prompt'])
            self.assertEqual(a['first_response'],b['first_response'])
            self.assertEqual(pair['delta'],int(b['passed'])-int(a['passed']))
            for r in (a,b):
                self.assertLessEqual(r['read_then_pass'],r['source_read'] and r['passed'])
                self.assertLessEqual(r['disconnected'],r['fetches'])
                self.assertEqual(r['any_disconnected'],bool(r['disconnected']))
        for v in VARIANTS:
            rows=[r for a in ARMS for r in report['runs'][a][v].values()]
            for key,val in report['totals'][v].items():
                if key=='mean_credit':
                    self.assertAlmostEqual(val,sum(r['credit'] for r in rows)/len(rows))
                else:
                    self.assertEqual(val,len(rows) if key=='n' else sum(r[key] for r in rows))


if __name__=='__main__':
    unittest.main()
