"""Check paired control analysis without importing MLX or requiring raw transcripts."""
from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from phase4_queue import ARMS, OUT, ROOT, load, sha

BASE = OUT / 'workflow-diagnosis'
PAIRED = BASE / 'tool-control-v2'


class ToolControlTests(unittest.TestCase):
    def test_catalog_coverage(self):
        discovery = load(BASE / 'discovery.json')
        replay = load(BASE / 'audit.json')
        self.assertEqual(discovery['source_sha256'], sha((ROOT/'scripts/diagnose_discovery.py').read_bytes()))
        self.assertEqual(discovery['run_id'], replay['run_id'])
        for arm in ARMS:
            analysis = discovery['arms'][arm]
            ref = replay['arms'][arm]
            self.assertEqual(analysis['raw_sha256'], ref['raw_sha256'])
            self.assertEqual(set(analysis['rows']), {r['task'] for r in ref['rows']})
            counts = sum(map(Counter, analysis['rows'].values()), Counter())
            self.assertEqual(counts, analysis['totals'])
            self.assertEqual(counts['searches'], ref['call_names']['api_search'])
            self.assertLessEqual(counts['no_connected'], counts['searches'])
            self.assertLessEqual(counts['connected_in_top_50_only'], counts['no_connected'])
            self.assertEqual(counts['disconnected_fetches'], ref['tool_error_codes']['401'])
            self.assertLessEqual(counts['same_service_previously_shown'], counts['disconnected_fetches'])

    def test_complete_pairs(self):
        audit = load(PAIRED / 'audit.json')
        self.assertTrue(audit['diagnostic_only'])
        for field, script in [('source', 'audit_tool_control'), ('replay', 'diagnose_workflows'),
                              ('discovery', 'diagnose_discovery')]:
            self.assertEqual(audit[field+'_sha256'], sha((ROOT/f'scripts/{script}.py').read_bytes()))
        pairs = {(p['arm'], p['task']): p for p in audit['pairs']}
        self.assertEqual(len(pairs), 6)
        self.assertEqual(len(audit['pairs']), 6)
        for arm in ARMS:
            prompts = {}
            for variant in ('original', 'schema'):
                run = audit['runs'][arm][variant]
                export = load(PAIRED / variant / f'control-{arm}.json')
                self.assertEqual(export['raw_sha256'], run['raw_sha256'])
                self.assertFalse(export['harness_issues'])
                self.assertEqual(len(run['rows']), 2)
                for name, row in run['rows'].items():
                    pair = pairs[arm, name]
                    self.assertEqual(row['passed'], row['target_correct'])
                    self.assertEqual(row['passed'], pair[variant])
                    self.assertEqual(row['score'], float(row['passed']))
                    self.assertEqual(pair['change'], int(pair['schema']) - int(pair['original']))
                    self.assertEqual(row['tool_calls'], sum(row['tools'].values()))
                    self.assertEqual(row['discovery'].get('searches', 0), row['tools'].get('api_search', 0))
                    if variant == 'original':
                        prompts[name] = row['first_prompt_sha256']
                    else:
                        self.assertNotEqual(prompts[name], row['first_prompt_sha256'])


if __name__ == '__main__':
    unittest.main()
