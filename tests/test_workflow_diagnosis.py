"""Offline checks for the archived v2 workflow analysis. No live inference."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from phase4_queue import ARMS, AUTO_OUT, OUT, ROOT, RUN_ID, load, sha


class WorkflowAudit(unittest.TestCase):
    def test_evidence(self):
        folder = OUT / 'workflow-diagnosis'
        audit = load(folder / 'audit.json')
        prompts = load(folder / 'prompts.json')
        for data, source in [(audit, 'diagnose_workflows.py'), (prompts, 'diagnose_prompts.py')]:
            self.assertEqual(data['source_sha256'], sha((ROOT / 'scripts' / source).read_bytes()))
            self.assertEqual(data['run_id'], RUN_ID)
            self.assertTrue(data['diagnostic_only'])
            self.assertEqual(set(data['arms']), set(ARMS))
        self.assertEqual([(c['before'], c['after']) for c in audit['write_controls']], [(0, 1)] * 2)
        for arm in ARMS:
            replay = audit['arms'][arm]
            turns = prompts['arms'][arm]
            summary = load(AUTO_OUT / f'automation-{arm}.json')
            self.assertEqual(summary['raw_sha256'], replay['raw_sha256'])
            self.assertEqual(summary['config']['template'], prompts['template_sha256'])
            self.assertEqual(len({r['task'] for r in replay['rows']}), 30)
            self.assertEqual(replay['matching_scores'], 30)
            self.assertEqual(replay['matching_assertion_results'], 30)
            self.assertEqual(replay['observations_with_stable_differences'], 0)
            self.assertEqual(replay['end_states_with_stable_differences'], 0)
            self.assertEqual(replay['calls_with_recorded_observation'], replay['tool_calls'])
            self.assertEqual(turns['stored_calls_round_tripped'], replay['tool_calls'])
            self.assertEqual(turns['matched_prompts_with_two_blank_types'], turns['assistant_turns'])
            self.assertEqual(turns['extra_log_entries'], 0)
            self.assertEqual(turns['control_first_turns_without_blank_types'], 30)
            self.assertEqual(sum(e['finish']=='stop' for e in turns['empty']), summary['empty_stops'])
            self.assertEqual(sum(replay['terminal_call_issues'].values()), replay['malformed_final_tool_texts'])
            self.assertEqual(replay['tasks_with_no_state_changes'],
                             sum(not t['changed_services'] for t in replay['rows']))
            for t in replay['rows']:
                for call in t['calls']:
                    if call['disconnected']:
                        self.assertNotIn(call['error_message'].split()[1], t['allowed_services'])


if __name__ == '__main__':
    unittest.main()
