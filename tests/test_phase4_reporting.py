"""Completed exports must not appear to contain zero completed tasks on audit failure."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from phase4_report import failed_automation_progress


class ReportingTest(unittest.TestCase):
    def test_completed_export_with_empty_stops(self):
        export={'summary':{'aborted_tasks':[]},'tasks':[{'name':str(i)} for i in range(30)]}
        self.assertEqual(failed_automation_progress(export,{'empty_stops':2}),
                         '30/30 (audit failed, 2 empty stops)')

    def test_missing_audit_keeps_failure_visible(self):
        export={'summary':{'aborted_tasks':[]},'tasks':[{'name':'a'}]}
        self.assertEqual(failed_automation_progress(export,{}),'1/30 (audit failed)')

    def test_unique_coverage_and_interruption(self):
        export={'summary':{'aborted_tasks':['a']},'tasks':[{'name':'a'},{'name':'a'}]}
        self.assertEqual(failed_automation_progress(export,{'interrupted_tasks':['a'],'empty_stops':1}),
                         '1/30 (audit failed, 1 interrupted, 1 empty stop)')


if __name__=='__main__':
    unittest.main()
