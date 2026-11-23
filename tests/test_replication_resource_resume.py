"""Resource guards and provenance-preserving resumption; no model fitting."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'replication'))
import common
import run_public
import psutil


class ResourceResumeTests(unittest.TestCase):
    def setUp(self):
        # Retain fabricated fixtures and logs; never recursively clean user files.
        base=ROOT/'replication_results'
        base.mkdir(exist_ok=True)
        self.out = Path(tempfile.mkdtemp(prefix='resource_resume_test_', dir=base))

    def test_memory_recovers_without_lowering_threshold(self):
        clock = [0.]
        def sleep(seconds): clock[0] += seconds
        with patch.object(psutil, 'virtual_memory', side_effect=[
            SimpleNamespace(available=int(2.6*2**30)), SimpleNamespace(available=int(3.2*2**30))]), \
            patch.object(common.time, 'monotonic', side_effect=lambda: clock[0]), \
            patch.object(common.time, 'sleep', side_effect=sleep):
            available = common.wait_for_launch_memory(self.out, 'fabricated', wait_sec=3)
        events = [json.loads(s) for s in (self.out/'RESOURCE_WAIT.jsonl').read_text().splitlines()]
        self.assertGreaterEqual(available, 2.75)
        self.assertEqual([e['event'] for e in events], ['waiting', 'recovered'])
        self.assertTrue(all(e['threshold_GiB']==2.75 for e in events))

    def test_memory_stays_low_and_refuses_after_bounded_wait(self):
        clock = [0.]
        def sleep(seconds): clock[0] += seconds
        with patch.object(psutil, 'virtual_memory', return_value=SimpleNamespace(available=int(2.6*2**30))), \
            patch.object(common.time, 'monotonic', side_effect=lambda: clock[0]), \
            patch.object(common.time, 'sleep', side_effect=sleep):
            with self.assertRaisesRegex(RuntimeError, 'Insufficient free RAM'):
                common.wait_for_launch_memory(self.out, 'fabricated', wait_sec=3)
        self.assertEqual(clock[0], 3)
        self.assertTrue((self.out/'RESOURCE_PAUSE.json').is_file())
        self.assertTrue((self.out/'RESOURCE_WAIT.jsonl').is_file())

    def fixture(self):
        row = dict(case='fabricated_case', seed=7, input_sha256='fabricated_input',
            pass_=True, engine_selection='current', device='cpu',
            source_sha256={'src/fast_lcmm/module.py':'fabricated_source'},
            orchestration_worker_sha256=common.sha(ROOT/'replication/worker.py'))
        row['pass'] = row.pop('pass_')
        case = self.out/row['case']; case.mkdir()
        (case/'ACCEPTANCE.json').write_text(json.dumps(row))
        (self.out/'PROGRESS.json').write_text(json.dumps([row]))
        self.generated = [dict(name=row['case'], input_sha256='fabricated_input')]
        self.hashes = {'module.py':'fabricated_source'}
        self.plan = dict(public_cases=[dict(name=row['case'], seed=7, method='linear')], truth_cases=[])
        return row

    def load(self, runs=None, device='cpu'):
        return run_public.load_resume_results(runs or [self.out], 'current', self.generated,
            self.hashes, self.plan, device)

    def test_resume_reuses_exact_accepted_endpoint(self):
        row = self.fixture()
        self.assertEqual(self.load(), [row])

    def test_resume_refuses_changed_input(self):
        self.fixture(); self.generated[0]['input_sha256']='different'
        with self.assertRaises(ValueError): self.load()

    def test_resume_refuses_changed_source(self):
        self.fixture(); self.hashes['module.py']='different'
        with self.assertRaises(ValueError): self.load()

    def test_resume_refuses_changed_seed(self):
        self.fixture(); self.plan['public_cases'][0]['seed']=8
        with self.assertRaises(ValueError): self.load()

    def test_resume_refuses_different_device(self):
        self.fixture()
        with self.assertRaises(ValueError): self.load(device='cuda')

    def test_resume_refuses_duplicate_instead_of_selecting_better_result(self):
        self.fixture()
        with self.assertRaisesRegex(ValueError, 'Duplicate'): self.load([self.out,self.out])

    def test_resume_refuses_progress_not_matching_saved_acceptance(self):
        row = self.fixture(); row['actual_elapsed_sec']=123
        (self.out/'PROGRESS.json').write_text(json.dumps([row]))
        with self.assertRaisesRegex(ValueError, 'saved per-case acceptance'): self.load()


if __name__ == '__main__':
    unittest.main()
