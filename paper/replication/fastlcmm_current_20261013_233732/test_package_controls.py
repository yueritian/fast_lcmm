"""Package control tests only. No statistical fits, R calls, or directory deletion."""
from pathlib import Path
import argparse
import copy
import importlib.util
import json
import tempfile
import unittest
from types import SimpleNamespace

parser=argparse.ArgumentParser();parser.add_argument('--package',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args();P=args.package.resolve();O=args.out.resolve();O.mkdir(parents=True,exist_ok=False)
spec=importlib.util.spec_from_file_location('current_controller',P/'replicate.py');C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)
PLAN=C.load(P/'REPLICATION_PLAN.json')

class Controls(unittest.TestCase):
    def local(self,name='scratch'):
        return Path(tempfile.mkdtemp(prefix=name+'_',dir=O))
    def test_01_checksums(self):self.assertGreater(C.verify()['files_verified'],400)
    def test_02_current_modules_match(self):
        manifest=C.load(P/'CURRENT_SOURCE_MANIFEST.json')['engine_sha256']
        self.assertEqual(len(manifest),20);self.assertTrue(all(C.sha(P/k)==v for k,v in manifest.items()))
    def test_03_public12(self):self.assertEqual(len(C.selected_tasks(PLAN,'public',None)),12)
    def test_04_public_group_dependencies(self):
        rows=C.selected_tasks(PLAN,'public','beta_control_mode_K3')
        self.assertEqual([r['label'] for r in rows],['beta_control_K1','beta_control_single_K2','beta_control_mode_K2','beta_control_mode_K3'])
    def test_05_six_full_tasks(self):self.assertEqual(len(C.selected_tasks(PLAN,'sicdb',None)),6)
    def test_06_simulation30(self):self.assertEqual(len(C.selected_tasks(PLAN,'simulation',None)),30)
    def test_07_simulation_selection(self):self.assertEqual(len(C.selected_tasks(PLAN,'simulation','clean_k2_core4_n300_t12')),3)
    def test_08_same_B_ablation_dependencies(self):
        labels=[r['label'] for r in C.selected_tasks(PLAN,'small-real','final_same_B_K5')]
        self.assertIn('single_same_K4_K5',labels);self.assertIn('mode3_low_K4',labels);self.assertEqual(labels[-1],'final_same_B_K5')
    def test_09_unknown_selection_rejected(self):
        with self.assertRaises(ValueError):C.selected_tasks(PLAN,'public','unknown')
    def test_10_bad_order_rejected(self):
        wrong=copy.deepcopy(PLAN);wrong['cases'].reverse()
        with self.assertRaises(ValueError):C.selected_tasks(wrong,'public',None)
    def test_11_exact_input(self):
        d=self.local();p=d/'input.csv';p.write_text('synthetic',encoding='utf-8')
        self.assertEqual(C.guarded_input(p,{'input_sha256':C.sha(p)}),'exact_file_hash')
    def test_12_bad_input_rejected(self):
        d=self.local();p=d/'input.csv';p.write_text('different',encoding='utf-8')
        with self.assertRaises(ValueError):C.guarded_input(p,{'input_sha256':'bad'})
    def test_13_public_manifests_portable(self):
        d=self.local();a=SimpleNamespace(device=None,timeout_sec=2400,max_rss_gib=3)
        rows=C.selected_tasks(PLAN,'public','spline');execution=C.prepare_plan(a,d,PLAN,rows)
        self.assertEqual(len(execution['cases']),4)
        for row in execution['cases']:
            m=C.load(row['manifest']);self.assertTrue(Path(m['input']).is_file());self.assertEqual(m['input_sha256'],C.sha(m['input']))
    def test_14_restricted_auth_required(self):
        d=self.local();a=SimpleNamespace(authorized_sicdb=False)
        with self.assertRaises(ValueError):C.prepare_plan(a,d,PLAN,C.selected_tasks(PLAN,'sicdb','full_K1'))
    def test_15_missing_output_is_not_pass(self):
        d=self.local();self.assertNotEqual(C.acceptance(d,C.selected_tasks(PLAN,'public','beta_control_K1'))['state'],'pass')
    def test_16_all_source_roots_available(self):
        self.assertTrue(all((C.source_root(r['source'])/'src/fast_lcmm/__init__.py').is_file() for r in PLAN['cases']))
    def test_17_simulation_checksum_bindings(self):
        self.assertTrue(all(C.sha(P/r['input'])==r['input_sha256'] for r in PLAN['cases'] if r['mode']=='simulation'))
    def test_18_no_clinical_binaries(self):
        self.assertFalse(any(p.suffix.lower() in ('.pt','.rds','.parquet','.duckdb') for p in P.rglob('*') if p.is_file()))
    def test_19_no_R_default(self):self.assertIs(PLAN['R_enabled'],False)
    def test_20_current_and_historical_distinct(self):
        self.assertEqual({r['source'] for r in PLAN['cases'] if r['mode']=='public'},{'current'})
        self.assertEqual({r['source'] for r in PLAN['cases'] if r['mode']=='simulation'},{'matrix_20261012'})

result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Controls))
(O/'CONTROL_TESTS.json').write_text(json.dumps(dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
    passed=result.wasSuccessful(),new_fits=0,new_R_jobs=0,temporary_artifacts_preserved=True),indent=2),encoding='utf-8')
raise SystemExit(0 if result.wasSuccessful() else 1)
