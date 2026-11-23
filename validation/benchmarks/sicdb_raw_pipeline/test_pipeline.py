"""Small fabricated raw tables only; no real source path or model fitting."""
from __future__ import annotations

import contextlib
import csv
import gzip
import io
import json
import shutil
from pathlib import Path
import tempfile
import time
import threading
import unittest

import duckdb
import numpy as np

from pipeline import Pipeline, SCHEMAS, UNITS, HERE, configuration, preflight, BudgetExceeded
from rules.common import sql_string as qs
from audit_frozen import load, compare, describe, sha256, audit_canonical


def fixture(root):
    root.mkdir()
    tables = {t: [] for t in SCHEMAS}
    for item, unit in UNITS.items():
        tables["d_references"].append(dict(ReferenceGlobalID=item, ReferenceValue="fabricated dictionary", ReferenceUnit=unit))
    for case in range(1, 8):
        row = {c: 0 for c in SCHEMAS["cases"]}
        row.update(CaseID=case, PatientID=100+case, AgeOnAdmission=10 if case == 6 else 50,
                   ICUOffset=1800, TimeOfStay=1800+86400, WeightOnAdmission=70000,
                   HeightOnAdmission=170, AdmissionYear=2020, Sex=735,
                   OffsetOfDeath=None, ICD10Main="fabricated", ICD10MainText="fabricated",
                   DiagnosisT2="fabricated secondary diagnosis, textual value")
        tables["cases"].append(row)
        for hour in (0, 36, 60):
            labs = [(657, 4.+case/10), (367, 0 if case == 4 else 1.+case/10), (314, 90.+case), (689, 100.)]
            if case == 3:
                labs = [x for x in labs if x[0] != 314]
            if case != 2:
                labs.append((3135, 200.+case))
            for item, value in labs:
                tables["laboratory"].append(dict(CaseID=case, LaboratoryID=item, Offset=1800+hour*3600, LaboratoryValue=value, LaboratoryType=""))
            for item, val in [(2283,50.), (703,60.), (3123,0.)]:
                tables["data_float_h"].append(dict(CaseID=case,DataID=item,Offset=1800+hour*3600,Val=val,cnt=60,rawdata="ignored fabricated raw minutes"))
        tables["medication"].append(dict(CaseID=case,PatientID=100+case,DrugID=1562,Offset=1800,
                                        OffsetDrugEnd=1800+72*3600,IsSingleDose=0,Amount=1.,AmountPerMinute=.000007,GivenState=1))
        if case != 5:
            tables["medication"].append(dict(CaseID=case,PatientID=100+case,DrugID=1451,Offset=1800+12*3600,
                                            OffsetDrugEnd=1800+13*3600,IsSingleDose=1,Amount=1.,AmountPerMinute=0.,GivenState=1))
    # Independent boundary oracle: a high lactate event at hour -24 must expire at hour 0.
    tables["laboratory"].append(dict(CaseID=1,LaboratoryID=657,Offset=1800-24*3600,LaboratoryValue=20.,LaboratoryType=""))
    # Hour -1 is retained through hour 22 and expires at hour 23.
    tables["laboratory"].append(dict(CaseID=1,LaboratoryID=657,Offset=1800-3600,LaboratoryValue=10.,LaboratoryType=""))
    # PaO2 paired with future FiO2 +3600 exactly; reconstructed PF=200.
    tables["laboratory"].append(dict(CaseID=2,LaboratoryID=689,Offset=1800+10*3600,LaboratoryValue=100.,LaboratoryType=""))
    tables["data_float_h"].append(dict(CaseID=2,DataID=2283,Offset=1800+11*3600,Val=.5,cnt=1))
    for table, rows in tables.items():
        cols = list(SCHEMAS[table])
        if table == "data_float_h":
            cols.append("rawdata")
        with gzip.open(root / (table+".csv.gz"), "wt", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            writer.writerows([{c: r.get(c) for c in cols} for r in rows])
    (root / "SYNTHETIC_ONLY.txt").write_text("Entirely fabricated test rows; not SICdb patient data.\n")


class RawPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Keep fixtures, logs and checkpoints; no automatic recursive temporary cleanup.
        local = HERE / "local"
        local.mkdir(exist_ok=True)
        cls.root = Path(tempfile.mkdtemp(prefix="synthetic_", dir=local))
        cls.raw = cls.root / "raw"
        fixture(cls.raw)
        cls.cfg = configuration(HERE / "config.json")
        cls.cfg.update(duckdb_memory_mb=128, process_rss_limit_mb=1024,
                       minimum_free_disk_mb=1, subset_sizes=[2,3], progress_interval_sec=1)
        cls.out = cls.root / "out"
        with contextlib.redirect_stdout(io.StringIO()):
            cls.manifest = Pipeline(cls.raw, cls.out, cls.cfg).run()
        cls.con = duckdb.connect(config={"memory_limit":"128MB","threads":"1"})

    @classmethod
    def tearDownClass(cls):
        cls.con.close()

    def test_cohort_transforms_window_and_min_hours(self):
        source = f"read_parquet({qs(self.out / 'fastlcmm_primary_0_72h_min12.parquet')})"
        rows = self.con.execute(f"SELECT ID,count(*),min(Time),max(Time) FROM {source} GROUP BY ID ORDER BY ID").fetchall()
        self.assertEqual(rows, [(1,60,0.,71.), (2,60,0.,71.), (7,60,0.,71.)])
        observed = self.con.execute(f"SELECT Time,log_lactate FROM {source} WHERE ID=1 AND Time IN(0,22,23,24,36) ORDER BY Time").fetchall()
        self.assertEqual([r[0] for r in observed], [0.,22.,23.,36.])
        np.testing.assert_allclose([r[1] for r in observed], np.log([10.,10.,4.1,4.1]), atol=1e-14)
        x = self.con.execute(f"SELECT log_creatinine,neg_platelets,neg_pf_ratio FROM {source} WHERE ID=1 AND Time=0").fetchone()
        np.testing.assert_allclose(x, [np.log(1.1),-91.,-201.], atol=1e-14)
        self.assertEqual(self.manifest["result"]["N"],3)
        self.assertEqual(self.manifest["result"]["L"],180)

    def test_secondary_diagnosis_remains_text(self):
        source = f"read_parquet({qs(self.out / 'source_cases.parquet')})"
        row = self.con.execute(f"SELECT typeof(DiagnosisT2), DiagnosisT2 FROM {source} WHERE CaseID=1").fetchone()
        self.assertEqual(row, ("VARCHAR", "fabricated secondary diagnosis, textual value"))

    def test_unused_signal_text_not_materialized(self):
        source = f"read_parquet({qs(self.out / 'source_data_float_h.parquet')})"
        columns = [r[0] for r in self.con.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()]
        self.assertEqual(columns, list(SCHEMAS['data_float_h']))
        self.assertNotIn('rawdata', columns)

    def test_pf_priority_and_pairing(self):
        p = f"read_parquet({qs(self.out / 'labs_hourly.parquet')})"
        actual = self.con.execute(f"SELECT stay_id,pf_ratio_24h_min,pf_source FROM {p} WHERE stay_id IN(1,2) AND time_hour=0 ORDER BY stay_id").fetchall()
        self.assertEqual(actual, [(1,201.,"direct_3135"),(2,200.,"reconstructed_pao2_fio2")])
        x = self.con.execute(f"SELECT pf_ratio_24h_min FROM {p} WHERE stay_id=2 AND time_hour=10").fetchone()[0]
        self.assertEqual(x,200.)

    def test_subset_all_rows_and_rng(self):
        full = load(self.con, self.out / "fastlcmm_primary_0_72h_min12.parquet")
        small = load(self.con, self.out / "reference_subset_n2.csv")
        chosen = np.random.RandomState(20260702).choice(np.array([1,2,7]),2,replace=False)
        mask = np.isin(full["ID"],chosen)
        self.assertTrue(compare(small,{k:v[mask] for k,v in full.items()})["values_close"])
        self.assertEqual(len(small["ID"]),120)

    def test_resume_identical_and_changed_raw_rejected(self):
        with contextlib.redirect_stdout(io.StringIO()):
            resumed = Pipeline(self.raw, self.out, self.cfg, resume=True).run()
        self.assertEqual(resumed["artifacts"],self.manifest["artifacts"])
        changed = dict(self.cfg,subset_seed=42)
        with self.assertRaisesRegex(ValueError,"changed"), contextlib.redirect_stdout(io.StringIO()):
            Pipeline(self.raw,self.out,changed,resume=True).run()
        old = (self.out/"manifest.json").read_bytes()
        raw_bytes = (self.raw/"d_references.csv.gz").read_bytes()
        # Same decoded contents, different compressed bytes: content identity must fail.
        with gzip.open(self.raw/"d_references.csv.gz","at") as f:
            f.write("\n")
        with self.assertRaisesRegex(ValueError,"changed"), contextlib.redirect_stdout(io.StringIO()):
            Pipeline(self.raw,self.out,self.cfg,resume=True).run()
        self.assertEqual((self.out/"manifest.json").read_bytes(),old)
        (self.raw/"d_references.csv.gz").write_bytes(raw_bytes)

    def test_cancel_and_resume_preserves_files(self):
        out = self.root / "cancelled"
        pipeline = Pipeline(self.raw,out,self.cfg)
        real_stage = pipeline.stage
        def stage(*a,**kw):
            path = real_stage(*a,**kw)
            if a[0] == "base":
                pipeline.cancel("synthetic cancellation after base")
            return path
        pipeline.stage = stage
        with self.assertRaises(BudgetExceeded),contextlib.redirect_stdout(io.StringIO()):
            pipeline.run()
        self.assertTrue((out/"base.checkpoint.json").exists())
        with contextlib.redirect_stdout(io.StringIO()):
            result = Pipeline(self.raw,out,self.cfg,resume=True).run()
        self.assertEqual(result["result"]["L"],180)

    def test_cancel_during_active_sql(self):
        out = self.root/"cancel_active_sql"
        p = Pipeline(self.raw,out,self.cfg)
        def long_build():
            timer = threading.Timer(.1,lambda:p.cancel("synthetic active SQL cancellation"))
            timer.start()
            try:
                p.stage("long_sql","SELECT sum(sin(i::DOUBLE)) FROM range(1000000000) t(i)")
            finally:
                timer.join()
        p.build = long_build
        with self.assertRaisesRegex(BudgetExceeded,"cancellation"),contextlib.redirect_stdout(io.StringIO()):
            p.run()
        self.assertFalse((out/"long_sql.checkpoint.json").exists())

    def test_guard_and_output_location(self):
        with self.assertRaisesRegex(ValueError,"disjoint"):
            preflight(self.raw,self.raw/"out",self.cfg)
        with self.assertRaisesRegex(ValueError,"outside Git"):
            preflight(self.raw,HERE/"patient_output",self.cfg)
        out = self.root / "marker"
        out.mkdir()
        (out/"CANCEL").write_text("synthetic stop")
        p = Pipeline(self.raw,out,self.cfg)
        with self.assertRaises(BudgetExceeded):
            p.check()

    def test_resource_limits(self):
        p = Pipeline(self.raw,self.root/"rss_test",dict(self.cfg,process_rss_limit_mb=1))
        with self.assertRaisesRegex(BudgetExceeded,"RSS"):
            p.check()
        p = Pipeline(self.raw,self.root/"time_test",self.cfg)
        p.started = time.monotonic()-self.cfg["wall_time_limit_sec"]-1
        with self.assertRaisesRegex(BudgetExceeded,"Wall time"):
            p.check()
        out = self.root/"row_limit"
        with self.assertRaisesRegex(BudgetExceeded,"row budget"),contextlib.redirect_stdout(io.StringIO()):
            Pipeline(self.raw,out,dict(self.cfg,max_stage_rows=1)).run()
        self.assertFalse((out/"source_cases.checkpoint.json").exists())

    def test_units_fail_closed(self):
        raw = self.root/"wrong_units_raw"
        fixture(raw)
        path = raw/"d_references.csv.gz"
        with gzip.open(path,"rt") as f:
            text = f.read()
        with gzip.open(path,"wt") as f:
            f.write(text.replace("mmol/L","wrong_unit"))
        with self.assertRaisesRegex(ValueError,"unit mismatch"),contextlib.redirect_stdout(io.StringIO()):
            Pipeline(raw,self.root/"wrong_units",self.cfg).run()

    def test_exact_minimum_twelve_hours(self):
        raw = self.root/"min_hours_raw"
        fixture(raw)
        path = raw/"laboratory.csv.gz"
        with gzip.open(path,"rt",newline="") as f:
            reader = csv.DictReader(f)
            cols = reader.fieldnames
            rows = list(reader)
        for row in rows:
            if row["CaseID"] in ("1","2"):
                row["Offset"] = str(1800-(12 if row["CaseID"]=="1" else 13)*3600)
        with gzip.open(path,"wt",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=cols)
            writer.writeheader()
            writer.writerows(rows)
        out = self.root/"min_hours_out"
        with contextlib.redirect_stdout(io.StringIO()):
            Pipeline(raw,out,dict(self.cfg,subset_sizes=[1,2])).run()
        q = f"read_parquet({qs(out/'fastlcmm_primary_0_72h_min12.parquet')})"
        counts = self.con.execute(f"SELECT ID,count(*) FROM {q} GROUP BY ID ORDER BY ID").fetchall()
        self.assertEqual(counts,[(1,12),(7,60)])

    def canonical_fixture(self, label, alter_values=False, null_values=False):
        folder = self.root/label
        folder.mkdir()
        names = ['fastlcmm_primary_0_72h_min12.parquet','reference_subset_n2.csv','reference_subset_n3.csv']
        descriptor, contract = {'files':{}}, {'files':{}}
        for name in names:
            reference = self.out/name
            info = describe(load(self.con,reference))
            info['sha256'] = sha256(reference)
            descriptor['files'][name] = info
            contract['files'][name] = {k:info[k] for k in ('sha256','N','L','M')}
            if name.endswith('.parquet'):
                # Different row order/serialization, same canonical values unless deliberately altered.
                select = '* REPLACE (log_lactate+1 AS log_lactate)' if alter_values else '*'
                if null_values:
                    select = '* REPLACE (NULL::DOUBLE AS log_lactate)'
                self.con.execute(f"COPY (SELECT {select} FROM read_parquet({qs(reference)}) ORDER BY ID DESC,Time DESC) TO {qs(folder/name)} (FORMAT PARQUET, COMPRESSION GZIP)")
            else:
                shutil.copy2(reference,folder/name)
        contract_path, descriptor_path = folder/'contract.json',folder/'descriptor.json'
        contract_path.write_text(json.dumps(contract))
        descriptor_path.write_text(json.dumps(descriptor))
        return folder,contract_path,descriptor_path

    def test_canonical_audit_needs_no_original_frozen_files(self):
        folder,contract,descriptor = self.canonical_fixture('canonical_exact')
        result = audit_canonical(folder,contract,descriptor)
        self.assertFalse(result['reference_files_read'])
        self.assertTrue(result['candidate_matches_all_computational_inputs'])
        name = 'fastlcmm_primary_0_72h_min12.parquet'
        self.assertNotEqual(result['candidate'][name]['sha256'],result['files'][name]['sha256'])
        self.assertTrue(result['candidate'][name]['comparison']['values_exact'])

    def test_canonical_audit_rejects_changed_values_with_identical_ID_Time(self):
        folder,contract,descriptor = self.canonical_fixture('canonical_changed',alter_values=True)
        result = audit_canonical(folder,contract,descriptor)
        self.assertFalse(result['candidate_matches_all_computational_inputs'])
        comparison = result['candidate']['fastlcmm_primary_0_72h_min12.parquet']['comparison']
        self.assertTrue(comparison['same_ID_Time'])
        self.assertFalse(comparison['values_close'])

    def test_canonical_audit_refuses_inconsistent_published_descriptor(self):
        folder,contract,descriptor = self.canonical_fixture('canonical_bad_descriptor')
        data = json.loads(descriptor.read_text())
        data['files']['fastlcmm_primary_0_72h_min12.parquet']['sha256'] = '0'*64
        descriptor.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'metadata differs'):
            audit_canonical(folder,contract,descriptor)

    def test_canonical_audit_rejects_null_values(self):
        folder,contract,descriptor = self.canonical_fixture('canonical_null',null_values=True)
        with self.assertRaisesRegex(ValueError,'Null values'):
            audit_canonical(folder,contract,descriptor)

    def test_tampered_checkpoint_refused(self):
        cp = self.out/"base.checkpoint.json"
        original = cp.read_text()
        record = json.loads(original)
        record["sha256"] = "0"*64
        cp.write_text(json.dumps(record))
        try:
            with self.assertRaisesRegex(ValueError,"checkpoint"),contextlib.redirect_stdout(io.StringIO()):
                Pipeline(self.raw,self.out,self.cfg,resume=True).run()
        finally:
            cp.write_text(original)


if __name__ == "__main__":
    unittest.main(verbosity=2)
