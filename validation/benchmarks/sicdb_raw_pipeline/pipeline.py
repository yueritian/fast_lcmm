"""SICdb 1.0.8 raw CSV -> historical computational-load candidate, without fitting."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time
import uuid

import duckdb
import numpy as np
import psutil

from rules import (antibiotics, base_cohort, labs_hourly, rass_hourly, sepsis3,
                   septic_shock, sofa_hourly, urine_rtt_hourly, ventilation_hourly,
                   vis_hourly, vitals_hourly)
from rules.common import qident as qi, sql_string as qs
from rules.itemids import LABS, VIS_DRUGS, VITALS, VENTILATION, URINE_RRT, ANTIINFECTIVES
from audit_frozen import MARKERS

HERE = Path(__file__).resolve().parent
MB = 1024**2

# Only needed columns are parsed. Cast failures and malformed CSV are fatal.
SCHEMAS = {
    "cases": {"CaseID": "BIGINT", "PatientID": "BIGINT", "AdmissionYear": "BIGINT",
              "AgeOnAdmission": "DOUBLE", "Sex": "BIGINT", "WeightOnAdmission": "DOUBLE",
              "HeightOnAdmission": "DOUBLE", "ICUOffset": "BIGINT", "TimeOfStay": "BIGINT",
              "HospitalStayDays": "DOUBLE", "saps3": "DOUBLE", "AdmissionFormHasSepsis": "BIGINT",
              "AdmissionUrgency": "BIGINT", "SurgicalAdmissionType": "BIGINT", "ICD10Main": "VARCHAR",
              "ICD10MainText": "VARCHAR", "DiagnosisT2": "VARCHAR", "HoursOfCRRT": "DOUBLE",
              "OffsetOfDeath": "BIGINT", "OffsetAfterFirstAdmission": "BIGINT"},
    "d_references": {"ReferenceGlobalID": "BIGINT", "ReferenceValue": "VARCHAR", "ReferenceUnit": "VARCHAR"},
    "laboratory": {"CaseID": "BIGINT", "LaboratoryID": "BIGINT", "Offset": "BIGINT",
                   "LaboratoryValue": "DOUBLE", "LaboratoryType": "VARCHAR"},
    "medication": {"CaseID": "BIGINT", "PatientID": "BIGINT", "DrugID": "BIGINT", "Offset": "BIGINT",
                   "OffsetDrugEnd": "BIGINT", "IsSingleDose": "BIGINT", "Amount": "DOUBLE",
                   "AmountPerMinute": "DOUBLE", "GivenState": "BIGINT"},
    "data_float_h": {"CaseID": "BIGINT", "DataID": "BIGINT", "Offset": "BIGINT", "Val": "DOUBLE", "cnt": "BIGINT"},
    "data_range": {"CaseID": "BIGINT", "DataID": "BIGINT", "Offset": "BIGINT", "OffsetEnd": "BIGINT"},
}
UNITS = {**{i: "mmol/L" for i in LABS["lactate"]}, **{i: "mg/dl" for i in LABS["creatinine"]},
         **{i: "g/L" for i in LABS["platelets"]}, 333: "mg/dl", 3135: "%",
         **{i: "mmHg" for i in LABS["pao2"]}, 684: "%", 2283: "%", 727: "",
         **{i: ("IE" if d == "vasopressin" else "g") for d, s in VIS_DRUGS.items() for i in s["ids"]}}


def digest(path, check=lambda: None):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(MB), b""):
            check()
            h.update(chunk)
    return h.hexdigest()


from atomic_io import atomic_json


def header(path):
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:
        return next(csv.reader(f))


def workspace_bytes(path):
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except FileNotFoundError:
            # The engine can release its own spill buffers between directory scan and stat.
            continue
    return total


def configuration(path):
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    default = json.loads((HERE / "config.json").read_text())
    if set(config) != set(default):
        raise ValueError("Configuration keys must exactly match config.json")
    if config["dataset_version"] != "1.0.8" or config["profile"] != default["profile"]:
        raise ValueError("Only the explicit historical candidate profile is implemented")
    for k in set(default) - {"dataset_version", "profile", "subset_sizes"}:
        if not isinstance(config[k], int) or isinstance(config[k], bool) or config[k] <= 0:
            raise ValueError("Expected positive integer: " + k)
    if not config["duckdb_memory_mb"] < config["process_rss_limit_mb"]:
        raise ValueError("Process limit must exceed DuckDB buffer budget")
    if not config["spill_limit_mb"] < config["workspace_limit_mb"]:
        raise ValueError("Workspace budget must exceed spill budget")
    if not config["subset_sizes"] or any(type(n) is not int or n <= 0 for n in config["subset_sizes"]):
        raise ValueError("Subset sizes must be positive integers")
    if len(set(config["subset_sizes"])) != len(config["subset_sizes"]):
        raise ValueError("Duplicate subset sizes")
    return config


def preflight(raw, out, config):
    raw, out = raw.resolve(), out.resolve()
    if out == raw or raw in out.parents or out in raw.parents:
        raise ValueError("Raw directory and output must be disjoint")
    for ancestor in [out, *out.parents]:
        if (ancestor / ".git").exists() and not out.is_relative_to(HERE / "local"):
            raise ValueError("Restricted output must be outside Git checkout or in this program's ignored local/ directory")
    inventory = {}
    for table, schema in SCHEMAS.items():
        path = raw / (table + ".csv.gz")
        cols = header(path)
        if len(cols) != len(set(cols)) or not set(schema).issubset(cols):
            raise ValueError("Missing or duplicate required columns: " + table)
        inventory[table] = {"file": path.name, "compressed_bytes": path.stat().st_size,
                            "mtime_ns": path.stat().st_mtime_ns, "header": cols}
    existing = out
    while not existing.exists():
        existing = existing.parent
    free = psutil.disk_usage(str(existing)).free
    if free < config["minimum_free_disk_mb"] * MB:
        raise ValueError("Insufficient free disk space")
    if psutil.virtual_memory().available < config["duckdb_memory_mb"] * MB:
        raise ValueError("Insufficient available RAM for configured DuckDB budget")
    return {"tables": inventory, "unused_raw_tables": ["data_ref.csv.gz", "unitlog.csv.gz"],
            "compressed_bytes": sum(x["compressed_bytes"] for x in inventory.values()),
            "available_ram_bytes": psutil.virtual_memory().available, "free_disk_bytes": free,
            "limits": config, "full_run_duration_estimate": "unknown until authorized pilot; hard wall time enforced",
            "status": "candidate; not a certified frozen-input reproduction"}


class RunLock:
    """OS lock released on process exit; persistent lock file is never deleted."""
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.f = self.path.open("a+b")
        self.f.seek(0, os.SEEK_END)
        if self.f.tell() == 0:
            self.f.write(b"0")
            self.f.flush()
        self.f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, BlockingIOError):
            self.f.close()
            raise RuntimeError("Output directory already in use") from None
        return self

    def __exit__(self, *args):
        self.f.close()


class BudgetExceeded(RuntimeError):
    pass


class Pipeline:
    def __init__(self, raw, out, config, resume=False):
        self.raw, self.out, self.config = raw.resolve(), out.resolve(), config
        self.resume = resume
        self.started = time.monotonic()
        self.stop = threading.Event()
        self.done = threading.Event()
        self.reason = None
        self.peak_rss = 0
        self.stage_name = "initialization"
        self.completed = 0
        self.conn = None
        self.guard = None
        self.log_lock = threading.Lock()
        self.artifacts = {}
        self.previous_manifest = None
        self.process = psutil.Process()
        self.last_disk_check = 0.

    def event(self, kind, **values):
        entry = {"event": kind, "stage": self.stage_name,
                 "elapsed_sec": round(time.monotonic() - self.started, 3), **values}
        line = json.dumps(entry, allow_nan=False)
        with self.log_lock:
            with (self.out / "events.jsonl").open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        print(line, flush=True)

    def cancel(self, reason):
        self.reason = reason
        self.stop.set()
        if self.conn:
            self.conn.interrupt()

    def check(self):
        if self.stop.is_set():
            raise BudgetExceeded(self.reason or "cancelled")
        rss = self.process.memory_info().rss
        self.peak_rss = max(self.peak_rss, rss)
        if rss > self.config["process_rss_limit_mb"] * MB:
            self.cancel("Process RSS limit exceeded")
            raise BudgetExceeded(self.reason)
        if time.monotonic() - self.started > self.config["wall_time_limit_sec"]:
            self.cancel("Wall time limit exceeded")
            raise BudgetExceeded(self.reason)
        now = time.monotonic()
        if self.out.exists() and now - self.last_disk_check >= .5:
            self.last_disk_check = now
            disk = workspace_bytes(self.out)
            if disk > self.config["workspace_limit_mb"] * MB or psutil.disk_usage(str(self.out)).free < self.config["minimum_free_disk_mb"] * MB:
                self.cancel("Workspace or free disk budget exceeded")
                raise BudgetExceeded(self.reason)
        if (self.out / "CANCEL").exists():
            self.cancel("CANCEL file detected; preserve files and use a new run directory or remove this single marker manually")
            raise BudgetExceeded(self.reason)

    def monitor(self):
        last = 0.
        process = psutil.Process()
        while not self.done.wait(.5):
            try:
                rss = process.memory_info().rss
                self.peak_rss = max(self.peak_rss, rss)
                elapsed = time.monotonic() - self.started
                disk = workspace_bytes(self.out)
                if rss > self.config["process_rss_limit_mb"] * MB:
                    self.cancel("Process RSS limit exceeded")
                elif disk > self.config["workspace_limit_mb"] * MB:
                    self.cancel("Workspace disk limit exceeded")
                elif psutil.disk_usage(str(self.out)).free < self.config["minimum_free_disk_mb"] * MB:
                    self.cancel("Minimum free disk reserve reached")
                elif elapsed > self.config["wall_time_limit_sec"]:
                    self.cancel("Wall time limit exceeded")
                if elapsed - last >= self.config["progress_interval_sec"]:
                    last = elapsed
                    self.event("progress", completed_stages=self.completed, rss_bytes=rss,
                               peak_rss_bytes=self.peak_rss, workspace_bytes=disk,
                               remaining_sec="unknown; stage durations differ")
                self.check()
            except BudgetExceeded:
                return
            except Exception:
                self.cancel("Resource monitor failed")
                return

    def stage(self, name, query, inputs=(), fmt="PARQUET", filename=None):
        self.check()
        self.stage_name = name
        target = self.out / (filename or (name + ".parquet"))
        cp = self.out / (name + ".checkpoint.json")
        query_hash = hashlib.sha256(query.encode()).hexdigest()
        deps = {i: self.artifacts[i]["sha256"] for i in inputs}
        if cp.exists():
            record = json.loads(cp.read_text())
            if not self.resume or record["query_sha256"] != query_hash or record["inputs"] != deps or not target.exists() or digest(target, self.check) != record["sha256"]:
                raise ValueError("Invalid or changed checkpoint: " + name + "; use a fresh output directory")
            self.artifacts[name] = record
            self.completed += 1
            self.event("stage_resumed", rows=record["rows"])
            return target
        if target.exists():
            raise FileExistsError("Uncheckpointed final artifact exists: " + name + "; use a fresh output directory")
        tmp = target.with_name(target.name + "." + uuid.uuid4().hex + ".partial")
        self.event("stage_begin", inputs=list(inputs), query_sha256=query_hash)
        started = time.monotonic()
        options = "FORMAT PARQUET, COMPRESSION ZSTD" if fmt == "PARQUET" else "FORMAT CSV, HEADER true"
        self.conn.execute(f"COPY ({query}) TO {qs(tmp)} ({options})")
        self.check()
        relation = f"read_parquet({qs(tmp)})" if fmt == "PARQUET" else f"read_csv({qs(tmp)},header=true)"
        rows = self.conn.execute(f"SELECT count(*) FROM {relation}").fetchone()[0]
        if rows > self.config["max_stage_rows"]:
            raise BudgetExceeded("Stage row budget exceeded: " + name)
        record = {"stage": name, "file": target.name, "rows": rows, "inputs": deps,
                  "query_sha256": query_hash, "sha256": digest(tmp, self.check),
                  "bytes": tmp.stat().st_size, "duration_sec": round(time.monotonic() - started, 3)}
        self.check()
        os.replace(tmp, target)
        atomic_json(cp, record)
        self.artifacts[name] = record
        self.completed += 1
        self.event("stage_finished", rows=rows, bytes=record["bytes"], duration_sec=record["duration_sec"])
        return target

    def raw_query(self, table):
        casts = ",".join(f"CAST({qi(c)} AS {t}) AS {qi(c)}" for c, t in SCHEMAS[table].items())
        path = self.raw / (table + '.csv.gz')
        # Fix the CSV schema from its header, including unused columns. This avoids
        # dialect/type sampling retaining large raw-signal strings in memory.
        # Required values are still converted by strict CAST, never TRY_CAST.
        columns = ",".join(f"{qs(c)}:'VARCHAR'" for c in header(path))
        return f"SELECT {casts} FROM read_csv({qs(path)}, header=true, auto_detect=false, columns={{{columns}}}, delim=',', quote='\"', escape='\"', strict_mode=true, ignore_errors=false, parallel=false, max_line_size=16777216, buffer_size=33554432)"

    def view(self, table, path):
        self.conn.execute(f"CREATE OR REPLACE VIEW {qi(table)} AS SELECT * FROM read_parquet({qs(path)})")

    def validate_units(self):
        for item, unit in UNITS.items():
            found = self.conn.execute("SELECT coalesce(ReferenceUnit,'') FROM d_references WHERE ReferenceGlobalID=?", [item]).fetchall()
            if found != [(unit,)]:
                raise ValueError("Dictionary unit mismatch for reference " + str(item))

    def build(self):
        for table in ("cases", "d_references"):
            self.view(table, self.stage("source_" + table, self.raw_query(table)))
        self.validate_units()
        if self.conn.execute("SELECT count(*)-count(DISTINCT CaseID) FROM cases").fetchone()[0]:
            raise ValueError("Duplicate CaseID in raw cases")
        b = self.stage("base", base_cohort.base_cohort_query(min_age=18, min_icu_los_seconds=86400), ("source_cases",))
        lab_ids = sorted({i for group in LABS.values() for i in group} - set(LABS["fio2_vent"]))
        float_ids = sorted({i for group in VITALS.values() for i in group} | {i for group in VENTILATION.values() for i in group} | {i for group in URINE_RRT.values() for i in group})
        med_ids = sorted(set(ANTIINFECTIVES) | {i for d in VIS_DRUGS.values() for i in d["ids"]})
        range_ids = sorted(set(VENTILATION["endotracheal_tube"] + VENTILATION["tracheal_cannula"] + URINE_RRT["urinary_catheter"]))
        for table, key, ids in (("laboratory", "LaboratoryID", lab_ids), ("data_float_h", "DataID", float_ids), ("medication", "DrugID", med_ids), ("data_range", "DataID", range_ids)):
            query = f"SELECT s.* FROM ({self.raw_query(table)}) s JOIN read_parquet({qs(b)}) b USING(CaseID) WHERE s.{qi(key)} IN ({','.join(map(str,ids))})"
            # Preserve complete relevant medication/range intervals; historical event queries clip them.
            if table in ("laboratory", "data_float_h"):
                query += " AND s.Offset-b.analysis_offset_shift_sec >= -73*3600 AND s.Offset-b.analysis_offset_shift_sec < 144*3600"
            self.view(table, self.stage("source_" + table, query, ("base",)))
        window = dict(window_start_sec=-48*3600, window_end_sec=144*3600)
        common = dict(base_cohort_path=b, **window)
        le = self.stage("labs_events", labs_hourly.labs_events_query(**common, lookback_hours=24), ("base", "source_laboratory"))
        lh = self.stage("labs_hourly", labs_hourly.labs_hourly_query(**common, events_path=le, lookback_hours=24, pf_pairing_hours=1), ("base", "labs_events", "source_data_float_h"))
        ve = self.stage("vis_events", vis_hourly.vis_events_query(**common), ("base", "source_medication"))
        vh = self.stage("vis_hourly", vis_hourly.vis_hourly_query(**common, events_path=ve), ("base", "vis_events"))
        vit = self.stage("vitals_hourly", vitals_hourly.vitals_hourly_query(**common, min_cnt=10), ("base", "source_data_float_h"))
        vent = self.stage("ventilation_hourly", ventilation_hourly.ventilation_hourly_query(**common, peep_threshold_mbar=3., pressure_over_peep_threshold_mbar=0.), ("base", "source_data_float_h", "source_data_range"))
        ur = self.stage("urine_hourly", urine_rtt_hourly.urine_rtt_hourly_query(**common, lookback_hours=24), ("base", "source_data_float_h", "source_data_range"))
        ra = self.stage("rass_hourly", rass_hourly.rass_hourly_query(**common, lookback_hours=24), ("base", "source_data_float_h"))
        so = self.stage("sofa_hourly", sofa_hourly.sofa_hourly_query(**common, vitals_path=vit, vis_path=vh, labs_path=lh, ventilation_path=vent, urine_rtt_path=ur, rass_path=ra, use_crrt_as_score4=False, urine_threshold_requires_full_24h=True), ("base", "vitals_hourly", "vis_hourly", "labs_hourly", "ventilation_hourly", "urine_hourly", "rass_hourly"))
        ae = self.stage("antibiotic_events", antibiotics.antibiotic_events_query(base_cohort_path=b), ("base", "source_medication"))
        ab = self.stage("antibiotic_proxy", antibiotics.antibiotic_proxy_query(base_cohort_path=b, events_path=ae, window_start_sec=0, window_end_sec=120*3600), ("base", "antibiotic_events"))
        se = self.stage("sepsis", sepsis3.sepsis3_proxy_query(antibiotic_proxy_path=ab, sofa_hourly_path=so, sofa_window_start_sec=-48*3600, sofa_window_end_sec=24*3600, sofa_threshold=2), ("antibiotic_proxy", "sofa_hourly"))
        sh = self.stage("shock", septic_shock.septic_shock_proxy_query(sepsis_proxy_path=se, sofa_hourly_path=so, labs_events_path=le, vasopressor_window_start_sec=-48*3600, vasopressor_window_end_sec=24*3600, lactate_window_start_sec=-48*3600, lactate_window_end_sec=24*3600, lactate_threshold_mmol_l=2., lactate_operator=">", map_target_mmHg=65., require_map_target_during_vasopressor=False), ("sepsis", "sofa_hourly", "labs_events"))
        # July QC has exactly 6501*72 rows. No new infection-T0 alignment or lifespan clipping.
        panel = self.stage("panel", f"SELECT s.stay_id AS ID,l.time_hour::DOUBLE AS Time,l.lactate_24h_max AS lactate,l.creatinine_24h_max AS creatinine,l.platelets_24h_min AS platelets,l.pf_ratio_24h_min AS pf_ratio FROM read_parquet({qs(sh)}) s JOIN read_parquet({qs(lh)}) l USING(stay_id,CaseID) WHERE s.septic_shock_proxy_main=1 AND l.time_hour>=0 AND l.time_hour<72 ORDER BY ID,Time", ("shock", "labs_hourly"))
        model_query = f"WITH complete AS (SELECT ID,Time,ln(lactate)::DOUBLE AS log_lactate,ln(creatinine)::DOUBLE AS log_creatinine,-platelets::DOUBLE AS neg_platelets,-pf_ratio::DOUBLE AS neg_pf_ratio FROM read_parquet({qs(panel)}) WHERE lactate>0 AND creatinine>0 AND platelets IS NOT NULL AND pf_ratio IS NOT NULL), eligible AS (SELECT ID FROM complete GROUP BY ID HAVING count(*)>=12) SELECT c.* FROM complete c JOIN eligible e USING(ID) ORDER BY ID,Time"
        model = self.stage("model", model_query, ("panel",), filename="fastlcmm_primary_0_72h_min12.parquet")
        source = f"read_parquet({qs(model)})"
        invalid = self.conn.execute(f"SELECT count(*) FROM {source} WHERE Time<0 OR Time>=72 OR Time!=floor(Time) OR " + " OR ".join(f"NOT isfinite({qi(c)})" for c in MARKERS)).fetchone()[0]
        duplicate = self.conn.execute(f"SELECT count(*) FROM (SELECT ID,Time,count(*) n FROM {source} GROUP BY ID,Time HAVING n>1)").fetchone()[0]
        if invalid or duplicate:
            raise ValueError("Invalid or duplicate model rows")
        counts = self.conn.execute(f"SELECT count(DISTINCT ID),count(*) FROM {source}").fetchone()
        ids = np.array([r[0] for r in self.conn.execute(f"SELECT DISTINCT ID FROM {source} ORDER BY ID").fetchall()], dtype=np.int64)
        if not len(ids) or len(ids) > self.config["max_stage_rows"]:
            raise ValueError("Empty or oversized final input")
        for n in self.config["subset_sizes"]:
            if n > len(ids):
                raise ValueError("Subset size exceeds available subjects; no undersized replacement is emitted")
            chosen = np.sort(np.random.RandomState(self.config["subset_seed"]).choice(ids, n, replace=False))
            # Only up to 300 IDs by default; never print selected IDs.
            query = f"SELECT * FROM {source} WHERE ID IN ({','.join(map(str,chosen))}) ORDER BY ID,Time"
            self.stage("subset_" + str(n), query, ("model",), fmt="CSV", filename=f"reference_subset_n{n}.csv")
        stats = {}
        for c in MARKERS:
            mean, sd = self.conn.execute(f"SELECT avg({qi(c)}),stddev_samp({qi(c)}) FROM {source}").fetchone()
            if not math.isfinite(sd or 0.) or not sd or sd <= 0:
                raise ValueError("Degenerate marker scale")
            stats[c] = {"mean": mean, "sd_ddof1": sd}
        return {"N": counts[0], "L": counts[1], "M": 4, "scale_full": stats,
                "analysis": "Time01=Time/72; recompute mean and sample SD separately for each input at fitting time",
                "claim": "candidate_unverified; run audit_frozen.py against an authorized frozen reference before claiming equivalence"}

    def run(self):
        plan = preflight(self.raw, self.out, self.config)
        if self.out.exists() and not self.resume:
            raise FileExistsError("Output directory exists; use --resume or a fresh directory")
        if self.resume and not (self.out / "manifest.json").exists():
            raise ValueError("Resume requires existing manifest")
        self.out.mkdir(parents=True, exist_ok=True)
        with RunLock(self.out / "run.lock"):
            spill = self.out / "spill"
            spill.mkdir(exist_ok=True)
            self.conn = duckdb.connect(config={"memory_limit": str(self.config["duckdb_memory_mb"]) + "MB", "threads": str(self.config["threads"]), "temp_directory": str(spill), "max_temp_directory_size": str(self.config["spill_limit_mb"]) + "MB", "preserve_insertion_order": "false"})
            self.guard = threading.Thread(target=self.monitor, daemon=True)
            self.guard.start()
            manifest = None
            try:
                self.check()
                # Hash all consumed sources; metadata alone never validates a resume.
                self.stage_name = "source_fingerprints"
                raw_hashes = {t: digest(self.raw / x["file"], self.check) for t, x in plan["tables"].items()}
                code_hashes = {str(p.relative_to(HERE)): digest(p, self.check) for p in sorted([HERE / "pipeline.py", HERE / "audit_frozen.py", HERE / "atomic_io.py", *list((HERE / "rules").glob("*.py"))])}
                identity = {"raw_hashes": raw_hashes, "config": self.config, "code_hashes": code_hashes,
                            "duckdb_version": duckdb.__version__, "numpy_version": np.__version__}
                manifest_path = self.out / "manifest.json"
                if self.resume:
                    self.previous_manifest = json.loads(manifest_path.read_text())
                    if self.previous_manifest["identity"] != identity:
                        raise ValueError("Raw/config/code/runtime changed; resume refused. Use a new run directory.")
                manifest = {"identity": identity, "plan": plan, "status": "running", "restricted_local_outputs": True}
                if not self.resume:
                    atomic_json(manifest_path, manifest)
                result = self.build()
                self.check()
                for table, info in plan["tables"].items():
                    stat = (self.raw / info["file"]).stat()
                    if stat.st_size != info["compressed_bytes"] or stat.st_mtime_ns != info["mtime_ns"]:
                        raise ValueError("Source changed during processing: " + table)
                manifest.update(status="completed_candidate", result=result, artifacts=self.artifacts,
                                elapsed_sec=round(time.monotonic() - self.started, 3), peak_rss_bytes=self.peak_rss)
                atomic_json(manifest_path, manifest)
                self.event("completed", N=result["N"], L=result["L"], M=4, claim=result["claim"])
                return manifest
            except BaseException as exc:
                # Preserve original manifest on rejected resume; failures get separate new records.
                error = {"status": "cancelled" if self.stop.is_set() or isinstance(exc, KeyboardInterrupt) else "failed", "stage": self.stage_name,
                         "reason": self.reason or type(exc).__name__, "completed_stages": self.completed,
                         "elapsed_sec": round(time.monotonic() - self.started, 3), "peak_rss_bytes": self.peak_rss}
                if isinstance(exc, duckdb.OutOfMemoryException):
                    error["engine_resource_error"] = str(exc)
                atomic_json(self.out / ("interruption_" + uuid.uuid4().hex + ".json"), error)
                if manifest is not None and not self.resume:
                    manifest.update(status=error["status"], artifacts=self.artifacts, interruption=error)
                    atomic_json(self.out / "manifest.json", manifest)
                self.event(error["status"], reason=error["reason"], completed_stages=self.completed)
                if self.stop.is_set() or isinstance(exc, KeyboardInterrupt):
                    raise BudgetExceeded(self.reason or "cancelled") from None
                raise
            finally:
                self.done.set()
                self.guard.join(timeout=2)
                self.conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan", "run"])
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--authorized-use", action="store_true", help="Each operator independently holds credentialing, training, research approval and DUA; no credentials are collected")
    args = parser.parse_args()
    config = configuration(args.config)
    if args.command == "plan":
        print(json.dumps(preflight(args.raw_dir, args.out, config), indent=2))
        return 0
    if not args.authorized_use:
        parser.error("run requires --authorized-use after each operator's independent access approval")
    p = Pipeline(args.raw_dir, args.out, config, args.resume)
    signal.signal(signal.SIGINT, lambda *_: p.cancel("SIGINT cancellation"))
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *_: p.cancel("SIGTERM cancellation"))
    try:
        p.run()
        return 0
    except (BudgetExceeded, KeyboardInterrupt):
        return 130
    except Exception as exc:
        # Keep DuckDB source snippets/patient values out of console and event log.
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__,
                          "action": "Review stage and checkpoints locally; source rows are never printed"}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
