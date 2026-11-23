"""Exercise package controls and failure retention without model or R execution."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    package, out = args.package.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    checks = []
    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)
    for mode in ("verify", "plan", "preflight"):
        result = subprocess.run([sys.executable, str(package / "replicate.py"), mode], capture_output=True, text=True)
        (out / (mode + ".log")).write_text(result.stdout + result.stderr, encoding="utf-8")
        check(mode + "_exit_success", result.returncode == 0)
    bad_out = out / "must_not_exist"
    result = subprocess.run([sys.executable, str(package / "replicate.py"), "public", "--select", "typo",
                             "--out", str(bad_out)], capture_output=True, text=True)
    check("unknown_selection_rejected_before_output", result.returncode != 0 and not bad_out.exists())
    acceptance = load(package / "replication_acceptance.py", "acceptance_test")
    check("ARI_handles_label_permutation", acceptance.adjusted_rand([1,1,2,2], [2,2,1,1]) == 1)
    check("ARI_rejects_different_partition", acceptance.adjusted_rand([1,1,2,2], [1,2,1,2]) < 1)
    case = out / "numeric_fixture"
    case.mkdir()
    entry = {"name": "fixture", "method": "lcmm_linear"}
    expected = {"r_conv": 1, "fast_BIC": 123.0}
    fields = ["method", "fast_conv", "r_conv", "fast_BIC", "BIC_diff_fast_minus_R", "r_ari"]
    for conv, bic, ari, expect_pass in [(1,123.0001,1,True),(2,123.0001,1,False),(1,123.1,1,False),(1,123.0001,.9,False)]:
        with (case / "comparison_summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerow(dict(zip(fields,["lcmm_linear",conv,1,bic,bic-123,ari])))
        report = acceptance.compare_public(entry, case, expected)
        check(f"numeric_gate_{conv}_{bic}_{ari}", (report["status"] == "pass") == expect_pass)
    truth = out / "truth_fixture"
    truth.mkdir()
    with (truth / "truth_recovery_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["K","BIC","conv","truth_ari"])
        writer.writeheader()
        writer.writerow({"K":2,"BIC":100,"conv":1,"truth_ari":1})
    report = acceptance.compare_truth({"name":"truth","candidate_K":[2,3],"true_K":2}, truth, {2:{"BIC":100},3:{"BIC":110}})
    check("truncated_truth_grid_not_accepted", report["status"] == "fail")
    controller = load(package / "replicate.py", "controller_test")
    plan = json.loads((package / "REPLICATION_PLAN.json").read_text())
    captured = []
    controller.run_job = lambda *a, **kw: captured.append((a, kw))
    synthetic_out = out / "planned_only"
    synthetic_out.mkdir()
    options = SimpleNamespace(select="n50_mult_linear_linear,n500_lcmm_linear", source_snapshot="auto",
        mode="public", device="cpu", with_r=False)
    controller.public_runs(options, synthetic_out, plan)
    check("two_planned_tasks_without_R", len(captured) == 2 and not any(kw.get("allow_r") for _,kw in captured))
    first, second = (list(map(str, a[2])) for a,kw in captured)
    check("small_multi_preserves_original_seed", first[first.index("--seed")+1] == "20260703")
    check("n500_preserves_original_seed", second[second.index("--seed")+1] == "13")
    check("historical_source_selected_per_task", "frozen_20261005" in first[2] and "integrated_20261005" in second[2])
    local_input = out / "fake_rebuilt_input.txt"
    local_input.write_text("Fabricated test fixture, no patient data", encoding="utf-8")
    contract = {"expected_sha256":"original_fake_hash","N":3,"L":12}
    name = "fake.parquet"
    report = {"all_frozen_contracts_pass":True,"candidate_matches_all_computational_inputs":True,
        "files":{name:{"sha256":"original_fake_hash"}},"candidate":{name:{"sha256":controller.digest(local_input),
        "summary":{"N":3,"L":12},"comparison":{"same_ID_Time":True,"values_close":True,"atol":1e-12,"rtol":1e-12}}}}
    audit_file = out / "fake_audit.json"
    audit_file.write_text(json.dumps(report), encoding="utf-8")
    check("semantic_gate_accepts_matching_report", controller.verify_restricted_input(local_input,contract,name,audit_file) == "frozen_semantic_audit_at_1e-12")
    for bad_field, bad_value in [("atol",1e-6),("same_ID_Time",False)]:
        bad_report = json.loads(json.dumps(report))
        bad_report["candidate"][name]["comparison"][bad_field] = bad_value
        audit_file.write_text(json.dumps(bad_report), encoding="utf-8")
        try:
            controller.verify_restricted_input(local_input,contract,name,audit_file)
        except ValueError:
            check("semantic_gate_rejects_"+bad_field,True)
        else:
            raise AssertionError("Unsafe semantic gate accepted "+bad_field)
    wrapper = package / "validation/paper1/run_logged_job.py"
    for name, code, expected_reason in [("intentional_failure", "print('before failure',flush=True); raise SystemExit(7)",None),
        ("intentional_timeout", "import time; print('before timeout',flush=True); time.sleep(30)","timeout")]:
        result = subprocess.run(
            [sys.executable,str(wrapper),"--out",str(out),"--job",name,"--timeout","0.4","--sample-seconds","0.05",
             "--",sys.executable,"-c",code],capture_output=True,text=True)
        status = json.loads((out / "jobs" / name / "status.json").read_text())
        check(name + "_bounded_and_recorded", result.returncode != 0 and status["state"] == "failed" and status["stop_reason"] == expected_reason)
        check(name + "_stdout_survives", "before" in (out / "jobs" / name / "stdout.log").read_text())
    result = subprocess.run([sys.executable,str(wrapper),"--out",str(out),"--job","no_R","--","Rscript","unused.R"],capture_output=True,text=True)
    check("R_refused_without_opt_in", result.returncode != 0 and not (out / "jobs/no_R").exists())
    report = {"checks_passed": len(checks), "checks": checks, "model_jobs": 0, "R_jobs": 0,
              "test_children": "stdlib only: deliberate failure and timeout", "new_device_numerical_replication": "not run"}
    (out / "TEST_REPORT.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
