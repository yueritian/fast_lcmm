"""Compare new-device outputs with published aggregates; never fit a model."""
from __future__ import annotations
import csv
import json
import math
from pathlib import Path


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def close(observed, expected, tolerance=0.001):
    a, b = number(observed), number(expected)
    return a is not None and b is not None and abs(a - b) <= tolerance


def compare_public(entry, directory, expectation):
    path = directory / "comparison_summary.csv"
    if not path.is_file():
        return {"name": entry["name"], "status": "missing", "file": str(path)}
    candidates = [r for r in rows(path) if r.get("method") == entry["method"]]
    if len(candidates) != 1:
        return {"name": entry["name"], "status": "fail", "reason": "Expected exactly one model row"}
    row = candidates[0]
    excluded = number(expectation["r_conv"]) != 1
    checks = {"Fast_strict_convergence": number(row.get("fast_conv")) == 1,
              "published_Fast_BIC": close(row.get("fast_BIC"), expectation["fast_BIC"])}
    if not excluded:
        checks.update(R_strict_convergence=number(row.get("r_conv")) == 1,
                      abs_BIC_difference_vs_R_below_0_001=close(row.get("BIC_diff_fast_minus_R"), 0),
                      ARI_vs_R_equals_one=close(row.get("r_ari"), 1, 1e-12))
    return {"name": entry["name"], "status": "excluded_R_not_converged" if excluded and all(checks.values()) else
            ("pass" if all(checks.values()) else "fail"), "checks": checks,
            "new_Fast_BIC": number(row.get("fast_BIC")), "published_Fast_BIC": expectation["fast_BIC"],
            "new_elapsed_sec": number(row.get("fast_time_sec")),
            "R_reference": "new single-worker run" if (directory / "R_RECOMPUTED.json").exists()
            else "packaged frozen numerical reference; cached R time is not a paired speed benchmark"}


def compare_truth(entry, directory, expectations):
    path = directory / "truth_recovery_summary.csv"
    if not path.exists():
        return {"name": entry["name"], "status": "missing", "file": str(path)}
    data = rows(path)
    by_k = {int(r["K"]): r for r in data}
    complete = len(data) == len(by_k) and sorted(by_k) == sorted(entry["candidate_K"])
    finite = bool(data) and all(number(r.get("BIC")) is not None for r in data)
    selected = min(data, key=lambda r: float(r["BIC"])) if finite else {}
    selected_k = int(selected["K"]) if selected else None
    checks = {"all_candidate_K_completed": complete, "finite_BIC": finite,
              "selected_K_matches_truth": selected_k == entry["true_K"],
              "selected_model_strict_convergence": number(selected.get("conv")) == 1,
              "selected_ARI_equals_one": close(selected.get("truth_ari"), 1, 1e-12)}
    numerical = {str(k): close(by_k.get(k, {}).get("BIC"), exp["BIC"])
                 for k, exp in expectations.items()}
    return {"name": entry["name"], "status": "pass" if all(checks.values()) else "fail",
            "checks": checks, "candidate_BIC_matches": numerical,
            "all_candidate_BIC_match": all(numerical.values()),
            "candidate_conv": {str(k): number(r["conv"]) for k, r in by_k.items()},
            "selected_K": selected_k,
            "note": "Scientific recovery and exact candidate numerical agreement are reported separately; unconverged candidates are retained."}


def compare_sicdb(directory, expected):
    path = directory / "summary.json"
    if not path.exists():
        return {"name": directory.name, "status": "missing", "file": str(path)}
    row = json.loads(path.read_text(encoding="utf-8"))
    checks = {"strict_convergence": row.get("conv") == 1,
              "BIC_matches": close(row.get("BIC"), expected["BIC"]),
              "N_matches": row.get("subjects") == expected["N"],
              "L_matches": row.get("rows") == expected["L"],
              "K_matches": row.get("K") == expected["K"]}
    return {"name": directory.name, "status": "pass" if all(checks.values()) else "fail",
            "checks": checks, "new_BIC": row.get("BIC"), "published_BIC": expected["BIC"],
            "new_elapsed_sec": row.get("elapsed_sec"),
            "limitation": "Aggregate numerical comparison only; no original admission-level labels are redistributed."}


def adjusted_rand(a, b):
    from collections import Counter
    if len(a) != len(b):
        raise ValueError("Class vector lengths differ")
    if len(a) < 2:
        return 1.0
    choose = lambda c: sum(v * (v - 1) / 2 for v in c.values())
    cells, sa, sb = choose(Counter(zip(a, b))), choose(Counter(a)), choose(Counter(b))
    pairs = len(a) * (len(a) - 1) / 2
    expectation, maximum = sa * sb / pairs, (sa + sb) / 2
    return 1.0 if maximum == expectation else (cells - expectation) / (maximum - expectation)


def compare_device_pair(root, cpu_name, gpu_name):
    import pandas as pd
    import torch
    cpu, gpu = root / cpu_name, root / gpu_name
    required = [cpu / "summary.json", gpu / "summary.json", cpu / "posteriors.parquet", gpu / "posteriors.parquet"]
    if not all(p.exists() for p in required):
        return {"name": cpu_name + "_vs_cuda", "status": "missing"}
    c, g = (json.loads(p.read_text(encoding="utf-8")) for p in required[:2])
    cp, gp = pd.read_parquet(required[2]), pd.read_parquet(required[3])
    joined = cp[["ID", "class"]].merge(gp[["ID", "class"]], on="ID", validate="one_to_one", suffixes=("_cpu", "_gpu"))
    same_subjects = len(joined) == len(cp) == len(gp)
    ari = adjusted_rand(joined["class_cpu"].tolist(), joined["class_gpu"].tolist()) if same_subjects else None
    cstarts, gstarts = sorted((cpu / "checkpoints").glob("initial_*.pt")), sorted((gpu / "checkpoints").glob("initial_*.pt"))
    same_initial = len(cstarts) == len(gstarts) == 5
    for a, b in zip(cstarts, gstarts):
        x, y = torch.load(a, weights_only=False, map_location="cpu"), torch.load(b, weights_only=False, map_location="cpu")
        same_initial = same_initial and x["input_sha256"] == y["input_sha256"] and x["K"] == y["K"]
        same_initial = same_initial and x["state_dict"].keys() == y["state_dict"].keys() and all(
            torch.equal(v, y["state_dict"][k]) for k, v in x["state_dict"].items())
    checks = {"both_strict_convergence": c.get("conv") == g.get("conv") == 1,
              "same_initial_tensors": same_initial, "same_subjects": same_subjects,
              "ARI_equals_one": close(ari, 1, 1e-12), "paired_BIC": close(c.get("BIC"), g.get("BIC"))}
    return {"name": cpu_name + "_vs_cuda", "status": "pass" if all(checks.values()) else "fail", "checks": checks,
            "ARI": ari, "cpu_mixture_sec": c.get("mixture_elapsed_sec"), "gpu_mixture_sec": g.get("mixture_elapsed_sec"),
            "timing": "Initialization excluded; timings need not match original hardware"}


def collect(package, result_dir, selection=None):
    plan = json.loads((package / "REPLICATION_PLAN.json").read_text(encoding="utf-8"))
    exp = json.loads((package / "EXPECTED_RESULTS.json").read_text(encoding="utf-8"))
    selected = set(selection or [])
    results = []
    for entry in plan["public_cases"]:
        if (not selected and not (result_dir / entry["name"]).exists()) or (selected and entry["name"] not in selected):
            continue
        results.append(compare_public(entry, result_dir / entry["name"], exp["public"][entry["name"]]))
    for entry in plan["truth_cases"]:
        if (not selected and not (result_dir / entry["name"]).exists()) or (selected and entry["name"] not in selected):
            continue
        expected = {int(k): v for k, v in exp["truth"][entry["name"]].items()}
        results.append(compare_truth(entry, result_dir / entry["name"], expected))
    for name, expected in exp["sicdb"].items():
        if (not selected and not (result_dir / name).exists()) or (selected and name not in selected):
            continue
        results.append(compare_sicdb(result_dir / name, expected))
    if not selected and (result_dir / "device_n300_r1_cpu").exists():
        for repeat in range(1, 4):
            results.append(compare_device_pair(result_dir, f"device_n300_r{repeat}_cpu", f"device_n300_r{repeat}_cuda"))
        results.append(compare_device_pair(result_dir, "device_full_cpu", "device_full_cuda"))
        kernel = result_dir / "fixed_kernel/summary.json"
        if kernel.exists():
            summary = json.loads(kernel.read_text(encoding="utf-8"))
            checks = {"LL_difference_below_1e-6": close(summary.get("absolute_negative_loglik_difference"), 0, 1e-6),
                      "gradient_difference_below_1e-6": close(summary.get("max_absolute_gradient_difference"), 0, 1e-6)}
            results.append({"name": "fixed_kernel", "status": "pass" if all(checks.values()) else "fail", "checks": checks})
        else:
            results.append({"name": "fixed_kernel", "status": "missing"})
    missing = sorted(selected - {r["name"] for r in results})
    results.extend({"name": n, "status": "missing", "reason": "No comparison contract or output"} for n in missing)
    failures = [r["name"] for r in results if r["status"] in {"fail", "missing"}]
    jobs = []
    for p in sorted((result_dir / "jobs").glob("*/status.json")):
        j = json.loads(p.read_text(encoding="utf-8"))
        jobs.append({k: j.get(k) for k in ("job", "state", "stop_reason", "elapsed_sec", "peak_rss_bytes")})
    job_failures = [j["job"] for j in jobs if j["state"] != "completed" and not
                    (j["job"] == "R_full_budget" and j["stop_reason"] == "timeout")]
    return {"results": results, "jobs": jobs, "failures": failures, "job_failures": job_failures,
            "numeric_acceptance_pass": bool(results) and not failures and not job_failures,
            "full_manuscript_reproduced": False,
            "scope": "Only selected/completed tasks are assessed; inspect missing scope separately.",
            "timing": "Times and memory are descriptive new-device measurements, not equality criteria."}
