"""Read-only frozen/candidate comparison. Writes aggregate evidence, never ID lists."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np

HERE = Path(__file__).resolve().parent
MARKERS = ["log_lactate", "log_creatinine", "neg_platelets", "neg_pf_ratio"]
COLS = ["ID", "Time", *MARKERS]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(con, path):
    # The frozen input is small; bound before fetching into memory.
    quoted = "'" + str(path).replace("'", "''") + "'"
    relation = f"read_parquet({quoted})" if path.suffix == ".parquet" else f"read_csv({quoted}, header=true)"
    if con.execute(f"SELECT count(*) FROM {relation}").fetchone()[0] > 500_000:
        raise ValueError("Audit limited to 500,000 rows per file")
    return con.execute(f"SELECT {','.join(COLS)} FROM {relation} ORDER BY ID,Time").fetchnumpy()


def matrix(data):
    if any(np.ma.isMaskedArray(data[c]) and np.ma.getmaskarray(data[c]).any() for c in COLS):
        raise ValueError('Null values cannot pass a complete-input audit')
    return np.column_stack([data[c] for c in COLS]).astype("<f8")


def describe(data):
    values = matrix(data)
    ids, counts = np.unique(values[:, 0], return_counts=True)
    keys = values[:, :2].copy(order="C")
    return {
        "N": len(ids), "L": len(values), "M": 4,
        "min_hours": int(counts.min()) if len(counts) else 0,
        "max_hours": int(counts.max()) if len(counts) else 0,
        "unique_ID_Time": len(np.unique(keys, axis=0)) == len(values),
        "finite": bool(np.isfinite(values).all()),
        "Time_in_0_72": bool(((values[:, 1] >= 0) & (values[:, 1] < 72)).all()),
        "Time_integer": bool((values[:, 1] == np.floor(values[:, 1])).all()),
        "ID_Time_sha256": hashlib.sha256(keys.tobytes()).hexdigest(),
        "numeric_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
        "scale": {c: {"mean": float(data[c].mean()), "sd_ddof1": float(data[c].std(ddof=1))} for c in MARKERS},
    }


def compare(a, b, atol=1e-12, rtol=1e-12):
    x, y = matrix(a), matrix(b)
    keys_equal = x.shape == y.shape and np.array_equal(x[:, :2], y[:, :2])
    report = {"same_shape": x.shape == y.shape, "same_ID_Time": keys_equal,
              "atol": atol, "rtol": rtol, "values_close": False, "values_exact": False}
    if keys_equal:
        report.update(values_close=bool(np.allclose(x[:, 2:], y[:, 2:], atol=atol, rtol=rtol)),
                      values_exact=bool(np.array_equal(x[:, 2:], y[:, 2:])),
                      max_abs_difference=float(np.max(np.abs(x[:, 2:] - y[:, 2:]))) if len(x) else 0.)
    return report


def audit(reference_dir, candidate_dir=None):
    contract = json.loads((HERE / "frozen_contract.json").read_text())
    con = duckdb.connect(config={"memory_limit": "512MB", "threads": "1"})
    try:
        data, result = {}, {"files": {}, "candidate": {}, "patient_rows_exported": False}
        for name, expected in contract["files"].items():
            path = reference_dir / name
            data[name] = load(con, path)
            info = describe(data[name])
            info["sha256"] = sha256(path)
            info["frozen_contract_pass"] = info["sha256"] == expected["sha256"] and all(info[k] == expected[k] for k in ("N", "L", "M"))
            result["files"][name] = info
            if candidate_dir:
                candidate = load(con, candidate_dir / name)
                result["candidate"][name] = {"summary": describe(candidate), "comparison": compare(data[name], candidate), "sha256": sha256(candidate_dir / name)}
        full = data["fastlcmm_primary_0_72h_min12.parquet"]
        all_ids = np.unique(full["ID"])
        discovery = {}
        for n in (50, 300):
            small = data[f"reference_subset_n{n}.csv"]
            selected = np.unique(small["ID"])
            member = np.isin(full["ID"], selected)
            discovery[str(n)] = {"all_rows_equal_full_selection": compare(small, {k: v[member] for k, v in full.items()}),
                                 "rules_matching_ID_set": []}
            options = {"sorted_first": all_ids[:n], "sorted_last": all_ids[-n:]}
            for seed in (42, 20260628, 20260701, 20260702, 20260703):
                options[f"numpy_RandomState_choice_seed_{seed}"] = np.random.RandomState(seed).choice(all_ids, n, replace=False)
            for label, chosen in options.items():
                if np.array_equal(np.sort(chosen), selected):
                    discovery[str(n)]["rules_matching_ID_set"].append(label)
        result["subset_rule_evidence"] = discovery
        result["all_frozen_contracts_pass"] = all(x["frozen_contract_pass"] for x in result["files"].values())
        result["candidate_matches_all_computational_inputs"] = bool(candidate_dir) and result["all_frozen_contracts_pass"] and all(
            x["comparison"]["same_ID_Time"] and x["comparison"]["values_close"] for x in result["candidate"].values())
        return result
    finally:
        con.close()


def audit_canonical(candidate_dir, contract_path=None, descriptor_path=None):
    """Verify sorted numeric fingerprints without access to the author's frozen files."""
    contract = json.loads((contract_path or HERE/'frozen_contract.json').read_text(encoding='utf-8'))
    descriptor = json.loads((descriptor_path or HERE/'frozen_audit_20261006.json').read_text(encoding='utf-8'))
    if set(contract['files']) != set(descriptor['files']):
        raise ValueError('Published canonical descriptor does not match the frozen contract')
    result = dict(files={}, candidate={}, patient_rows_exported=False, subset_rule_evidence={},
        verification_method='published_sorted_little_endian_float64_SHA256',
        reference_files_read=False, contract_sha256=sha256(contract_path or HERE/'frozen_contract.json'),
        descriptor_sha256=sha256(descriptor_path or HERE/'frozen_audit_20261006.json'))
    con = duckdb.connect(config={'memory_limit':'512MB','threads':'1'})
    try:
        for name, expected in contract['files'].items():
            frozen = descriptor['files'][name]
            if any(frozen[k] != expected[k] for k in ('sha256','N','L','M')):
                raise ValueError('Canonical descriptor metadata differs from the published contract')
            path = candidate_dir/name
            info = describe(load(con,path))
            shape = all(info[k] == expected[k] for k in ('N','L','M'))
            keys = shape and info['ID_Time_sha256'] == frozen['ID_Time_sha256']
            numeric = keys and info['numeric_sha256'] == frozen['numeric_sha256']
            valid = all(info[k] for k in ('unique_ID_Time','finite','Time_in_0_72','Time_integer'))
            comparison = dict(same_shape=shape, same_ID_Time=keys, values_close=numeric and valid,
                values_exact=numeric and valid, atol=0., rtol=0.,
                canonical_numeric_sha256_match=numeric,
                method='canonical numeric fingerprint; no paired reference rows read')
            result['files'][name] = dict(frozen, frozen_contract_pass=True,
                reference_file_hash_recomputed_this_run=False)
            result['candidate'][name] = dict(summary=info,comparison=comparison,sha256=sha256(path))
        result['all_frozen_contracts_pass'] = True
        result['candidate_matches_all_computational_inputs'] = all(
            r['comparison']['values_exact'] for r in result['candidate'].values())
        return result
    finally:
        con.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reference-dir", type=Path)
    mode.add_argument("--canonical-only", action='store_true',
        help='Verify rebuilt inputs against public canonical fingerprints; no frozen records required')
    p.add_argument("--candidate-dir", type=Path)
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    if a.canonical_only and not a.candidate_dir:
        p.error('--canonical-only requires --candidate-dir')
    result = audit_canonical(a.candidate_dir) if a.canonical_only else audit(a.reference_dir, a.candidate_dir)
    a.report.parent.mkdir(parents=True, exist_ok=True)
    with a.report.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps({"frozen_contracts_pass": result["all_frozen_contracts_pass"],
                      "candidate_matches": result["candidate_matches_all_computational_inputs"],
                      "subset_rules": {n: x["rules_matching_ID_set"] for n, x in result["subset_rule_evidence"].items()}}))
    return 0 if result["all_frozen_contracts_pass"] and (not a.candidate_dir or result["candidate_matches_all_computational_inputs"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
