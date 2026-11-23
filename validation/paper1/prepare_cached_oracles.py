"""Freeze source and arrange cached R oracles without running R."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(sys.argv[1]).resolve()
ORACLE = ROOT / "validation/reports/release_20260712_k2_rerun/main_parity"
single = ORACLE / "single_n50_t24_moderate_k2_rep5_maxiter50_rworkers1"
multi = ORACLE / "multi_n50_t24_moderate_k2_rep5_maxiter50_rworkers1"
cases = [(name, single, "synthetic_method_suite") for name in
         ("hlme_random_intercept", "hlme_random_slope", "hlme_classmb",
          "lcmm_linear", "lcmm_beta", "lcmm_splines")]
cases += [(name, multi, "multi_marker_suite") for name in
          ("mult_linear_linear", "mult_linear_splines", "mult_linear_beta")]
manifest = []
for name, group, suite in cases:
    reference = group / name
    destination = RUN / "parity" / name
    destination.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for filename in ("input.csv", "r_summary.csv", name + "_r_parameters.csv",
                     name + "_r_postprob.csv"):
        source = reference / filename
        if not source.exists():
            raise FileNotFoundError(source)
        hashes[filename] = hashlib.sha256(source.read_bytes()).hexdigest()
        shutil.copy2(source, destination / filename)
    manifest.append({"case": name, "r_reference": str(reference),
                     "output": str(destination), "suite": suite,
                     "sha256": hashes, "R_execution": False})
source_paths = []
for folder in ("src", "tests", "validation/paper1"):
    source_paths += [p for p in (ROOT / folder).rglob("*.py") if "__pycache__" not in p.parts]
source_paths += [ROOT / "pyproject.toml"]
with zipfile.ZipFile(RUN / "source_before_validation.zip", "x", zipfile.ZIP_DEFLATED) as bundle:
    for path in sorted(source_paths):
        bundle.write(path, path.relative_to(ROOT).as_posix())
(RUN / "oracle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
(RUN / "source_sha256.json").write_text(json.dumps(
    {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
     for p in source_paths}, indent=2), encoding="utf-8")
print(json.dumps({"cached_R_cases": len(manifest), "source_files": len(source_paths),
                  "R_executed": False}))

