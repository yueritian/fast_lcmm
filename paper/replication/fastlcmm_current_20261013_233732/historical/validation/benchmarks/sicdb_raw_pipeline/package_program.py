"""Export only explicitly allowed public source files; no runtime/data directories."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
ALLOW = [".gitignore", "requirements.txt", "config.json", "frozen_contract.json",
         "historical_sources.json", "THIRD_PARTY_NOTICES.txt", "README.md", "SPEC_AND_EVIDENCE.md",
         "VALIDATION.md", "handoff.json", "pipeline.py", "audit_frozen.py", "test_pipeline.py",
         "package_program.py", "frozen_audit_20261006.json", "archived_panel_audit_20261006.json",
         "synthetic_validation_20261006.json"]
RULES = ["__init__.py", "common.py", "itemids.py", "settings.py", "base_cohort.py", "labs_hourly.py",
         "vitals_hourly.py", "vis_hourly.py", "ventilation_hourly.py", "urine_rtt_hourly.py",
         "rass_hourly.py", "sofa_hourly.py", "antibiotics.py", "sepsis3.py", "septic_shock.py"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    files = ALLOW + ["rules/" + name for name in RULES]
    for name in files:
        source = HERE / name
        if not source.is_file() or source.is_symlink():
            raise ValueError("Missing or symlinked allowed source: " + name)
    manifest = {name: hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in files}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.out, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name in files:
            z.write(HERE/name, "sicdb_raw_pipeline/"+name)
        z.writestr("sicdb_raw_pipeline/PUBLIC_FILES_MANIFEST.json", json.dumps(manifest, indent=2))
    print(json.dumps({"public_source_files":len(files),"sha256":hashlib.sha256(a.out.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
