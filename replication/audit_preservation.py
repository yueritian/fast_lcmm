"""Check the current release, immutable historical sources and original CSVs."""
from encoding_provenance import previous_bytes, check
from hashlib import sha256
import argparse,time
from common import ROOT,ARCHIVE,load,sha,write,finish,fresh_out
from release_source import manifest_path,verify_source,verify_fitting_reference

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out')
    a=p.parse_args()
    started=time.perf_counter()
    out=fresh_out(a.out,'preservation_audit')
    historical_manifest=ARCHIVE/'CURRENT_SOURCE_MANIFEST.json'
    release_manifest=manifest_path(ROOT)
    selected_manifest=release_manifest if release_manifest.exists() else historical_manifest
    release=verify_source(ROOT)
    expected=release['engine_sha256']
    fitting_compatibility=verify_fitting_reference(load(ROOT/'replication/CURRENT_RELEASE_SOURCE.json')['engine_sha256'],ROOT)
    model={name:dict(expected=h,actual=sha(ROOT/name),pass_=sha(ROOT/name)==h)
           for name,h in expected.items()}
    csv=[]
    for record in load(ARCHIVE/'PACKAGE_MANIFEST.json')['files']:
        name=record['path']
        if name.startswith('paper/tables/validation_20261013/') and name.endswith('.csv'):
            path=ROOT/name
            csv.append(dict(path=name,expected=record['sha256'],actual=sha(path),pass_=sha(path)==record['sha256']))
    check(ROOT)
    def original_hash(name):
        path = ARCHIVE/name
        data = previous_bytes(path.relative_to(ROOT).as_posix(), path.read_bytes(), ROOT)
        return sha256(data).hexdigest()
    historical={name:dict(expected=h,actual=original_hash(name),pass_=original_hash(name)==h)
        for name,h in load(historical_manifest)['engine_sha256'].items()}
    passed=(len(model)==len(expected) and all(r['pass_'] for r in model.values()) and
        all(r['pass_'] for r in historical.values()) and len(csv)==13 and all(r['pass_'] for r in csv))
    write(out/'PRESERVATION.json',dict(pass_=passed,model_modules=model,
        fitting_reference_compatibility=fitting_compatibility,
        current_release_manifest=str(selected_manifest),historical_model_modules=historical,
        original_numeric_csv=csv))
    finish(out,started,all_pass=passed,model_modules=len(model),original_numeric_csv=len(csv),
           historical_model_modules=len(historical),
           input_checksums=dict(source_manifest=sha(selected_manifest),historical_manifest=sha(historical_manifest),
                                package_manifest=sha(ARCHIVE/'PACKAGE_MANIFEST.json')),
           random_seed=None,model_jobs=0,R_jobs=0)
    if not passed:raise SystemExit(2)

if __name__=='__main__':main()
