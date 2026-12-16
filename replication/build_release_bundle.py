"""Package one committed release with complete file checksums; no local data."""
from pathlib import Path,PurePosixPath
import argparse
import hashlib
import json
import subprocess
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commit',default='HEAD')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();started=time.perf_counter()
    commit=git('rev-parse',args.commit+'^{commit}').decode().strip()
    names=git('ls-tree','-r','--name-only','-z',commit).decode('utf-8').strip('\0').split('\0')
    release=json.loads(git('show',commit+':replication/RELEASE_SOURCE.json'))
    output=args.out.resolve()
    if output.exists():raise FileExistsError('Choose a new archive path: '+str(output))
    output.parent.mkdir(parents=True,exist_ok=True)
    rows=[]
    # Read exact committed bytes; never enumerate untracked author/data folders.
    process=subprocess.Popen(['git','archive','--format=tar',commit],cwd=ROOT,stdout=subprocess.PIPE)
    import tarfile
    temporary=output.with_suffix(output.suffix+'.partial')
    with tarfile.open(fileobj=process.stdout,mode='r|') as source,zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for member in source:
            if member.isdir():continue
            name=member.name;parts=PurePosixPath(name).parts
            if (not member.isfile() or name not in names or '..' in parts or
                {'.git','local','replication_results'}.intersection(parts) or
                PurePosixPath(name).suffix.lower() in {'.pt','.rds','.rdata','.parquet','.duckdb','.db'}):
                raise ValueError('Unexpected path/type in public source: '+name)
            data=source.extractfile(member).read()
            archive.writestr(name,data)
            rows.append(dict(path=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
        assert {r['path'] for r in rows}==set(names)
        start='''# FastLCMM {version}

This archive contains the complete committed software, documentation, examples,
public replication programs, reference inputs and aggregate evidence.
Fitting and multivariate SE are provided by the same package.

Fixed source tag: {tag}
Source commit: {commit}

## Install and check

Use Python 3.11 and a CPU or CUDA PyTorch build suitable for this device.
From this directory:

```text
python -m pip install ".[dev,validation]"
python -m pip install -r replication/requirements-replication.txt
python replication/validate_release.py --out replication_results/release_checks
python replication/audit_preservation.py
```

The release check runs SE/API/provenance/logging contracts. It starts no R or
model optimization. To perform fitting and inference from generated input:

```text
python paper/examples/two_marker_example.py --fit --out replication_results/example
```

That example saves K=1\u20133 fits and produces K=2 SE. Full numerical/scale protocols
and authorized SICdb entry points are described in replication/README.md.
Clinical records and clinical fitted states are not included.

RELEASE_SOURCE.json identifies the current source and wheel. Dated manifests,
reference engines and older wheels under archival materials preserve their
original evidence; install {version} for the current workflow.

## Verify the archive

PUBLIC_BUNDLE_MANIFEST.json covers every committed file. Verification can also
extract to a new, empty destination without overwriting existing work:

```text
python replication/verify_bundle.py --bundle PATH_TO_THIS_ZIP --report NEW_REPORT.json
```
'''.format(version=release['version'],tag=release['tag'],commit=commit)
        archive.writestr('START_HERE.md',start)
        manifest=dict(version=release['version'],tag=release['tag'],git_commit=commit,files=rows,
                      patient_rows_included=False,clinical_fitted_states_included=False)
        archive.writestr('PUBLIC_BUNDLE_MANIFEST.json',json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    if process.wait()!=0:raise RuntimeError('Git archive failed; partial output retained')
    temporary.replace(output)
    print(json.dumps(dict(archive=str(output),version=release['version'],git_commit=commit,
                          files=len(rows),bytes=output.stat().st_size,
                          elapsed_sec=time.perf_counter()-started,python=sys.version,model_jobs=0,R_jobs=0)))


if __name__=='__main__':main()
