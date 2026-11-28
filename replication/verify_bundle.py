"""Check a public delivery ZIP and optionally extract it into a new directory.

This verifies packaging and source provenance, not statistical reproduction.
Existing directories and files are never overwritten or deleted.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import sys
import time
import zipfile
from email.parser import BytesParser


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(bundle, extract_to=None):
    started=time.perf_counter()
    with zipfile.ZipFile(bundle) as archive:
        names=archive.namelist()
        if len(names)!=len(set(names)):
            raise ValueError('Duplicate archive paths')
        for name in names:
            parts=PurePosixPath(name).parts
            if not parts or name.startswith('/') or '\\' in name or '..' in parts or any(':' in part for part in parts):
                raise ValueError('Unsafe archive path: '+name)
            if {'.git','local','replication_results'}.intersection(parts):
                raise ValueError('Runtime/private directory in public package: '+name)
            if PurePosixPath(name).suffix.lower() in {'.pt','.rds','.rdata','.parquet','.duckdb','.db'}:
                raise ValueError('Unexpected binary state/data file: '+name)
        if archive.testzip() is not None:
            raise ValueError('ZIP CRC failure')
        manifest_bytes=archive.read('PUBLIC_BUNDLE_MANIFEST.json')
        manifest=json.loads(manifest_bytes)
        records=manifest['files'];listed=[r['path'] for r in records]
        if len(listed)!=len(set(listed)):
            raise ValueError('Duplicate manifest paths')
        if set(names)!=set(listed)|{'START_HERE.md','PUBLIC_BUNDLE_MANIFEST.json'}:
            raise ValueError('Manifest/archive file coverage differs')
        for row in records:
            data=archive.read(row['path'])
            if len(data)!=row['bytes'] or digest(data)!=row['sha256']:
                raise ValueError('File checksum/size mismatch: '+row['path'])
            if row['path'].endswith('.docx'):
                with zipfile.ZipFile(io.BytesIO(data)) as docx:
                    if docx.testzip() is not None:
                        raise ValueError('DOCX CRC failure: '+row['path'])
        source_manifest=('replication/RELEASE_SOURCE.json' if 'replication/RELEASE_SOURCE.json' in names
                         else 'replication/CURRENT_RELEASE_SOURCE.json')
        release=json.loads(archive.read(source_manifest))
        if 'wheel_sha256' in release and digest(archive.read(release['wheel']))!=release['wheel_sha256']:
            raise ValueError('Wheel checksum differs from the release manifest')
        with zipfile.ZipFile(io.BytesIO(archive.read(release['wheel']))) as wheel:
            metadata=next(n for n in wheel.namelist() if n.endswith('.dist-info/METADATA'))
            if BytesParser().parsebytes(wheel.read(metadata))['Version']!=release['version']:
                raise ValueError('Wheel metadata version differs from the release')
            for name,expected in release['engine_sha256'].items():
                if digest(archive.read(name))!=expected or digest(wheel.read(name.removeprefix('src/')))!=expected:
                    raise ValueError('Model source/wheel mismatch: '+name)
            for name,expected in release.get('source_sha256',{}).items():
                if digest(archive.read(name))!=expected or digest(wheel.read(name.removeprefix('src/')))!=expected:
                    raise ValueError('Release source checksum mismatch: '+name)
        if extract_to is not None:
            extract_to=Path(extract_to).resolve()
            if extract_to.exists():
                raise ValueError('Extraction requires a new destination directory')
            extract_to.mkdir(parents=True)
            for name in names:
                target=(extract_to/name).resolve()
                if not target.is_relative_to(extract_to):
                    raise ValueError('Extraction escaped destination')
                target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('xb') as stream:
                    stream.write(archive.read(name))
    return dict(bundle=str(Path(bundle).resolve()),bundle_sha256=digest(Path(bundle).read_bytes()),
        manifest_sha256=digest(manifest_bytes),manifest_files=len(records),
        crc_pass=True,all_manifest_hashes_pass=True,source_and_wheel_modules=len(release['engine_sha256']),
        restricted_runtime_directories_present=False,restricted_binary_formats_present=False,
        extraction=str(extract_to) if extract_to else None,
        input_checksums={'public_manifest':digest(manifest_bytes)},random_seed=None,
        random_seed_note='No random sampling or model fitting',
        actual_elapsed_sec=time.perf_counter()-started,
        software_versions={'python':sys.version},model_jobs=0,R_jobs=0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--extract-to',type=Path)
    p.add_argument('--report',type=Path)
    a=p.parse_args();report=verify(a.bundle,a.extract_to)
    text=json.dumps(report,ensure_ascii=False,indent=2)
    if a.report:
        a.report.parent.mkdir(parents=True,exist_ok=True)
        with a.report.open('x',encoding='utf-8') as stream:stream.write(text+'\n')
    print(text)


if __name__=='__main__':
    main()
