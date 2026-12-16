"""Verify release identity, then run bounded SE/API/delivery contracts without fitting."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from email.parser import BytesParser
from release_source import verify_source

ROOT=Path(__file__).resolve().parents[1]


def write(path,value):
    temporary=path.with_suffix(path.suffix+'.partial')
    with temporary.open('w',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--package-path',type=Path,help='Optional isolated wheel installation directory')
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args();out=args.out.resolve()
    release=verify_source(ROOT)
    if not args.worker:
        out.mkdir(parents=True,exist_ok=False)
        started=time.perf_counter()
        citation=(ROOT/'CITATION.cff').read_text('utf-8')
        assert re.search(r'^version: "'+re.escape(release['version'])+'"$',citation,re.M)
        wheel=ROOT/release['wheel']
        if 'wheel_sha256' in release:
            assert hashlib.sha256(wheel.read_bytes()).hexdigest()==release['wheel_sha256']
        with zipfile.ZipFile(wheel) as archive:
            for name,digest in release['source_sha256'].items():
                assert hashlib.sha256(archive.read(name.removeprefix('src/'))).hexdigest()==digest,name
            metadata=next(n for n in archive.namelist() if n.endswith('.dist-info/METADATA'))
            assert BytesParser().parsebytes(archive.read(metadata))['Version']==release['version']
        command=[sys.executable,'-X','utf8',str(ROOT/'replication/logged_job.py'),'--out',str(out),
                 '--job','release_contracts','--timeout','180','--max-rss-gib','1.4','--',
                 sys.executable,'-X','utf8',str(Path(__file__).resolve()),'--worker','--out',str(out)]
        if args.package_path:command+=['--package-path',str(args.package_path.resolve())]
        result=subprocess.run(command,cwd=ROOT)
        write(out/'ACCEPTANCE.json',dict(version=release['version'],tag=release['tag'],
            release_manifest_sha256=hashlib.sha256((ROOT/'replication/RELEASE_SOURCE.json').read_bytes()).hexdigest(),
            wheel_sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),exit_code=result.returncode,
            model_fits=0,R_runs=0,random_seed='No sampling or optimizer calls',
            elapsed_sec=time.perf_counter()-started,python=sys.version))
        raise SystemExit(result.returncode)
    for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[name]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    package=args.package_path.resolve() if args.package_path else ROOT/'src'
    sys.path.insert(0,str(package));os.chdir(ROOT)
    import fast_lcmm
    import torch
    import pytest
    from fast_lcmm import inference_mult
    assert fast_lcmm.__version__==release['version']
    assert Path(fast_lcmm.__file__).resolve().is_relative_to(package.resolve())
    assert hashlib.sha256(Path(inference_mult.__file__).read_bytes()).hexdigest()==release['source_sha256']['src/fast_lcmm/inference_mult.py']
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    def forbidden(*unused,**kwargs):raise AssertionError('Release contracts must not fit or optimize')
    import fast_lcmm._multlcmm as fitting
    fitting._fit_one=forbidden;torch.optim.LBFGS.step=forbidden;torch.optim.Adam.step=forbidden
    write(out/'IMPORTED_SOURCE.json',dict(version=fast_lcmm.__version__,package=str(fast_lcmm.__file__),
         inference=str(inference_mult.__file__),torch=torch.__version__,python=sys.version))
    tests=['tests/test_sicdb_reference.py','tests/test_ascii_sources.py','tests/test_acceptance_intervals.py','tests/test_information_solver_regression.py',
           'tests/test_inference_mult.py','tests/test_public_api.py','tests/test_release_source.py',
           'tests/test_job_logger.py','tests/test_replication_atomic_io.py','tests/test_replication_resource_resume.py']
    raise SystemExit(pytest.main([*tests,'-q','--junitxml='+str(out/'tests.xml')]))


if __name__=='__main__':
    try:
        main()
    except Exception:
        if '--out' in sys.argv:
            import traceback
            folder=Path(sys.argv[sys.argv.index('--out')+1]).resolve()
            if folder.is_dir():
                with (folder/'validation_error.log').open('a',encoding='utf-8') as stream:
                    stream.write(traceback.format_exc())
        raise
