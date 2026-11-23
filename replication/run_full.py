"""All public numerical protocols; use --device cuda for the original GPU environment.

SICdb protocols remain separately authorized: see README.md.
"""
import argparse
import subprocess
import sys
from common import HERE, ARCHIVE, HIST
if __name__=='__main__':
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--scope',choices=['public','public-archived','surrogate','public-device','r-parallel','sicdb-pair','sicdb','sicdb-archived','small-real','device','nonlinear','nonlinear-archived','figures'],default='public')
    a,rest=p.parse_known_args()
    if a.scope in {'public','public-archived'}:
        from run_public import main
        sys.argv=[sys.argv[0],*rest,'--group','all',*(['--engine','archived'] if a.scope=='public-archived' else [])]
        main()
    else:
        if a.scope=='surrogate':
            command=[sys.executable,str(HERE/'run_surrogate.py'),*rest]
        elif a.scope=='public-device':
            command=[sys.executable,str(HERE/'run_public_device.py'),*rest]
        elif a.scope=='figures':
            command=[sys.executable,str(HERE/'run_figures.py'),*rest]
        elif a.scope=='r-parallel':
            command=[sys.executable,str(HERE/'run_r_parallel.py'),*rest]
        elif a.scope=='sicdb-pair':
            command=[sys.executable,str(HERE/'run_sicdb_pair.py'),*rest]
        elif a.scope in {'sicdb','small-real'}:
            command=[sys.executable,str(HERE/'run_restricted_current.py'),'--mode',a.scope,*rest]
        elif a.scope=='nonlinear':
            command=[sys.executable,str(HERE/'run_nonlinear.py'),*rest]
        elif a.scope=='device':
            command=[sys.executable,str(HIST/'replicate.py'),'sicdb',*rest]
        else:
            mode={'sicdb-archived':'sicdb','nonlinear-archived':'public'}[a.scope]
            command=[sys.executable,str(ARCHIVE/'replicate.py'),mode,*rest]
        raise SystemExit(subprocess.call(command))
