"""CPU-only representative replication; no CUDA or R execution required."""
import os
import sys
from run_public import main
if __name__=='__main__':
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    if '--with-r' in sys.argv:
        raise SystemExit('Default profile does not execute R; use run_full.py --with-r')
    if '--device' in sys.argv:
        raise SystemExit('Default profile is CPU only; use run_full.py for a device choice')
    sys.argv.extend(['--group','default','--device','cpu','--total-timeout-sec','3600'])
    main()
