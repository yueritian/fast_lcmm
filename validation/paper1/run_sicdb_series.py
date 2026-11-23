"""Sequential isolated SICDB fits; completed cases survive later failures."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from run_logged_job import atomic_json

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    parser.add_argument('--input',required=True)
    parser.add_argument('--prefix',required=True)
    parser.add_argument('--ks',default='2,3,4,5')
    parser.add_argument('--rep',type=int,default=20)
    parser.add_argument('--maxiter',type=int,default=50)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--markers',type=int,default=4)
    parser.add_argument('--start-strategies',default=None)
    args=parser.parse_args()
    root=Path(args.out).resolve()
    progress=[]
    controller=root/(args.prefix+'_controller.log')
    with controller.open('x',encoding='utf-8') as stream:
        for k in map(int,args.ks.split(',')):
            job=f'{args.prefix}_k{k}_{args.device}'
            output=root/'sicdb'/job
            command=[sys.executable,str(Path(__file__).with_name('run_logged_job.py')),
                '--out',str(root),'--job',job,'--timeout','1800','--',sys.executable,
                str(Path(__file__).with_name('run_sicdb_case.py')),
                '--input',args.input,'--out',str(output),'--k',str(k),
                '--rep',str(args.rep),'--maxiter',str(args.maxiter),'--device',args.device,
                '--markers',str(args.markers)]
            if args.start_strategies: command+=['--start-strategies',args.start_strategies]
            code=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT).returncode
            stream.flush()
            result=json.loads((output/'summary.json').read_text()) if (output/'summary.json').exists() else None
            row={'job':job,'exit_code':code,'summary':result}
            progress.append(row)
            atomic_json(root/(args.prefix+'_progress.json'),progress)
            print(json.dumps(row),flush=True)
            if code: return code
    return 0

if __name__=='__main__': raise SystemExit(main())
