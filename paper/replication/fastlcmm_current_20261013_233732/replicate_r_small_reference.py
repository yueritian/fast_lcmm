"""Explicitly opted-in, resource-bounded R high-K reference on authorized input."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-r',action='store_true');parser.add_argument('--authorized-sicdb',action='store_true')
    parser.add_argument('--sicdb-subset50',required=True);parser.add_argument('--sicdb-audit-report')
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--rscript',default='Rscript')
    parser.add_argument('--timeout-sec',type=float,default=1800);parser.add_argument('--fast-results',type=Path)
    args=parser.parse_args()
    if not args.with_r:parser.error('R is disabled; explicitly opt in with --with-r')
    if not args.authorized_sicdb:parser.error('Your own SICdb authorization is required')
    if args.timeout_sec<=0:parser.error('Timeout must be positive')
    import psutil
    from replicate import guarded_input,load,verify
    verify();inp=Path(args.sicdb_subset50).resolve()
    guarded_input(inp,load(ROOT/'contracts/subset50.json'),args.sicdb_audit_report)
    out=args.out.resolve()
    if out==ROOT or ROOT in out.parents:parser.error('Keep restricted outputs outside the source package')
    out.mkdir(parents=True,exist_ok=False)
    target=out/'r_reference'
    command=[args.rscript,'--vanilla',str(ROOT/'validation/benchmarks/sicdb_showcase/scripts/run_r_lcmm_reference_portable.R'),
        '--input',str(inp),'--out',str(target),'--log-dir',str(out/'R_logs'),
        '--subset','50','--k-values','2,3,4,5','--rep','5','--maxiter','10','--minit-maxiter','80',
        '--workers','1','--outcome-set','core2','--time-spec','quadratic','--run-label','sameparams','--seed','20260703']
    (out/'R_PROTOCOL.json').write_text(json.dumps(dict(command=command,original_model_settings_preserved=True,
        input_not_redistributed=True,raw_program='run_r_lcmm_reference.R',reference_generation=True),indent=2),encoding='utf-8')
    subprocess.run([sys.executable,'-X','utf8',str(ROOT/'validation/paper1/run_logged_job.py'),
        '--out',str(out),'--job','R_small_reference','--timeout',str(args.timeout_sec),'--max-rss-gib','3','--sample-seconds','0.5',
        '--allow-r','--',*command],check=True)
    if args.fast_results:
        import pandas as pd
        from sklearn.metrics import adjusted_rand_score
        records=[]
        for budget,stem in [('low','mode3_low'),('regular','mode3_regular')]:
            for k in (3,4,5):
                fast=args.fast_results/f'{stem}_K{k}';rdir=target/f'K{k}'
                if not (fast/'RESULT.json').is_file():continue
                rsummary=pd.read_csv(rdir/'r_sameparams_summary.csv').iloc[0]
                rclasses=pd.read_csv(rdir/'r_sameparams_classes.csv').rename(columns={'ID':'subject_id'})
                fclasses=pd.read_csv(fast/'postprob.csv');joined=fclasses[['subject_id','class']].merge(rclasses,on='subject_id',validate='one_to_one')
                if len(joined)!=len(fclasses) or len(joined)!=len(rclasses):raise ValueError('R/Fast subject sets differ')
                result=load(fast/'RESULT.json')
                records.append(dict(K=k,budget=budget,R_BIC=float(rsummary.BIC),Fast_BIC=result['BIC'],
                     delta_BIC=result['BIC']-float(rsummary.BIC),R_conv=int(rsummary['conv']),Fast_conv=result['conv'],
                     ARI_R=adjusted_rand_score(joined.r_class,joined['class'])))
        pd.DataFrame(records).to_csv(out/'NEW_R_FAST_ENDPOINT_COMPARISON.csv',index=False)
if __name__=='__main__':main()
