"""CPU tutorial from simulate_lcmm; generated labels never enter fitting."""
import argparse
from pathlib import Path
import sys
import time
from common import ROOT, fresh_out, sha, finish

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out')
    a=p.parse_args()
    started=time.perf_counter()
    out=fresh_out(a.out,'tutorial')
    sys.path.insert(0,str(ROOT/'src'))
    import torch
    torch.set_num_threads(1)
    from fast_lcmm import hlme,simulate_lcmm,summarytable
    data=simulate_lcmm(n_subjects=50,n_timepoints=10,n_classes=2,seed=42).drop(columns=['true_class'])
    inp=out/'input.csv'
    data.to_csv(inp,index=False,float_format='%.17g')
    controls=dict(data=data,fixed='Y ~ Time',subject='ID',random='~ 1',
        device='cpu',dtype='float64',seed=13,verbose=False)
    m1=hlme(ng=1,rep=1,maxiter=100,**controls)
    torch.save(m1,out/'K1.pt')
    m2=hlme(ng=2,mixture='~ Time',B=m1,rep=5,maxiter=100,**controls)
    torch.save(m2,out/'K2.pt')
    summarytable(m1,m2).to_csv(out/'model_comparison.csv',index=False)
    finish(out,started,input_sha256=sha(inp),generation_seed=42,fit_seed=13,
        conv=[m1.conv,m2.conv],BIC=[m1.BIC,m2.BIC],truth_used_for_fitting=False,
        covered=['Section 2.3 simulate_lcmm tutorial'],pass_=m1.conv==m2.conv==1)
    if m1.conv!=1 or m2.conv!=1:
        raise SystemExit(2)

if __name__=='__main__':
    main()
