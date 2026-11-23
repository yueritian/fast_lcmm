"""Prepare a public Table5 R input from the regenerated base columns."""
import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
from common import HIST,ARCHIVE,ROOT,load,sha,write,fresh_out,finish

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',choices=['lcmm_linear','mult_linear_linear','sicdb_core2'],required=True)
    p.add_argument('--generated-dir',type=Path)
    p.add_argument('--sicdb-subset50',type=Path)
    p.add_argument('--sicdb-audit-report',type=Path)
    p.add_argument('--authorized-sicdb',action='store_true')
    p.add_argument('--out')
    a=p.parse_args()
    started=time.perf_counter()
    if a.case=='sicdb_core2':
        if not a.authorized_sicdb or not a.sicdb_subset50:
            p.error('SICdb requires independent authorization and --sicdb-subset50')
        if a.out:
            requested=Path(a.out).resolve()
            if requested.is_relative_to(ROOT) and not requested.is_relative_to(ROOT/'replication_results'):
                p.error('Keep restricted output outside the repository or in ignored replication_results/')
        out=fresh_out(a.out,'R_input_sicdb')
        import importlib.util
        spec=importlib.util.spec_from_file_location('archived_input_guard',ARCHIVE/'replicate.py')
        guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(guard)
        contract=load(ARCHIVE/'contracts/subset50.json')
        guard.guarded_input(a.sicdb_subset50,contract,a.sicdb_audit_report)
        frame=pd.read_csv(a.sicdb_subset50,usecols=['ID','Time',*contract['markers']]).dropna().sort_values(['ID','Time'])
        frame['Time01']=frame.Time/contract['time_divisor']
        for marker,scale in contract['scale'].items():
            frame[marker]=(frame[marker]-scale['mean'])/scale['sd']
        target=out/'input.csv'
        frame[['ID','Time01',*contract['markers']]].to_csv(target,index=False,float_format='%.17g')
        finish(out,started,input_sha256=sha(target),source_sha256=sha(a.sicdb_subset50),seed=20260703,
            N=int(frame.ID.nunique()),L=len(frame),restricted=True,original_contract_verified=True)
        return
    if not a.generated_dir:
        p.error('Public cases require --generated-dir')
    out=fresh_out(a.out,'R_input_'+a.case)
    source=a.generated_dir/f'n500_{a.case}'/'input.csv'
    df=pd.read_csv(source)
    if a.case=='lcmm_linear':
        cols=['ID','Time','Y']
    else:
        cols=['ID','Time','Y_cont1','Y_cont2']
    plan=load(HIST/'REPLICATION_PLAN.json')
    item=next(x for x in plan['public_cases'] if x['name']=='n500_'+a.case)
    old=pd.read_csv(HIST/item['directory']/'input.csv')
    same=bool(np.allclose(df[cols].to_numpy(dtype=float),old[cols].to_numpy(dtype=float),atol=1e-12,rtol=1e-12))
    if not same:
        raise ValueError('Prepared model columns differ from the published input')
    target=out/'input.csv'
    df[cols].to_csv(target,index=False,float_format='%.17g')
    finish(out,started,input_sha256=sha(target),source_sha256=sha(source),
        generation_seed=20260613+(97 if a.case.startswith('mult_') else 0),
        seed=20260719 if a.case=='lcmm_linear' else 20260613,columns=cols,
        same_published_model_columns_1e_12=same,truth_columns_removed=True)

if __name__=='__main__':
    main()
