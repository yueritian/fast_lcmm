"""Read only archived FastLCMM outputs; no reference state enters any fit."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from run_search_portfolio_case import atomic_json,sha256

ROOT=Path(__file__).resolve().parents[2]


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True)
    args=parser.parse_args()
    root=Path(args.root).resolve()
    import pandas as pd
    import numpy as np
    from scipy.special import comb
    def ari(a,b):
        a=np.asarray(a);b=np.asarray(b)
        _,ai=np.unique(a,return_inverse=True);_,bi=np.unique(b,return_inverse=True)
        table=np.zeros((ai.max()+1,bi.max()+1),dtype=np.int64)
        np.add.at(table,(ai,bi),1)
        choose=lambda counts:float(np.sum(comb(counts,2)))
        cells=choose(table);left=choose(table.sum(1));right=choose(table.sum(0));total=comb(len(a),2)
        expected=left*right/total;maximum=(left+right)/2
        return 1. if maximum==expected else (cells-expected)/(maximum-expected)
    rows=[]
    baseline=ROOT/'validation/reports/large_linear_resolution_20261012_071500/fresh'
    for label in ['full_single_K2',*[f'full_mode_K{K}' for K in (2,3,4,5)]]:
        case=root/label
        if not (case/'VERIFIED.json').is_file():continue
        audit=read(case/'VERIFIED.json')
        if not audit['audit_pass']:continue
        K=audit['K'];old=baseline/f'full_K{K}'
        current=read(case/'PREPROCESSING_MANIFEST.json');original=read(old/'manifest.json')
        keys=('input_sha256','formula','markers','scale','time_divisor')
        if any(current[key]!=original[key] for key in keys):raise ValueError('Archived input or model differs')
        prior=read(old/'summary.json');result=read(case/'RESULT.json')
        post=pd.read_csv(case/'postprob.csv');past=pd.read_parquet(old/'posteriors.parquet')
        joined=post[['subject_id','class']].merge(past[['subject_id','class']].rename(columns={'class':'previous_class'}),
            on='subject_id',validate='one_to_one')
        if len(joined)!=current['subjects']:raise ValueError('Archived posterior subject set differs')
        rows.append({'case':label,'K':K,'N':current['subjects'],'L':current['rows'],'M':len(current['markers']),
            'prior_case':str(old),'prior_BIC':prior['BIC'],'current_BIC':result['BIC'],
            'delta_BIC':result['BIC']-prior['BIC'],'delta_loglik':result['loglik']-prior['loglik'],
            'ARI_to_prior':ari(joined.previous_class,joined['class']),
            'input_and_preprocessing_identical':True,'controlled_same_B_comparison':False,
            'initialization_note':'Earlier endpoints each used an ng=1 start. Current optional workflow uses its preceding K for K>=3.',
            'timing_comparison_claim':False,'prior_result_sha256':sha256(old/'fitted_result.pt'),
            'current_result_sha256':sha256(case/'fitted_result.pt')})
    beta_prior=read(ROOT/'validation/reports/joint_search_resolution_20261010_110000/OPTIMIZATION_REPORT.json')['beta_fresh_fits']['prior']
    for label in ('beta_difficult_single_K2','beta_difficult_mode_K2'):
        case=root/label
        if (case/'VERIFIED.json').is_file() and read(case/'VERIFIED.json')['audit_pass']:
            result=read(case/'RESULT.json')
            rows.append({'case':label,'K':2,'N':result['N'],'L':result['L'],'M':result['M'],
                'prior_BIC':beta_prior['BIC'],'current_BIC':result['BIC'],'delta_BIC':result['BIC']-beta_prior['BIC'],
                'delta_loglik':result['loglik']-beta_prior['loglik'],'comparison_type':'Archived report values; no timing or same-start causal claim'})
    atomic_json(root/'HISTORICAL_COMPARISON.json',{'R_execution':False,'optimization_executed':False,
        'archived_reference_state_used_for_fit':False,'cases':rows})
    print(json.dumps(rows,ensure_ascii=False))


if __name__=='__main__':main()
