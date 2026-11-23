"""Compare all-linear random-intercept starts on a frozen ID/Time protocol.

Only input columns and preprocessing metadata enter fitting. No R endpoints
or labels are read. Each returned model and result summary is saved before
the next fit; audit_optimizer_run.py can additionally checkpoint each stage.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
import pandas as pd
import torch
from fast_lcmm import multlcmm, FitWarning
from fast_lcmm._fit import _score_diagnostics
from fast_lcmm._state import restore_model
from fast_lcmm._multlcmm import _prepare_multivariate
from run_sicdb_case import atomic_torch, clean
from software_contract_validation import save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--protocol', choices=['independent','ladder'], required=True)
    parser.add_argument('--device', default='cpu', choices=['cpu','cuda'])
    parser.add_argument('--rep', type=int, default=5)
    parser.add_argument('--maxiter', type=int, default=10)
    parser.add_argument('--minit-maxiter', type=int, default=80)
    parser.add_argument('--classes', nargs='+', type=int, default=[2,3,4,5])
    args = parser.parse_args()
    if args.classes != sorted(set(args.classes)) or min(args.classes) < 2:
        raise ValueError('Classes must be increasing, unique, and at least 2')
    out = Path(args.out); out.mkdir(parents=True,exist_ok=False)
    manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8-sig'))
    save(out/'PREPROCESSING_MANIFEST.json',manifest)
    path = Path(manifest['input'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['input_sha256']:
        raise ValueError('Input does not match frozen manifest')
    markers = manifest['markers']
    frame = pd.read_csv(path,usecols=['ID','Time',*markers]).dropna().sort_values(['ID','Time'])
    frame['Time01'] = frame['Time']/manifest['time_divisor']
    for name in markers:
        scale = manifest['scale'][name]
        frame[name] = (frame[name]-scale['mean'])/scale['sd']
    torch.set_num_threads(1)
    context = {'input_sha256':manifest['input_sha256'],'formula':manifest['formula'],
        'manifest_sha256':hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
        'time_divisor':manifest['time_divisor'],
        'scale':manifest['scale'],'N':int(frame.ID.nunique()),'L':len(frame),'M':len(markers),
        'R_used':False,'truth_used':False,'controls':vars(args),'torch_threads':1,
        'engine_sha256':{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted((ROOT/'src/fast_lcmm').glob('*.py'))}}
    save(out/'CONTEXT.json',context)
    common = dict(data=frame,fixed=manifest['formula'],subject='ID',random='~ 1',
        link=['linear']*len(markers),seed=args.seed,device=args.device,dtype='float64',verbose=False)
    workflow_begin = time.perf_counter()
    base = multlcmm(ng=1,rep=1,maxiter=args.minit_maxiter,**common)
    atomic_torch(base,out/'K1_result.pt')
    save(out/'K1_RESULT.json',{'conv':base.conv,'loglik':base.loglik,'diagnostics':base.fit_diagnostics,
                             'elapsed_sec':time.perf_counter()-workflow_begin})
    previous = base
    tensors = _prepare_multivariate(frame,manifest['formula'],'ID','~ 1',torch.device(args.device),
        tensor_dtype=torch.float64,standardize_y=False)
    call = tuple(tensors[k] for k in ('X','Z','Y','subject_idx','N'))
    summary=[]
    for k in args.classes:
        begin = time.perf_counter()
        if args.device == 'cuda': torch.cuda.reset_peak_memory_stats()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',FitWarning)
            start = base if args.protocol == 'independent' else previous
            fit = multlcmm(ng=k,rep=args.rep,maxiter=args.maxiter,B=start,**common)
        score = _score_diagnostics(restore_model(fit,args.device),call)
        if abs(score['evaluated_loglik']-fit.loglik) > 1e-8:
            raise ValueError('Saved model did not reproduce log likelihood')
        if fit.conv == 1 and not score['score_satisfied']:
            raise ValueError('Reported convergence failed independent total-score check')
        atomic_torch(fit,out/f'K{k}_result.pt')
        fit.pprob.to_csv(out/f'K{k}_postprob.csv',index=False)
        row = clean({'K':k,'seed':args.seed,'protocol':args.protocol,'B_K':start.ng,
            'loglik':fit.loglik,'BIC':fit.BIC,'conv':fit.conv,'elapsed_sec':time.perf_counter()-begin,
            'score':score,'diagnostics':fit.fit_diagnostics,'candidate_diagnostics':fit.rep_diagnostics,
            'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated() if args.device=='cuda' else 0,
            'warnings':[str(w.message) for w in caught]})
        save(out/f'K{k}_RESULT.json',row)
        summary.append({name:row[name] for name in ('K','seed','protocol','B_K','loglik','BIC','conv','elapsed_sec')})
        save(out/'SUMMARY.json',summary)
        save(out/'WORKFLOW.json',{'elapsed_through_K_sec':time.perf_counter()-workflow_begin,
             'last_K':k,'includes_K1_and_all_preceding_K':True})
        print(summary[-1],flush=True)
        previous=fit


if __name__ == '__main__': main()
