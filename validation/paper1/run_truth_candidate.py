"""Replay one original simulation candidate and verify its saved result."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(Path(__file__).parent))
from run_logged_job import atomic_json


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',required=True)
    parser.add_argument('--input-sha256',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--k',type=int,required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--source-manifest',required=True)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    engine={p.relative_to(ROOT).as_posix():sha(p) for p in sorted((ROOT/'src/fast_lcmm').glob('*.py'))}
    expected=json.loads(Path(args.source_manifest).read_text(encoding='utf-8'))['engine_sha256']
    if engine!=expected or sha(args.input)!=args.input_sha256:
        raise ValueError('Frozen engine or input checksum mismatch')
    out=Path(args.out)
    if not args.verify_only:out.mkdir(parents=True,exist_ok=False)
    import torch
    if not torch.cuda.is_available():raise RuntimeError('Original protocol requires CUDA')
    driver=ROOT/'validation/benchmarks/simulation_truth_recovery/scripts/fit_truth_recovery.py'
    context=dict(engine_sha256=engine,input_sha256=args.input_sha256,driver_sha256=sha(driver),
        wrapper_sha256=sha(__file__),R_used=False,truth_used_for_optimization=False,
        original_driver_unchanged=True,controls=dict(K=args.k,seed=args.seed,rep=10,maxiter=20,
            minit_maxiter=30,start_strategies='random_minit',device='cuda',dtype='float64',gh_nodes=10),
        torch=str(torch.__version__),torch_threads=torch.get_num_threads(),gpu=torch.cuda.get_device_name(0),
        timing='Every candidate repeats K1; original candidate time excludes K1. Logger wall time includes K1, persistence and independent verification.')
    if args.verify_only:
        prior=json.loads((out/'CONTEXT.json').read_text(encoding='utf-8'))
        if (prior['engine_sha256']!=engine or prior['input_sha256']!=args.input_sha256
                or prior['controls']!=context['controls']):raise ValueError('Stored fit/context mismatch')
    else:atomic_json(out/'CONTEXT.json',context)
    sys.argv=[str(driver),'--input',args.input,'--out',str(out),'--markers','4',
        '--k-values',str(args.k),'--rep','10','--maxiter','20','--minit-maxiter','30',
        '--device','cuda','--dtype','float64','--seed',str(args.seed),'--gh-nodes','10',
        '--start-strategies','random_minit','--durable-checkpoints']
    begin=time.perf_counter()
    if not args.verify_only:
        try:runpy.run_path(str(driver),run_name='__main__')
        except SystemExit as exc:
            if exc.code not in (None,0):raise
    # Saved result is durable before any post-fit verification/comparison.
    from fast_lcmm._state import restore_model
    from fast_lcmm._fit import _score_diagnostics
    from fast_lcmm._multlcmm import _prepare_multivariate
    import pandas as pd
    path=out/f'K{args.k}_fitted_result.pt'
    result=torch.load(path,map_location='cpu',weights_only=False)
    markers=['Y1','Y2','Y3','Y4']
    data=pd.read_csv(args.input,usecols=['ID','Time',*markers])
    model=restore_model(result,'cuda',torch.float64)
    tensors=_prepare_multivariate(data,result.fixed_formula,'ID',result.random_formula,
        torch.device('cuda'),tensor_dtype=torch.float64,standardize_y=False)
    if tensors['time_scale']!=result._time_scale:raise ValueError('Saved time scale mismatch')
    call=tuple(tensors[k] for k in ('X','Z','Y','subject_idx','N'))
    score=_score_diagnostics(model,call)
    with torch.no_grad():
        posterior=model.posterior_probs(*call)
        finite=bool(torch.isfinite(posterior).all())
        row_error=float((posterior.sum(dim=1)-1).abs().max())
    difference=abs(score['evaluated_loglik']-result.loglik)
    verified=dict(N=result.n_subjects,L=result.n_obs,M=len(result.outcomes),K=result.ng,
        conv=result.conv,loglik=result.loglik,BIC=result.BIC,score=score,
        saved_loglik_absolute_difference=difference,posterior_finite=finite,
        posterior_row_sum_max_error=row_error,result_sha256=sha(path),
        this_wrapper_elapsed_sec=time.perf_counter()-begin,verification_only=args.verify_only,
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),diagnostics=result.fit_diagnostics)
    atomic_json(out/'VERIFIED.json',verified)
    if difference>1e-8 or not finite or row_error>1e-10 or (result.conv==1 and not score['score_satisfied']):
        raise ValueError('Reported saved result failed independent verification')
    print(json.dumps(dict(event='saved_result_verified',K=args.k,conv=result.conv,
        max_abs_score=score['max_abs_score'],BIC=result.BIC)),flush=True)


if __name__=='__main__':main()
