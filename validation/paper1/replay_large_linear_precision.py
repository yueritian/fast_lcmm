"""Replay one owned gradient-failing stage; never substitute for a fresh fit."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback
import zipfile
from run_logged_job import atomic_json, now

ROOT = Path(__file__).resolve().parents[2]


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def require(condition, message):
    if not condition: raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''): digest.update(block)
    return digest.hexdigest()


def engine():
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted((ROOT/'src/fast_lcmm').glob('*.py'))}


def historical_driver(case, recorded):
    driver = ROOT/'validation/paper1/run_sicdb_case.py'
    if sha(driver) == recorded:
        return dict(path=str(driver),sha256=recorded,source='current exact driver')
    for archive in sorted(case.parent.parent.glob('source*.zip')):
        with zipfile.ZipFile(archive) as packed:
            entry = 'validation/paper1/run_sicdb_case.py'
            if entry in packed.namelist() and hashlib.sha256(packed.read(entry)).hexdigest() == recorded:
                return dict(archive=str(archive),entry=entry,sha256=recorded,source='exact archived driver')
    raise ValueError('Recorded historical fitting driver has no exact available source copy')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', required=True)
    parser.add_argument('--source', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    require(args.threads > 0, 'Thread count must be positive')
    case, source, out = Path(args.case).resolve(), Path(args.source).resolve(), Path(args.out).resolve()
    require(source.parent == case/'checkpoints', 'Source must be an owned original start checkpoint')
    match = re.fullmatch(r'start_(\d{3})\.pt',source.name)
    require(match is not None, 'Only original start_ordinal.pt stages may be replayed')
    out.mkdir(parents=True,exist_ok=False)
    started = time.perf_counter()
    atomic_json(out/'STATUS.json',dict(state='validating',started=now(),fresh_fit=False,R_used=False))
    try:
        manifest = read(case/'manifest.json')
        events = [json.loads(line) for line in (case/'start_events.jsonl').read_text(encoding='utf-8-sig').splitlines()]
        matching = [e for e in events if e['event']=='start_finished' and e['ordinal']==int(match[1])]
        require(len(matching)==1, 'Checkpoint ordinal must have exactly one completed original event')
        event = matching[0]
        require(event['phase'] in ('minit','mixture') and not event['converged']
            and event['diagnostics']['max_abs_score'] > 1e-4 and not event['diagnostics']['score_satisfied'],
            'Source must be an ordinary, recorded gradient-failing stage')
        require(not manifest['R_execution'], 'R case cannot be replayed by this helper')
        original_driver = historical_driver(case,manifest['source_file_sha256'])
        input_path = Path(manifest['input']).resolve()
        input_digest, checkpoint_digest, frozen = sha(input_path), sha(source), engine()
        require(input_digest == manifest['input_sha256'], 'Original authorized input checksum changed')
        context = dict(case=str(case),source=str(source),source_sha256=checkpoint_digest,
            input_sha256=input_digest,engine_sha256=frozen,helper_sha256=sha(__file__),
            manifest_sha256=sha(case/'manifest.json'),events_sha256=sha(case/'start_events.jsonl'),
            historical_driver=original_driver,recorded_event=event,original_case_K=manifest['K'],
            source_phase=event['phase'],source_ordinal=event['ordinal'],device=args.device,threads=args.threads,
            fresh_fit=False,truth_used=False,R_used=False,
            scope='Owned pre-polish stage continuation; not a new API fit or matched speed benchmark.')
        atomic_json(out/'CONTEXT.json',context)
        # Heavy libraries are imported only when explicitly running a replay.
        sys.path.insert(0,str(ROOT/'src'))
        import pandas as pd
        import torch
        from fast_lcmm._fit import _score_diagnostics
        from fast_lcmm._multlcmm import CommonLatentProcessLCMM, _prepare_multivariate
        from fast_lcmm._stationarity import polish_linear_stationarity
        torch.set_num_threads(args.threads)
        require(args.device!='cuda' or torch.cuda.is_available(), 'CUDA unavailable')
        checkpoint = torch.load(source,map_location='cpu',weights_only=True)
        require(checkpoint['input_sha256']==input_digest and checkpoint['ordinal']==event['ordinal']
            and checkpoint['phase']==event['phase'] and checkpoint['K']==event['K'], 'Checkpoint/event provenance mismatch')
        for key in ('formula','scale','time_divisor'):
            require(checkpoint[key]==manifest[key], f'Original preprocessing metadata changed: {key}')
        markers = manifest['markers']
        require(len(markers)>=2 and checkpoint['q']==1, 'Only all-linear multivariate random-intercept stages supported')
        require(event['K']==(1 if event['phase']=='minit' else manifest['K']), 'Original stage K mismatch')
        columns = ['ID','Time',*markers]
        data = (pd.read_parquet(input_path,columns=columns) if input_path.suffix=='.parquet'
            else pd.read_csv(input_path,usecols=columns))
        data = data.dropna(subset=columns).sort_values(['ID','Time']).reset_index(drop=True)
        require(len(data)==manifest['rows'] and data['ID'].nunique()==manifest['subjects'], 'Original cohort dimensions changed')
        data['Time01'] = data['Time']/manifest['time_divisor']
        for column in markers:
            scale = manifest['scale'][column]
            require(math.isclose(float(data[column].mean()),scale['mean'],rel_tol=1e-12,abs_tol=1e-12)
                and math.isclose(float(data[column].std(ddof=1)),scale['sd'],rel_tol=1e-12,abs_tol=1e-12),
                f'Original marker scaling does not reproduce: {column}')
            data[column] = (data[column]-scale['mean'])/scale['sd']
        original_time_scale = float(data['Time01'].max()) if data['Time01'].max()>0 else 1.0
        tensors = _prepare_multivariate(data,manifest['formula'],'ID','~ 1',torch.device(args.device),
            tensor_dtype=torch.float64,standardize_y=False,time_scale=original_time_scale)
        require(tensors['n_fixed']==checkpoint['p'] and tensors['n_random']==checkpoint['q']
            and tensors['outcomes']==markers, 'Original model design does not reproduce')
        model = CommonLatentProcessLCMM(checkpoint['K'],checkpoint['p'],checkpoint['q'],len(markers),
            link_names=['linear']*len(markers),link_kwargs=[{'trainable':True}]*len(markers)).to(args.device,torch.float64)
        model.load_state_dict(checkpoint['state_dict'],strict=True)
        require(all(bool(torch.isfinite(v).all()) for v in model.state_dict().values()), 'Non-finite original state')
        call = tuple(tensors[k] for k in ('X','Z','Y','subject_idx','N'))
        before_score = _score_diagnostics(model,call)
        ll_difference = abs(before_score['evaluated_loglik']-event['loglik'])
        score_difference = abs(before_score['max_abs_score']-event['diagnostics']['max_abs_score'])
        require(ll_difference<=1e-7 and score_difference<=1e-7+1e-5*abs(event['diagnostics']['max_abs_score']),
            'Original stage likelihood/score does not reproduce under current source')
        require(math.isfinite(before_score['max_abs_score']) and before_score['max_abs_score']>1e-4
            and not before_score['raw_score_satisfied'], 'Owned state no longer gradient-fails; cannot exercise repair')
        before_parameters = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        def save_state(path):
            temporary = path.with_suffix('.pt.tmp')
            payload = dict(state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                K=model.K,p=model.p,q=model.q,M=model.M,markers=markers,formula=manifest['formula'],
                scale=manifest['scale'],time_divisor=manifest['time_divisor'],time_scale=tensors['time_scale'],
                input_sha256=input_digest,source_sha256=checkpoint_digest,engine_sha256=frozen,fresh_fit=False,
                original_case=str(case),source_path=str(source),source_phase=event['phase'],source_ordinal=event['ordinal'],
                original_case_K=manifest['K'],recorded_start_loglik=event['loglik'],
                recorded_start_score=event['diagnostics']['max_abs_score'],recorded_event=event,
                original_events_sha256=context['events_sha256'],source_event_path=str(case/'start_events.jsonl'),
                source_event_sha256=context['events_sha256'])
            with temporary.open('wb') as stream:
                torch.save(payload,stream);stream.flush();os.fsync(stream.fileno())
            os.replace(temporary,path)
        save_state(out/'before_state.pt')
        atomic_json(out/'BEFORE.json',dict(**context,N=tensors['N'],L=len(data),M=len(markers),K=model.K,p=model.p,q=model.q,
            time_scale=original_time_scale,score=before_score,recorded_LL_difference=ll_difference,
            recorded_score_difference=score_difference,state_sha256=sha(out/'before_state.pt'),
            binary_state_matches_owned_checkpoint=all(torch.equal(before_parameters[k],v) for k,v in checkpoint['state_dict'].items()),
            recorded_public_fit_status='Ordinary start did not converge; no new public fit evaluated.'))
        require(engine()==frozen and sha(source)==checkpoint_digest and sha(input_path)==input_digest,
            'Frozen source/data changed before precision')
        atomic_json(out/'STATUS.json',dict(state='precision_running',before_saved=True,updated=now(),fresh_fit=False))
        print(json.dumps(dict(event='before_saved',K=model.K,score=before_score['max_abs_score'])),flush=True)
        returned, errors = None, []
        precision_started = time.perf_counter()
        try: returned = polish_linear_stationarity(model,tensors,1e-5)
        except Exception: errors.append(traceback.format_exc())
        precision_elapsed = time.perf_counter()-precision_started
        save_state(out/'after_state.pt')
        try: after_score = _score_diagnostics(model,call)
        except Exception:
            after_score = None;errors.append(traceback.format_exc())
        engine_after = engine()
        source_unchanged = (engine_after==frozen and sha(source)==checkpoint_digest and sha(input_path)==input_digest
            and sha(__file__)==context['helper_sha256'] and sha(case/'manifest.json')==context['manifest_sha256']
            and sha(case/'start_events.jsonl')==context['events_sha256'])
        fixed_unchanged = (torch.equal(model.pi_logits.detach().cpu()[-1],before_parameters['pi_logits'][-1])
            and torch.equal(model.beta.detach().cpu()[0,0],before_parameters['beta'][0,0])
            and torch.equal(model.chol_D.detach().cpu(),before_parameters['chol_D']))
        return_kind = 'raised' if errors else ('none' if returned is None else
            'skipped_dict' if isinstance(returned,dict) and 'loglik' not in returned else 'precision_result')
        claimed = bool(isinstance(returned,dict) and returned.get('converged',False))
        if claimed and (after_score is None or not after_score['score_satisfied']): errors.append('Returned convergence failed full-score recheck')
        rounding = max(1e-10,64*torch.finfo(torch.float64).eps*abs(before_score['evaluated_loglik']))
        if after_score and after_score['evaluated_loglik'] < before_score['evaluated_loglik']-rounding:
            errors.append('Retained original likelihood decreased beyond its roundoff allowance')
        if not source_unchanged or not fixed_unchanged: errors.append('Source/data or fixed identification coordinates changed')
        after = dict(return_kind=return_kind,precision_return=returned,score=after_score,
            precision_reported_converged=claimed,independent_information_checked=False,
            source_unchanged=source_unchanged,engine_sha256_after=engine_after,fixed_coordinates_unchanged=fixed_unchanged,
            state_sha256=sha(out/'after_state.pt'),precision_elapsed_sec=precision_elapsed,
            total_elapsed_sec=time.perf_counter()-started,errors=errors,fresh_fit=False,R_used=False,
            interpretation='None or a skip dictionary is not certification. Public API conv is not evaluated by this continuation.')
        atomic_json(out/'AFTER.json',after)
        atomic_json(out/'STATUS.json',dict(state='failed' if errors else 'completed',return_kind=return_kind,
            elapsed_sec=time.perf_counter()-started,updated=now(),fresh_fit=False,R_used=False))
        if errors: raise RuntimeError('; '.join(errors))
        print(json.dumps(dict(event='after_saved',return_kind=return_kind,precision_reported_converged=claimed,
            score=after_score['max_abs_score'] if after_score else None)),flush=True)
    except Exception:
        atomic_json(out/'ERROR.json',dict(traceback=traceback.format_exc(),updated=now(),fresh_fit=False,R_used=False))
        atomic_json(out/'STATUS.json',dict(state='failed',before_saved=(out/'BEFORE.json').exists(),
            after_saved=(out/'AFTER.json').exists(),updated=now(),fresh_fit=False,R_used=False))
        raise
    return 0


if __name__ == '__main__': raise SystemExit(main())
