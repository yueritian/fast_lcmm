"""Rebuild public inputs and rerun specified manuscript protocols.

Examples: python replication/run_public.py --generate-only
          python replication/run_public.py --group all --device cpu
R references are archived unless --with-r is explicitly supplied.
"""
import argparse
import csv
import os
from pathlib import Path
import runpy
import shutil
import sys
import time
from common import ARCHIVE, HIST, HERE, ROOT, load, sha, write, fresh_out, job, finish, engine_hashes

def generate(out):
    import numpy as np
    import pandas as pd
    plan = load(HIST / 'REPLICATION_PLAN.json')
    base = runpy.run_path(str(HIST / 'validation/benchmarks/generated_data/generate_paper_data_frozen.py'))
    truth = runpy.run_path(str(HIST / 'validation/benchmarks/simulation_truth_recovery/scripts/generate_truth_data.py'))
    cache, records = {}, []
    for item in plan['public_cases']:
        key = item['N'], item['method'].startswith('mult_')
        if key not in cache:
            cache[key] = base['generate_multi_marker' if key[1] else 'generate_single_marker'](
                key[0], 24, .02, 20260613 + (97 if key[1] else 0), 'moderate')
        frame = cache[key]
        case = out / item['name']
        case.mkdir()
        frame.to_csv(case / 'input.csv', index=False, float_format='%.17g')
        original = HIST / item['directory']
        old = pd.read_csv(original / 'input.csv')
        checks = dict(same_shape=len(frame)==len(old),
                      same_columns=set(frame.columns).issubset(old.columns))
        if not all(checks.values()):
            raise ValueError(f'Generated input schema differs: {item["name"]}')
        left, right = frame.sort_values(['ID','Time']), old.sort_values(['ID','Time'])
        checks['same_ID_Time'] = bool(np.array_equal(left[['ID','Time']], right[['ID','Time']]))
        checks['same_base_values_1e_12'] = bool(np.allclose(
            left.to_numpy(dtype=float), right[frame.columns].to_numpy(dtype=float), atol=1e-12, rtol=1e-12, equal_nan=True))
        # Copy numerical reference outputs only, never substitute stored inputs for regenerated inputs.
        copied = {}
        for source in original.glob('*.csv'):
            if source.name == 'input.csv' or 'fast' in source.name.lower():
                continue
            shutil.copy2(source, case / source.name)
            copied[source.name] = sha(source)
        records.append(dict(name=item['name'], seed=20260613+(97 if key[1] else 0),
                            input_sha256=sha(case/'input.csv'), checks=checks, archived_R_files=copied))
    for item in plan['truth_cases']:
        original = HIST / item['directory']
        meta = load(original / 'generation_metadata.json')
        frame = truth['generate_truth_data'](meta['subjects'],meta['timepoints'],meta['classes'],
            meta['markers'],meta['separation'],meta['scenario'],meta['missing_rate'],meta['seed'])
        case = out / item['name']
        case.mkdir()
        frame.to_csv(case/'input.csv', index=False, float_format='%.17g')
        old = pd.read_csv(original/'input.csv')
        checks = {'same_shape': frame.shape==old.shape, 'same_base_values_1e_12': bool(np.allclose(
            frame.to_numpy(dtype=float),old[frame.columns].to_numpy(dtype=float),atol=1e-12,rtol=1e-12,equal_nan=True))}
        records.append(dict(name=item['name'],seed=meta['seed'],input_sha256=sha(case/'input.csv'),checks=checks))
    write(out/'GENERATION_REPORT.json',dict(all_pass=all(all(r['checks'].values()) for r in records),
        records=records,scope='All fitting base columns regenerated; reference R outputs retained separately'))
    if not all(all(r['checks'].values()) for r in records):
        raise ValueError('Public input regeneration differs; see GENERATION_REPORT.json')
    return plan, records

def load_resume_results(runs, engine, generated, current_hashes, plan, device):
    """Reuse only matching, accepted current-engine endpoints; never pick duplicates."""
    if not runs:
        return []
    if engine != 'current':
        raise ValueError('Resume requires the explicitly identified current engine')
    inputs = {r['name']:r['input_sha256'] for r in generated}
    seeds = {(r['name'],None):r['seed'] for r in plan['public_cases'] if r['method']!='mult_linear_beta'}
    seeds.update({(r['name'],k):r['seed'] for r in plan['truth_cases'] for k in r['candidate_K']})
    accepted, seen = [], set()
    for value in runs:
        root = Path(value).resolve()
        for row in load(root/'PROGRESS.json'):
            key = row['case'],row.get('K')
            if key in seen:
                raise ValueError('Duplicate resume endpoint; do not choose among repeated results')
            observed = {Path(k).name:v for k,v in row.get('source_sha256',{}).items()}
            if (key not in seeds or row.get('pass') is not True or row.get('engine_selection')!='current'
                or observed != current_hashes or row.get('input_sha256')!=inputs.get(row['case'])
                or row.get('seed')!=seeds.get(key) or row.get('device')!=device
                or row.get('orchestration_worker_sha256')!=sha(HERE/'worker.py')):
                raise ValueError('Resume input, source, seed or numerical acceptance differs')
            case = root/row['case']
            if 'K' in row:
                case = case/f"K{row['K']}"
            if load(case/'ACCEPTANCE.json') != row:
                raise ValueError('Resume progress differs from saved per-case acceptance')
            seen.add(key)
            accepted.append(row)
    return accepted


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out')
    p.add_argument('--group',choices=['default','parity','simulation','all'],default='default')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--engine',choices=['current','archived'],default='current',
        help='Current release by default; archived explicitly reproduces historical engines')
    p.add_argument('--select', help='Comma separated public case names or simulation dataset names')
    p.add_argument('--resume-from', nargs='+', default=[],
        help='Prior current-engine run directories; validate and skip their accepted endpoints')
    p.add_argument('--generate-only',action='store_true')
    p.add_argument('--with-r',action='store_true')
    p.add_argument('--rscript',default='Rscript')
    p.add_argument('--timeout-sec',type=float,default=1800)
    p.add_argument('--total-timeout-sec',type=float,default=0,help='0 disables the overall budget')
    a = p.parse_args()
    out = fresh_out(a.out, 'public_'+a.group)
    started = time.perf_counter()
    before = engine_hashes()
    completed, prior, covered, records, error = [], [], [], [], None
    if a.resume_from and a.with_r:
        p.error('Resume reuses archived R numerical references; do not combine with --with-r')
    def timeout():
        remaining=a.total_timeout_sec-(time.perf_counter()-started) if a.total_timeout_sec else a.timeout_sec
        if remaining<=0:
            raise TimeoutError('Overall replication budget reached; completed tasks retained')
        return min(a.timeout_sec,remaining)
    write(out/'PROTOCOL.json',dict(arguments=vars(a),engine_sha256=before,
          engine_selection=a.engine,
          orchestration_sha256={name:sha(HERE/name) for name in ('run_public.py','worker.py','common.py')},
          CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
          R_reference='recomputed' if a.with_r else 'archived numerical reference; not new paired R timing',
          no_generated_labels_passed_to_fitter=True))
    try:
        plan, records = generate(out)
        prior = load_resume_results(a.resume_from,a.engine,records,before,plan,a.device)
        prior_keys = {(r['case'],r.get('K')) for r in prior}
        if a.resume_from:
            write(out/'RESUME_VALIDATION.json',dict(accepted_prior_tasks=len(prior),
                input_source_seed_and_acceptance_verified=True,
                prior_progress=[dict(path=str(Path(r).resolve()),sha256=sha(Path(r)/'PROGRESS.json')) for r in a.resume_from]))
        if not a.generate_only:
            if not a.select and not a.resume_from:
                job(out,'tutorial',[sys.executable,'-u',HERE/'tutorial.py','--out',out/'tutorial'],timeout())
                covered += ['Section 2.3 CPU tutorial']
            public = [x for x in plan['public_cases'] if x['method']!='mult_linear_beta']
            sim = plan['truth_cases']
            if a.group=='default':
                public = [x for x in public if x['N']==50 or x['name']=='n500_lcmm_linear']
                sim = sim[:1]
            elif a.group=='parity':
                sim = []
            elif a.group=='simulation':
                public = []
            if a.select:
                selected = set(a.select.split(','))
                public = [x for x in public if x['name'] in selected]
                sim = [x for x in sim if x['name'] in selected or x['name'].removeprefix('truth_') in selected]
                if not public and not sim:
                    raise ValueError('Selection matches no task')
            for item in public:
                name = item['name']
                if (name,None) in prior_keys:
                    continue
                job(out, name, [sys.executable,'-u',HERE/'worker.py','parity','--case',name,
                    '--out',out/name,'--device',a.device,'--engine',a.engine,*(['--with-r','--rscript',a.rscript] if a.with_r else [])], timeout(), allow_r=a.with_r)
                result = load(out/name/'ACCEPTANCE.json')
                completed.append(result)
                write(out/'PROGRESS.json',completed)
                if not result['pass']:
                    raise RuntimeError(f'Numerical acceptance failed: {name}')
            matrix = load(ARCHIVE/'REPLICATION_PLAN.json')['cases']
            for item in sim:
                name = item['name']
                group_rows = [r for r in matrix if r['mode']=='simulation' and 'truth_'+r['group']==name]
                for row in group_rows:
                    if (name,row['K']) in prior_keys:
                        continue
                    target = out/name/f'K{row["K"]}'
                    job(out,name+f'_K{row["K"]}',[sys.executable,'-u',HERE/'worker.py','simulation',
                        '--case',name,'--out',target,'--input',out/name/'input.csv','--device',a.device,'--k',row['K'],'--engine',a.engine],timeout())
                    result = load(target/'ACCEPTANCE.json')
                    completed.append(result)
                    write(out/'PROGRESS.json',completed)
                    if not result['pass']:
                        raise RuntimeError(f'Simulation acceptance failed: {name} K={row["K"]}')
                subset = [r for r in [*prior,*completed] if r['case']==name]
                best = min(subset,key=lambda r:r['BIC'])
                recovery = dict(candidate_K=[r['K'] for r in subset],selected_K=best['K'],
                    generated_K=item['true_K'],ARI=best['ARI'],pass_=best['K']==item['true_K'] and best['ARI']==1)
                write(out/name/'RECOVERY.json',recovery)
                if not recovery['pass_']:
                    raise RuntimeError(f'Class recovery differs: {name}')
            if len(public)==13:
                covered += ['Table 3: all 8 rows (new Fast fits vs '+('new' if a.with_r else 'archived')+' R)',
                            'Table 4: all 5 rows, numerical results (new timing measured separately)']
            else:
                covered += [f'Table 3/4 subset: {len(public)} model rows']
            covered += [f'Figure 3 numerical inputs: {len(sim)}/9 datasets, {sum(len(x["candidate_K"]) for x in sim)}/30 candidates']
    except BaseException as exc:
        error = repr(exc)
        raise
    finally:
        finish(out, started, state='failed' if error else 'completed',error=error,
            input_checksums_and_seeds=records,completed_tasks=len(completed),covered=covered,
            reused_prior_tasks=len(prior),total_accepted_tasks=len(prior)+len(completed),
            model_source_unchanged=before==engine_hashes(),R_executed=a.with_r and not a.generate_only,
            device=a.device,engine_selection=a.engine,results=completed)

if __name__=='__main__':
    main()
