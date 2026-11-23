"""Freeze final source and aggregate evidence, excluding individual data."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import zipfile
import psutil
from run_logged_job import atomic_json

ROOT=Path(__file__).resolve().parents[2]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    run=Path(args.out).resolve()
    paths=set()
    for folder in ('src/fast_lcmm','tests','validation/paper1','paper/scripts'):
        paths.update((ROOT/folder).rglob('*.py'))
    paths.update((ROOT/'validation').glob('*.py'))
    for pattern in ('*.py','*.R'):
        paths.update((ROOT/'validation/benchmarks').rglob(pattern))
        paths.update((ROOT/'r').glob(pattern))
    paths.add(ROOT/'validation/benchmarks/simulation_truth_recovery/scripts/fit_truth_recovery.py')
    for folder in ('paper/manuscript','docs/reviews','docs/en','docs/zh'):
        paths.update((ROOT/folder).rglob('*.md'))
    paths.update((ROOT/'paper/tables/validation_20261005').glob('*'))
    for name in ('figure_qa.json','figure_captions.md'):
        paths.add(ROOT/'paper/figures/validation_20261005'/name)
    for name in ('pyproject.toml','CHANGELOG.md','README.md'):
        if (ROOT/name).is_file(): paths.add(ROOT/name)
    sources={str(path.relative_to(ROOT)).replace('\\','/'):digest(path)
        for path in sorted(paths) if path.is_file()}
    target=run/'source_final_verified.zip'
    if target.exists(): raise FileExistsError('Final snapshot already exists; use a new explicit revision filename')
    with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for relative in sources: archive.write(ROOT/relative,relative)
    current={str(path.relative_to(ROOT)):digest(path) for path in sorted((ROOT/'src/fast_lcmm').glob('*.py'))}
    comparisons={}
    for k in (4,5):
        manifest=json.loads((run/f'sicdb/full_core4_precision_k{k}_cuda/manifest.json').read_text())
        recorded=manifest['engine_sha256']
        comparisons[f'full_K{k}']={'identical':recorded==current,
            'differing_files':[name for name,sha in recorded.items() if current.get(name)!=sha]}
    if not all(value['identical'] for value in comparisons.values()):
        raise ValueError('Current engine differs from the full-cohort verified engine')
    atomic_json(run/'source_final_sha256.json',{'created':datetime.now(timezone.utc).isoformat(),
        'archive':target.name,'archive_sha256':digest(target),'files':sources,
        'engine_matches_verified_full_models':comparisons,
        'individual_data_included':False,'public_release_created':False})
    files=[path for path in run.rglob('*') if path.is_file()]
    statuses=[]
    for path in (run/'jobs').glob('*/status.json'):
        row=json.loads(path.read_text())
        statuses.append({'job':path.parent.name,'state':row['state'],
            'elapsed_sec':row.get('elapsed_sec'), 'peak_rss_bytes':row.get('peak_rss_bytes',0) or 0,
            'exit_code':row.get('exit_code'),'stop_reason':row.get('stop_reason'),
            'R_enabled':row.get('r_enabled',False)})
    atomic_json(run/'final_resource_accounting.json',{'jobs':statuses,
        'sum_supervised_job_wall_sec':sum(row['elapsed_sec'] or 0 for row in statuses),
        'sum_includes_failed_probes_tests_and_revisions':True,
        'peak_sampled_job_RSS_GiB':max(row['peak_rss_bytes'] for row in statuses)/1024**3,
        'artifact_files':len(files),'artifact_total_MiB':sum(path.stat().st_size for path in files)/1024**2,
        'remaining_temporary_files':[str(path.relative_to(run)) for path in files if path.suffix=='.tmp'],
        'available_RAM_GiB_at_completion':psutil.virtual_memory().available/1024**3,
        'R_jobs_enabled':sum(row['R_enabled'] for row in statuses),
        'resume_scope':'completed model/start; active optimizer step is not resumable'})
    print(json.dumps({'snapshot':str(target),'files':len(sources),'engine_identical':True}))

if __name__=='__main__': main()
