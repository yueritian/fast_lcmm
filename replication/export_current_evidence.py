"""Export only aggregate current-release scale/device/restricted verification evidence.

Run after the corresponding model jobs, never instead of fitting or auditing them.
No patient rows, posteriors, fitted states or clinical logs are copied.
"""
import argparse
import csv
import time
from pathlib import Path
from common import ROOT, HERE, load, sha, write, finish
from release_source import verify_source


def export_grid(run, progress_name, output, label, expected_count):
    summary = load(run / 'RUN_SUMMARY.json')
    if summary.get('state') != 'completed':
        raise ValueError(f'Incomplete run: {run}')
    entries = load(run / progress_name)
    if len(entries) != expected_count:
        raise ValueError(f'Unexpected case count in {run}')
    engine = verify_source(ROOT)['engine_sha256']
    historical = None
    if progress_name == 'PROGRESS.json':
        with (HERE/'evidence/PUBLIC_SCALE_INDEPENDENT_20261023.csv').open(encoding='utf-8') as stream:
            historical={int(r['K']):float(r['BIC']) for r in csv.DictReader(stream)}
    rows = []
    for entry in entries:
        result, audit = entry['result'], entry['audit']
        if result['conv'] != 1 or not audit['audit_pass']:
            raise ValueError('Unaccepted model endpoint')
        if audit['audit_engine_sha256'] != engine:
            raise ValueError('Actual audit engine differs from current release')
        resource=entry.get('resource')
        if resource is None:
            resource=load(run/'jobs'/entry['case']/'final_status.json')
        expected_BIC=historical[result['K']] if historical is not None else entry['expected_BIC']
        rows.append(dict(case=entry.get('case', f"K{entry['K']}" if 'K' in entry else ''),
            K=result['K'], N=result['N'], L=result['L'], M=result['M'],
            BIC=result['BIC'], historical_BIC=expected_BIC,
            BIC_difference=result['BIC']-expected_BIC, conv=result['conv'],
            max_abs_total_score=audit['max_abs_original_total_score'],
            min_information_eigenvalue=audit['min_information_eigenvalue'],
            min_class_n=min(result['diagnostics']['hard_class_counts']),
            fit_sec=result['fit_elapsed_sec'],
            process_tree_peak_RSS_GiB=resource['peak_rss_bytes']/2**30,
            gpu_allocated_peak_MiB=result['gpu_peak_allocated_bytes']/2**20,
            audit_pass=audit['audit_pass']))
    with (output / f'{label}.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    report = dict(accepted=len(rows), all_converged=True, all_audits_pass=True,
        source_run=run.relative_to(ROOT).as_posix(),
        input_sha256=entries[0]['audit']['input_sha256'],
        seed=entries[0]['result']['seed'], engine_sha256=engine,
        progress_sha256=sha(run / progress_name),
        run_summary_sha256=sha(run / 'RUN_SUMMARY.json'),
        software_versions=summary.get('software_versions'),
        total_fit_sec=sum(r['fit_sec'] for r in rows), R_jobs=0,
        max_abs_historical_BIC_difference=max(abs(r['BIC_difference']) for r in rows),
        patient_rows_included=False, fitted_states_included=False)
    if progress_name == 'CURRENT_PROGRESS.json':
        chain = [r for r in rows if r['case'] != 'full_single_K2']
        report['main_chain_cases'] = [r['case'] for r in chain]
        report['main_chain_fit_sec'] = sum(r['fit_sec'] for r in chain)
    else:
        report['grid_min_BIC_K'] = min(rows, key=lambda r:r['BIC'])['K']
    write(output / f'{label}.json', report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scale', type=Path)
    p.add_argument('--device', type=Path)
    p.add_argument('--sicdb', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(); started=time.perf_counter()
    a.out.mkdir(parents=True,exist_ok=True)
    reports={}
    if a.scale:
        reports['scale']=export_grid(a.scale.resolve(),'PROGRESS.json',a.out,'PUBLIC_SCALE_CURRENT_20261122',5)
    if a.sicdb:
        reports['sicdb']=export_grid(a.sicdb.resolve(),'CURRENT_PROGRESS.json',a.out,'SICDB_FULL_CURRENT_20261122',6)
    if a.device:
        run=a.device.resolve(); summary=load(run/'RUN_SUMMARY.json')
        d=load(run/'DEVICE_COMPARISON.json')
        if summary.get('state')!='completed' or not d['both_audits_pass'] or not d['same_session_measurement'] or d['reused_cpu']:
            raise ValueError('Expected a completed, fresh same-session device pair')
        d.update(source_run=run.relative_to(ROOT).as_posix(),
            comparison_sha256=sha(run/'DEVICE_COMPARISON.json'),
            input_sha256=summary['input_sha256'],seed=summary['seed'],
            software_versions=summary.get('software_versions'), R_jobs=0)
        write(a.out/'DEVICE_PAIRED_CURRENT_20261122.json',d); reports['device']=d
    finish(a.out,started,exported_groups=list(reports),model_jobs=0,R_jobs=0,
        random_seed={k:v.get('seed') for k,v in reports.items()},
        input_checksums={k:v.get('input_sha256',v.get('comparison_sha256')) for k,v in reports.items()})


if __name__=='__main__':
    main()
