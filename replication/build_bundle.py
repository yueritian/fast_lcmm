"""Build historical v6-v13 public bundles, not the latest manuscript submission.

Package allowlisted public assets, never local replication results or clinical inputs.
"""
from pathlib import Path
import argparse
import time
import zipfile
from common import ROOT,HERE,ARCHIVE,load,sha,write,finish

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--manuscript-version',choices=['v6','v7','v8','v9','v13'],default='v9')
    a=p.parse_args()
    requested_version=a.manuscript_version
    modern=requested_version=='v13'
    if modern:a.manuscript_version='v9'  # Reuse the preserved historical evidence allowlist.
    started=time.perf_counter()
    dest=a.out.resolve()
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        raise ValueError('Choose a new bundle filename; earlier packages are retained')
    files={}
    for r in load(ARCHIVE/'PACKAGE_MANIFEST.json')['files']:
        path=ARCHIVE/r['path']
        if sha(path)!=r['sha256']:
            raise ValueError('Archive changed: '+r['path'])
        files['replication/archive/'+r['path']]=path
    files['replication/archive/PACKAGE_MANIFEST.json']=ARCHIVE/'PACKAGE_MANIFEST.json'
    for path in HERE.glob('*'):
        if path.is_file() and path.suffix in ('.py','.R','.md','.json','.txt'):
            files['replication/'+path.name]=path
    for path in (HERE/'evidence').rglob('*'):
        if path.is_file() and path.suffix.lower() in ('.json','.csv','.png','.svg','.pdf','.md','.patch','.txt'):
            files[path.relative_to(ROOT).as_posix()]=path
    for path in (HERE/'wheels').glob('*.whl'):
        if a.manuscript_version!='v9' or path.name=='fast_lcmm-1.1.1.dev1-py3-none-any.whl':
            files['replication/wheels/'+path.name]=path
    for path in (ROOT/'src/fast_lcmm').glob('*.py'):
        files[path.relative_to(ROOT).as_posix()]=path
    for directory in ('docs','tests','r'):
        for path in (ROOT/directory).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix.lower() in ('.py','.r','.md','.json','.txt','.png','.svg'):
                files[path.relative_to(ROOT).as_posix()]=path
    for path in (ROOT/'validation').rglob('*'):
        excluded={'reports','outputs','input','inputs','logs','local','__pycache__','SOURCE_SNAPSHOT','.venv'}
        if path.is_file() and not excluded.intersection(path.parts) and path.suffix.lower() in ('.py','.r','.md','.yaml','.yml'):
            files[path.relative_to(ROOT).as_posix()]=path
    for name in ('pyproject.toml','LICENSE','README.md','CHANGELOG.md','MANIFEST.in','.gitignore','给新设备Codex的复现说明_20261024.md','给新设备Codex的复现说明_整合版_20261024.md'):
        files[name]=ROOT/name
    manuscript_names=(('manuscript_zh_v9_integrated_20261024.md','manuscript_supplement_zh_v9_integrated_20261024.md','FastLCMM_中文论文_JSS_正式稿_修复整合_20261024.docx')
        if a.manuscript_version=='v9' else ('manuscript_zh_v8_independent_20261023.md','manuscript_supplement_zh_v8_independent_20261023.md','FastLCMM_中文论文_JSS_正式稿_独立合成修订_20261023.docx')
        if a.manuscript_version=='v8' else ('manuscript_zh_v7_structured_20261023.md','manuscript_supplement_zh_v7_structured_20261023.md','FastLCMM_中文论文_JSS_正式稿_结构修订_20261023.docx')
        if a.manuscript_version=='v7' else ('manuscript_zh_v6_reproducibility_20261023.md','FastLCMM_中文论文_JSS_正式稿_复现修订_20261023.docx'))
    for name in manuscript_names:
        path=ROOT/'paper/manuscript'/name
        if path.exists():
            files[path.relative_to(ROOT).as_posix()]=path
    if a.manuscript_version in ('v7','v8','v9'):
        baseline=ROOT/'paper/manuscript/manuscript_zh_v6_reproducibility_20261023.md'
        files[baseline.relative_to(ROOT).as_posix()]=baseline
    if a.manuscript_version in ('v8','v9'):
        for name in ('manuscript_zh_v7_structured_20261023.md','manuscript_supplement_zh_v7_structured_20261023.md'):
            baseline=ROOT/'paper/manuscript'/name
            files[baseline.relative_to(ROOT).as_posix()]=baseline
    if a.manuscript_version=='v9':
        for name in ('manuscript_zh_v8_independent_20261023.md','manuscript_supplement_zh_v8_independent_20261023.md'):
            baseline=ROOT/'paper/manuscript'/name
            files[baseline.relative_to(ROOT).as_posix()]=baseline
    supplement=ROOT/'paper/manuscript'/('FastLCMM_中文补充材料_修复整合_20261024.docx' if a.manuscript_version=='v9' else 'FastLCMM_中文补充材料_独立合成修订_20261023.docx' if a.manuscript_version=='v8' else 'FastLCMM_中文补充材料_结构修订_20261023.docx' if a.manuscript_version=='v7' else 'FastLCMM_中文补充材料_复现与并行基准_20261023.docx')
    if supplement.exists():
        files[supplement.relative_to(ROOT).as_posix()]=supplement
    for name in (('formal_chinese_docx_QA_v9_20261024.json','supplement_docx_QA_v9_20261024.json') if a.manuscript_version=='v9' else ('formal_chinese_docx_QA_v8_20261023.json','supplement_docx_QA_v8_20261023.json') if a.manuscript_version=='v8' else ('formal_chinese_docx_QA_v7_20261023.json','supplement_docx_QA_v7_20261023.json') if a.manuscript_version=='v7' else ('formal_chinese_docx_QA_v6_20261023.json','supplement_docx_QA_20261023.json')):
        path=ROOT/'paper/manuscript'/name
        files[path.relative_to(ROOT).as_posix()]=path
    for name in ('FastLCMM_五项外审建议_客观评估_20261023.md','FastLCMM_五项修订与复现验收报告_20261023.md'):
        path=ROOT/'paper/revisions'/name
        if path.exists():files[path.relative_to(ROOT).as_posix()]=path
    if a.manuscript_version in ('v7','v8','v9'):
        for name in ('FastLCMM_结构重排与数值保留核验_20261023.md','FastLCMM_五项外审意见_逐条回复_结构修订_20261023.md'):
            path=ROOT/'paper/revisions'/name
            if not path.exists():raise ValueError('Missing current revision report: '+name)
            files[path.relative_to(ROOT).as_posix()]=path
        for path in (ROOT/'paper/tables/validation_20261023_structured').glob('*'):
            if path.suffix.lower() in ('.csv','.json','.md'):files[path.relative_to(ROOT).as_posix()]=path
        for path in (ROOT/'paper/figures/validation_20261023_structured').glob('*'):
            if path.is_file() and path.suffix.lower() in ('.png','.svg','.pdf','.tiff','.json'):files[path.relative_to(ROOT).as_posix()]=path
    if a.manuscript_version in ('v8','v9'):
        for name in ('FastLCMM_独立合成基准修订与验收_20261023.md','FastLCMM_五项外审意见_逐条回复_独立合成修订_20261023.md'):
            path=ROOT/'paper/revisions'/name
            if not path.exists():raise ValueError('Missing independent benchmark report: '+name)
            files[path.relative_to(ROOT).as_posix()]=path
        for directory in ('paper/tables/validation_20261023_independent','paper/figures/validation_20261023_independent'):
            for path in (ROOT/directory).glob('*'):
                if path.is_file() and path.suffix.lower() in ('.csv','.json','.md','.png','.svg','.pdf','.tiff'):
                    files[path.relative_to(ROOT).as_posix()]=path
    if a.manuscript_version=='v9':
        for name in ('FastLCMM_收敛修复整合与发布验收_20261024.md','FastLCMM_五项外审意见_逐条回复_整合版_20261024.md','FastLCMM_完整修复交付包核查_20261024.md'):
            path=ROOT/'paper/revisions'/name
            if not path.exists():raise ValueError('Missing integrated revision report: '+name)
            files[path.relative_to(ROOT).as_posix()]=path
        for path in (ROOT/'paper/tables/validation_20261024_integrated').glob('*'):
            if path.is_file() and path.suffix.lower() in ('.csv','.json','.md'):files[path.relative_to(ROOT).as_posix()]=path
        release=load(HERE/'CURRENT_RELEASE_SOURCE.json')
        with zipfile.ZipFile(ROOT/release['wheel']) as wheel:
            import hashlib
            for name,expected in release['engine_sha256'].items():
                if sha(ROOT/name)!=expected or hashlib.sha256(wheel.read(name.removeprefix('src/'))).hexdigest()!=expected:
                    raise ValueError('Current source/wheel mismatch: '+name)
    for path in (ROOT/'paper/tables/validation_20261013').glob('*'):
        if path.suffix.lower() in ('.csv','.json'):
            files[path.relative_to(ROOT).as_posix()]=path
    for name in ('make_concise_figures_20261023.py','make_structured_figures_20261023.py','build_formal_chinese_docx_v6_20261023.py','build_formal_chinese_docx_v7_20261023.py','build_formal_chinese_docx_v8_20261023.py','build_formal_chinese_docx_v9_20261024.py','update_integrated_manuscript_20261024.py','update_independent_benchmark_20261023.py','restructure_manuscript_v7_20261023.py','render_revision_docx_20261023.py','replication_job_logger.py'):
        path=ROOT/'paper/scripts'/name
        files[path.relative_to(ROOT).as_posix()]=path
    for path in (ROOT/'paper/figures/validation_20261023_concise').glob('*'):
        if path.suffix.lower() in ('.png','.svg','.pdf','.tiff'):
            files[path.relative_to(ROOT).as_posix()]=path
    if modern:
        # Select current documents in the new artifact; no source files are deleted.
        files={n:path for n,path in files.items() if not (n.startswith('paper/manuscript/') and n.endswith('.docx'))}
        manuscript_names=('manuscript_zh_v13_current_validation_20261122.md',
            'manuscript_supplement_zh_v13_current_validation_20261122.md',
            'FastLCMM_中文论文_JSS_正式稿_现版复验_20261122.docx',
            'FastLCMM_中文补充材料_JSS现版复验_20261122.docx')
        for name in (*manuscript_names,'formal_chinese_docx_QA_v13_20261122.json','supplement_docx_QA_v13_20261122.json'):
            path=ROOT/'paper/manuscript'/name
            if not path.is_file():raise ValueError('Missing current document: '+name)
            files[path.relative_to(ROOT).as_posix()]=path
        guide=ROOT/'给新设备Codex的复现说明_20261122.md'
        files[guide.name]=guide
        supplemental_guide=ROOT/'给新设备Codex的补验说明_20261122.md'
        files[supplemental_guide.name]=supplemental_guide
        for directory in ('paper/figures/validation_20261121_reviewed','paper/tables/validation_20261121_worked_example_final'):
            for path in (ROOT/directory).glob('*'):
                if path.is_file() and path.suffix.lower() in ('.csv','.json','.md','.txt','.png','.svg','.pdf','.tiff'):
                    files[path.relative_to(ROOT).as_posix()]=path
        for name in ('prepare_reviewed_figures_20261121.py','build_formal_chinese_docx_v13_20261122.py'):
            path=ROOT/'paper/scripts'/name
            files[path.relative_to(ROOT).as_posix()]=path
        # The default independent SICdb program needs its JSON contracts/config and
        # published canonical fingerprints, not only the Python source files.
        import importlib.util
        raw=ROOT/'validation/benchmarks/sicdb_raw_pipeline'
        spec=importlib.util.spec_from_file_location('public_raw_allowlist',raw/'package_program.py')
        raw_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(raw_module)
        for name in raw_module.ALLOW+['rules/'+n for n in raw_module.RULES]:
            path=raw/name
            if not path.is_file() or path.is_symlink():raise ValueError('Missing/unsafe raw-program source: '+name)
            files[path.relative_to(ROOT).as_posix()]=path
        report=ROOT/'paper/revisions/FastLCMM_证据补齐与实库核验回复_20261122.md'
        files[report.relative_to(ROOT).as_posix()]=report
        repair_report=ROOT/'paper/revisions/FastLCMM_交付遗漏修复与补验_20261122.md'
        files[repair_report.relative_to(ROOT).as_posix()]=repair_report
        a.manuscript_version=requested_version
    modern_start='''FastLCMM current-release reproduction package (v13)

本包已补齐旧测试依赖。若已完成2026-11-22独立设备实验，先读根目录《给新设备Codex的补验说明_20261122.md》，只做包核验及16项相关测试，不重复模型实验或启动R。首次完整复现者再按下段说明执行。

先阅读根目录《给新设备Codex的复现说明_20261122.md》。当前中文正文与补充材料在paper/manuscript/，正式文件名含“现版复验”。英文最后处理。

Model source:1.1.1.dev1. Install suitable CPU PyTorch, install the package and replication dependencies. The public full numerical route imports current source by default; --engine archived explicitly selects historical implementations. Current13 comparisons and30 simulation candidates passed; new aggregate results are in replication/evidence/current_release_20261121/.

SICdb records and fitted clinical states are excluded. Independently authorized users can rebuild from their own raw tables with validation/benchmarks/sicdb_raw_pipeline/ and verify using --canonical-only, without receiving the author's frozen records. Config, contracts and fingerprint evidence are included.

GPU timings require compatible GPU hardware. R is not started by default. Old experimental times remain associated with their original sources; do not divide cached R times by new Fast times to invent a paired benchmark. Logs and accepted cases are retained; memory recovery waiting and --resume-from are documented in replication/README.md.
'''
    # Keep an explicitly distributed test together with the script it imports.
    # Fail before publishing if this dependency is omitted from a future allowlist.
    for test,dependency in [('tests/test_job_logger.py','paper/scripts/replication_job_logger.py')]:
        if test in files and dependency not in files:
            raise ValueError(f'Bundled test dependency missing: {test} -> {dependency}')
    forbidden=[name for name in files if Path(name).suffix.lower() in ('.pt','.rds','.rdata','.parquet','.db','.duckdb')]
    if forbidden:
        raise ValueError('Clinical/binary state extension in public bundle: '+str(forbidden))
    records=[dict(path=name,bytes=p.stat().st_size,sha256=sha(p)) for name,p in sorted(files.items())]
    import json
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as archive:
        for name,path in sorted(files.items()):
            archive.write(path,name)
        archive.writestr('START_HERE.md',modern_start if modern else 'FastLCMM replication revision ('+a.manuscript_version+')\n\nFor new-device Codex execution, first read 给新设备Codex的复现说明_整合版_20261024.md at the package root. Other replication details are in replication/README.md.\nThe current manuscript groups synthetic correctness, synthetic performance, and SICdb applications in that order. The table/figure crosswalk is in paper/tables/validation_20261023_structured/STRUCTURE_MAP.json. In v8, Tables7/8 and Figure4 use the independent6,000-unit/240,000-row public design from replication/make_large_synthetic_data.py; provenance is in paper/tables/validation_20261023_independent/NEW_BENCHMARK_PROVENANCE.json. The earlier size-matched generator and aggregate tables are historical materials.\nInstall a suitable CPU or CUDA PyTorch build, install the package, and install replication/requirements-replication.txt.\nThe new guide documents the CPU paths tested on 2026-10-23; archive guides retain their earlier, more restrictive hardware descriptions.\nPer-experiment source versions and execution status are recorded by the replication entry points.\nCurrent release1.1.1.dev1 uses replication/CURRENT_RELEASE_SOURCE.json and the matching dev1 wheel. Run python replication/run_default.py for the historical CPU representative profile and python replication/run_full.py --scope nonlinear for current-source nonlinear validation; --scope nonlinear-archived explicitly selects the historical implementation. Release snapshots, inputs and acceptance sources are separately recorded.\nOriginal SICdb records and local fitted clinical states are not included.\n')
        archive.writestr('PUBLIC_BUNDLE_MANIFEST.json',json.dumps(dict(files=records,
            manuscript_version=a.manuscript_version,current_manuscript=[f'paper/manuscript/{n}' for n in manuscript_names],
            clinical_inputs_included=False,local_run_results_included=False),ensure_ascii=False,indent=2))
    with zipfile.ZipFile(dest) as archive:
        if archive.testzip() is not None:
            raise ValueError('Bundle integrity check failed')
    report=dict(bundle=str(dest),bundle_sha256=sha(dest),files=len(records),bytes=dest.stat().st_size,
        manuscript_version=a.manuscript_version,model_jobs=0,R_jobs=0,random_seed=None,
        input_checksums=dict(archive_manifest=sha(ARCHIVE/'PACKAGE_MANIFEST.json')),
        clinical_inputs_included=False,actual_elapsed_sec=time.perf_counter()-started)
    write(dest.with_suffix('.manifest.json'),report)
    print(json.dumps(report,ensure_ascii=False))

if __name__=='__main__':
    main()
