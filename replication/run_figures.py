"""Rebuild manuscript figures from aggregate CSVs; select structured or legacy order."""
import argparse
from pathlib import Path
import subprocess
import sys
import time
from common import ROOT,fresh_out,sha,finish

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out')
    p.add_argument('--layout',choices=['reviewed','independent','structured','legacy'],default='reviewed')
    p.add_argument('--example-dir',type=Path,default=ROOT/'paper/tables/validation_20261121_worked_example_final',
        help='Public worked-example exports; regenerate with worked_example.py --fit --out NEW_DIRECTORY')
    a=p.parse_args()
    out=fresh_out(a.out,'figures')
    started=time.perf_counter()
    tables=ROOT/'paper/tables/validation_20261013'
    inputs={p.name:sha(p) for p in tables.glob('*.csv')}
    script='make_concise_figures_20261023.py' if a.layout=='legacy' else 'make_structured_figures_20261023.py'
    scale_csv=ROOT/'replication/evidence'/('PUBLIC_SCALE_INDEPENDENT_20261023.csv' if a.layout in {'reviewed','independent'} else 'SUPPLEMENT_S1_PUBLIC_SCALE.csv')
    if a.layout!='legacy':
        inputs[scale_csv.name]=sha(scale_csv)
    base=out/'historical_rebuild' if a.layout=='reviewed' else out
    subprocess.run([sys.executable,ROOT/'paper/scripts'/script,
        '--tables',tables,'--out',base,*(['--scale-csv',scale_csv] if a.layout!='legacy' else [])],check=True)
    figures=out
    if a.layout=='reviewed':
        example=a.example_dir.resolve()
        for extension in ('png','svg','pdf'):
            path=example/f'figure2_worked_example.{extension}'
            inputs[str(path)]=sha(path)
        figures=out/'reviewed'
        subprocess.run([sys.executable,ROOT/'paper/scripts/prepare_reviewed_figures_20261121.py',
            '--old-dir',base,'--example-dir',example,'--out',figures],check=True)
    finish(out,started,input_checksums=inputs,random_seed=None,
        covered=['Figures 1\u20137 in v12/v11/v10' if a.layout=='reviewed' else 'Figures 1\u20136 in v6 order' if a.layout=='legacy' else 'Figures 1\u20137 in v9/v8/v7 order'],
        layout=a.layout,figure_directory=str(figures),R_jobs=0,model_jobs=0,
        interpretation='Aggregate graph reconstruction only. Worked-example exports are supplied separately; use worked_example.py --fit to rerun those fits. Restricted fits are not rerun.')

if __name__=='__main__':
    main()
