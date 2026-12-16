"""Rebuild Figures 1\u20137 in public-to-real order from aggregate CSVs only."""
from pathlib import Path
import argparse,hashlib,json,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--tables',type=Path,default=ROOT/'paper/tables/validation_20261013')
p.add_argument('--out',type=Path,default=ROOT/'paper/figures/validation_20261023_structured')
p.add_argument('--scale-csv',type=Path,default=ROOT/'replication/evidence/SUPPLEMENT_S1_PUBLIC_SCALE.csv')
a=p.parse_args();start=time.perf_counter()
if a.out.exists() and any(a.out.iterdir()):raise ValueError('Choose a new or empty figure directory')
a.out.mkdir(parents=True,exist_ok=True)
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
subprocess.run([sys.executable,ROOT/'paper/scripts/make_concise_figures_20261023.py','--tables',a.tables,'--out',a.out/'legacy_rebuild'],check=True)
names={
 'figure1_workflow':'figure1_workflow',
 'figure2_continuous_reference':'figure2_continuous_reference',
 'figure3_simulation_recovery':'figure3_simulation_recovery',
 'figure4_full_hourly':'figure6_full_hourly',
 'figure5_search_quality':'figure5_search_quality',
 'figure6_device_comparison':'figure7_device_comparison'}
records=[]
for source,target in names.items():
 for ext in ('png','pdf','svg','tiff'):
  src=a.out/'legacy_rebuild'/f'{source}.{ext}'
  dst=a.out/f'{target}.{ext}'
  shutil.copy2(src,dst)
  records.append(dict(path=dst.name,sha256=sha(dst),previous_figure=source))
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
frame=pd.read_csv(a.scale_csv)
shown=frame[frame.K>=2]
fig,axes=plt.subplots(1,3,figsize=(9,3),layout='constrained')
axes[0].bar(shown.K,shown.fit_sec,color='#3775BA');axes[0].set_ylabel('Step fit time (s)')
axes[1].plot(shown.K,shown.BIC-shown.BIC.min(),'o-',color='#3775BA');axes[1].set_ylabel('BIC - grid minimum');axes[1].set_ylim(bottom=0)
axes[1].text(.98,.95,f"Minimum at K={int(shown.loc[shown.BIC.idxmin(),'K'])}",ha='right',va='top',transform=axes[1].transAxes,fontsize=9)
axes[2].plot(shown.K,shown.min_class_n,'o-',color='#3775BA');axes[2].set_ylabel('Minimum class size');axes[2].set_ylim(bottom=0)
for ax,label in zip(axes,'abc'):
 ax.set_xlabel('K');ax.set_xticks(shown.K);ax.set_title(label,loc='left',fontweight='bold');ax.spines[['top','right']].set_visible(False)
for ext in ('png','pdf','svg'):
 dst=a.out/f'figure4_public_scale.{ext}';fig.savefig(dst,dpi=240);records.append(dict(path=dst.name,sha256=sha(dst),source=a.scale_csv.name))
plt.close(fig)
previous=ROOT/'paper/figures/validation_20261023_concise'
checks={target:sha(a.out/f'{target}.png')==sha(previous/f'{source}.png') for source,target in names.items()}
assert all(checks.values())
public_match=sha(a.out/'figure4_public_scale.png')==sha(ROOT/'replication/evidence/SUPPLEMENT_FIGURE_S1.png')
if a.scale_csv.name=='SUPPLEMENT_S1_PUBLIC_SCALE.csv':assert public_match
record=dict(figures=7,files=records,original_six_png_unchanged=checks,public_figure_png_unchanged=public_match,
 input_checksums={p.name:sha(p) for p in a.tables.glob('*.csv')}|{a.scale_csv.name:sha(a.scale_csv)},
 random_seed='No random generation; source seeds retained in CSVs',actual_elapsed_sec=time.perf_counter()-start,
 software_versions=dict(python=sys.version,pandas=pd.__version__,matplotlib=matplotlib.__version__),new_fit_jobs=0,R_jobs=0)
(a.out/'FIGURE_MANIFEST.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(figures=7,old_six_png_identical=True,public_png_identical=public_match,new_fit_jobs=0,seconds=record['actual_elapsed_sec'])))
