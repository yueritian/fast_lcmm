"""Build new numerical tables/figure from completed fits, not published CSVs."""
import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
from common import HIST, load, fresh_out, finish, write, sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',nargs='+',type=Path,required=True)
    p.add_argument('--out')
    a=p.parse_args()
    started=time.perf_counter()
    out=fresh_out(a.out,'public_summary')
    public,simulation={},{}
    for root in a.runs:
        if not (root/'PROGRESS.json').exists():
            continue
        for item in load(root/'PROGRESS.json'):
            if not item.get('pass'):
                continue
            if 'K' in item:
                key=(item['case'],item['K'])
                if key in simulation:
                    raise ValueError('Duplicate simulation endpoint; select a single run per case')
                simulation[key]=item
            else:
                if item['case'] in public:
                    raise ValueError('Duplicate public endpoint; select a single run per case')
                row=pd.read_csv(root/item['case']/'comparison_summary.csv').iloc[0].to_dict()
                # Archived R seconds must not become a new paired CPU speed ratio.
                row.pop('r_time_sec',None)
                row.pop('speedup_fast_vs_R',None)
                row.update(case=item['case'],source=item['source'],input_sha256=item['input_sha256'],seed=item['seed'],
                    execution_device=item['device'],R_reference='archived numerical endpoint; R timing excluded')
                public[item['case']]=row
    public_frame=pd.DataFrame(public.values())
    if not public_frame.empty:
        public_frame[public_frame['case'].str.startswith('n50_')].to_csv(out/'TABLE3_NEW.csv',index=False)
        public_frame[public_frame['case'].str.startswith('n500_')].to_csv(out/'TABLE4_NEW.csv',index=False)
    simulations=pd.DataFrame(simulation.values())
    completed_groups=[]
    expected=load(HIST/'REPLICATION_PLAN.json')['truth_cases']
    for item in expected:
        rows=[r for (name,k),r in simulation.items() if name==item['name']]
        if sorted(r['K'] for r in rows)==sorted(item['candidate_K']):
            best=min(rows,key=lambda r:r['BIC'])
            completed_groups.append(dict(dataset=item['name'],selected_K=best['K'],generated_K=item['true_K'],
                ARI=best['ARI'],pass_=best['K']==item['true_K'] and best['ARI']==1))
    if not simulations.empty:
        simulations.to_csv(out/'SIMULATION_CANDIDATES_NEW.csv',index=False)
        pd.DataFrame(completed_groups).to_csv(out/'SIMULATION_SELECTED_NEW.csv',index=False)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        matrix=np.full((len(expected),4),np.nan)
        for i,item in enumerate(expected):
            rows=[r for (name,k),r in simulation.items() if name==item['name']]
            if rows:
                low=min(r['BIC'] for r in rows)
                for row in rows:
                    matrix[i,row['K']-2]=row['BIC']-low
        fig,axes=plt.subplots(1,2,figsize=(10,5),layout='constrained')
        im=axes[0].imshow(matrix,aspect='auto',cmap='Blues')
        axes[0].set_xticks(range(4),[2,3,4,5]);axes[0].set_xlabel('Candidate K')
        axes[0].set_yticks(range(9),[x['name'].removeprefix('truth_').replace('_core4_n300_t12','') for x in expected],fontsize=7)
        fig.colorbar(im,ax=axes[0],label='BIC - dataset minimum')
        for i,item in enumerate(expected):
            rows=[r for (name,k),r in simulation.items() if name==item['name']]
            if rows:
                k=min(rows,key=lambda r:r['BIC'])['K']-2
                from matplotlib.patches import Rectangle
                axes[0].add_patch(Rectangle((k-.48,i-.48),.96,.96,fill=False,edgecolor='black'))
        ordered=sorted(simulation.values(),key=lambda r:(r['case'],r['K']))
        axes[1].scatter(range(1,len(ordered)+1),[r['score'] for r in ordered],s=14)
        axes[1].axhline(1e-4,color='grey',linestyle='--')
        axes[1].set_yscale('log');axes[1].set_xlabel('Candidate index');axes[1].set_ylabel('Maximum absolute total score')
        axes[0].set_title('a  New fitted BIC and selected K',loc='left',fontsize=10)
        axes[1].set_title('b  Independently recomputed score',loc='left',fontsize=10)
        for extension in ('png','pdf','svg'):
            fig.savefig(out/('FIGURE3_NEW.'+extension),dpi=200)
        plt.close(fig)
    coverage=dict(table3_rows=sum(k.startswith('n50_') for k in public),
        table4_rows=sum(k.startswith('n500_') for k in public),simulation_candidates=len(simulation),
        simulation_complete_datasets=len(completed_groups),recovery_all_pass=bool(completed_groups) and all(x['pass_'] for x in completed_groups))
    write(out/'COVERAGE.json',coverage)
    finish(out,started,coverage=coverage,input_run_summaries=[dict(path=str(r),sha256=sha(r/'PROGRESS.json'))
        for r in a.runs if (r/'PROGRESS.json').exists()],
        seeds=sorted({r['seed'] for r in simulation.values()}|{r['seed'] for r in public.values()}),
        fitting_executed=False,published_tables_overwritten=False)

if __name__=='__main__':
    main()
