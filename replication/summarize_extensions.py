"""Separate supplementary tables from new scale/device/R runs; never edit old tables."""
import argparse
from pathlib import Path
import time
import pandas as pd
from common import load,fresh_out,finish,sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scale',type=Path)
    p.add_argument('--device',type=Path)
    p.add_argument('--r-runs',nargs='*',type=Path,default=[])
    p.add_argument('--fast-runs',nargs='*',default=[],help='method=directory for newly measured matching Fast runs')
    p.add_argument('--out')
    a=p.parse_args()
    out=fresh_out(a.out,'extensions_summary')
    started=time.perf_counter()
    hashes=[]
    if a.scale:
        rows=[]
        scale_manifest=load(a.scale/'MANIFEST.json')
        for record in load(a.scale/'PROGRESS.json'):
            r,v,s=record['result'],record['audit'],record['resource']
            pp=pd.read_csv(a.scale/f'K{record["K"]}'/'postprob.csv')
            counts=pp['class'].value_counts().reindex(range(1,record['K']+1),fill_value=0)
            rows.append(dict(K=record['K'],N=r['N'],L=r['L'],M=r['M'],fit_sec=r['fit_elapsed_sec'],
                conv=r['conv'],BIC=r['BIC'],max_abs_total_score=v['max_abs_original_total_score'],
                min_class_n=int(counts.min()),RSS_GiB=s['peak_rss_bytes']/2**30,
                GPU_MiB=r['gpu_peak_allocated_bytes']/2**20,audit_pass=v['audit_pass'],
                seed=scale_manifest['seed'],input_sha256=scale_manifest['input_sha256']))
        pd.DataFrame(rows).to_csv(out/'SUPPLEMENT_S1_PUBLIC_SCALE.csv',index=False)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        frame=pd.DataFrame(rows)
        shown=frame[frame.K>=2]
        fig,axes=plt.subplots(1,3,figsize=(9,3),layout='constrained')
        axes[0].bar(shown.K,shown.fit_sec,color='#3775BA')
        axes[0].set_ylabel('Step fit time (s)')
        axes[1].plot(shown.K,shown.BIC-shown.BIC.min(),'o-',color='#3775BA')
        axes[1].set_ylabel('BIC - grid minimum')
        axes[1].set_ylim(bottom=0)
        axes[1].text(.98,.95,f"Minimum at K={int(shown.loc[shown.BIC.idxmin(),'K'])}",
            ha='right',va='top',transform=axes[1].transAxes,fontsize=9)
        axes[2].plot(shown.K,shown.min_class_n,'o-',color='#3775BA')
        axes[2].set_ylabel('Minimum class size')
        axes[2].set_ylim(bottom=0)
        for ax,label in zip(axes,'abc'):
            ax.set_xlabel('K');ax.set_xticks(shown.K)
            ax.set_title(label,loc='left',fontweight='bold')
            ax.spines[['top','right']].set_visible(False)
        for ext in ('png','pdf','svg'):
            fig.savefig(out/('SUPPLEMENT_FIGURE_S1.'+ext),dpi=240)
        plt.close(fig)
        hashes.append(dict(path=str(a.scale/'PROGRESS.json'),sha256=sha(a.scale/'PROGRESS.json')))
    if a.device:
        data=load(a.device/'DEVICE_COMPARISON.json')
        meta=load(a.device/'MANIFEST.json')
        pd.DataFrame([dict(N=meta['subjects'],L=meta['rows'],M=len(meta['markers']),K=2,starts=5,
            seed=meta['seed'],input_sha256=meta['input_sha256'],**data)]).to_csv(
            out/'SUPPLEMENT_S2_PUBLIC_DEVICE.csv',index=False)
        hashes.append(dict(path=str(a.device/'DEVICE_COMPARISON.json'),sha256=sha(a.device/'DEVICE_COMPARISON.json')))
    rows=[]
    fast_runs={key:Path(value) for key,value in (item.split('=',1) for item in a.fast_runs)}
    for directory in a.r_runs:
        if not (directory/'native/RESULT.csv').exists():
            protocol=load(directory/'PROTOCOL.json')
            args=protocol['arguments']
            rows.append(dict(run=directory.name,state='not_completed',method=args['case'],
                parallel_type=args['mode'],workers=args['workers'],
                reason=load(directory/'RUN_SUMMARY.json').get('error'),
                input_sha256=protocol['input_sha256']))
            continue
        record=pd.read_csv(directory/'native/RESULT.csv').iloc[0].to_dict()
        record.update(run=directory.name,state='completed',input_sha256=load(directory/'PROTOCOL.json')['input_sha256'])
        record['new_paired_Fast_speed_ratio']=None
        record['ratio_note']='Requires corresponding new Fast endpoint and classification comparison; archived Fast seconds not substituted'
        fast=fast_runs.get(record['method'])
        if fast:
            from sklearn.metrics import adjusted_rand_score
            if (fast/'comparison_summary.csv').exists():
                fr=pd.read_csv(fast/'comparison_summary.csv').iloc[0]
                fast_time=float(fr.fast_time_sec)
                fast_bic=float(fr.fast_BIC)
                fast_conv=int(fr.fast_conv)
                paths=list(fast.glob('*_fast_postprob.csv'))
                if len(paths)!=1:
                    raise ValueError('Expected one new Fast posterior file')
                fp=pd.read_csv(paths[0])
            else:
                fr=load(fast/'summary.json')
                fast_time=fr['elapsed_sec'];fast_bic=fr['BIC'];fast_conv=fr['conv']
                fp=pd.read_parquet(fast/'posteriors.parquet')
            rp=pd.read_csv(directory/'native/postprob.csv')
            fp=fp.rename(columns={'subject_id':'ID'})
            joined=rp[['ID','class']].merge(fp[['ID','class']],on='ID',validate='one_to_one',suffixes=('_R','_Fast'))
            if len(joined)!=len(rp) or len(joined)!=len(fp):
                raise ValueError('R/Fast subject sets differ')
            ari=adjusted_rand_score(joined.class_R,joined.class_Fast)
            delta=fast_bic-float(record['BIC'])
            qualified=int(record['conv'])==fast_conv==1 and ari==1 and abs(delta)<=.001
            record.update(Fast_new_workflow_sec=fast_time,Fast_BIC=fast_bic,Fast_conv=fast_conv,
                delta_BIC_Fast_minus_R=delta,ARI_R=ari,numerically_qualified=qualified,
                new_paired_Fast_speed_ratio=float(record['workflow_sec'])/fast_time if qualified else None,
                ratio_note='New measured R workflow / matching new Fast workflow; one run per configuration',
                Fast_run=str(fast))
        rows.append(record)
        hashes.append(dict(path=str(directory/'native/RESULT.csv'),sha256=sha(directory/'native/RESULT.csv')))
    if rows:
        pd.DataFrame(rows).to_csv(out/'SUPPLEMENT_S3_R_PARALLEL.csv',index=False)
    finish(out,started,input_checksums=hashes,seeds='Recorded in each source protocol',
        fitting_executed=False,published_tables_overwritten=False,
        outputs=sorted(p.name for p in out.glob('*.csv')))

if __name__=='__main__':
    main()
