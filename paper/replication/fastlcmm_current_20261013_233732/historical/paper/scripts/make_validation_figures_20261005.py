"""Editable, aggregate-only figures from the executed first-paper tables."""
import argparse
import json
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
BLUE,GREY,ORANGE='#3775BA','#767676','#B86B35'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
    'font.size':7,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':.7,'legend.frameon':False,
    'xtick.labelsize':7,'ytick.labelsize':7,'savefig.facecolor':'white'})

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tables',default=str(ROOT/'paper/tables/validation_20261005'))
    parser.add_argument('--out',default=str(ROOT/'paper/figures/validation_20261005'))
    parser.add_argument('--figures',default='reference,full,devices,simulation')
    args=parser.parse_args()
    tables,out=Path(args.tables),Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    selected=set(args.figures.split(','))
    captions=[]
    qa=[]
    def save(fig,name,caption,source):
        for fmt in ('svg','pdf','png','tiff'):
            kwargs={'dpi':600 if fmt=='tiff' else 240}
            if fmt=='tiff': kwargs['pil_kwargs']={'compression':'tiff_lzw'}
            fig.savefig(out/(name+'.'+fmt),**kwargs)
        plt.close(fig)
        editable='<text' in (out/(name+'.svg')).read_text(encoding='utf-8')
        qa.append({'figure':name,'backend':'Python/matplotlib','source_data':source,
            'editable_svg_text':editable,'pdf_fonttype':42,'tiff_dpi':600,
            'review':'Visual inspection pending; no hypothesis tests or inferred confidence intervals.'})
        captions.extend([f'## {name}','',caption,'',f'Source data: `{source}`.',''])
    def label(ax,letter):
        ax.text(-.12,1.035,letter,transform=ax.transAxes,fontweight='bold',fontsize=8)
    if 'reference' in selected:
        source='table1_continuous_R_reference.csv'
        frame=pd.read_csv(tables/source)
        labels=['Gaussian intercept','Gaussian slope','Class membership','Latent linear',
            'Latent beta','Latent splines','Multi linear','Multi splines','Multi beta*']
        names=['hlme_random_intercept','hlme_random_slope','hlme_classmb','lcmm_linear',
            'lcmm_beta','lcmm_splines','mult_linear_linear','mult_linear_splines','mult_linear_beta']
        frame=frame.set_index('method').loc[names].reset_index()
        colours=[BLUE if valid else ORANGE for valid in frame['strict_pass']]
        fig,axes=plt.subplots(1,2,figsize=(183/25.4,94/25.4),layout='constrained',sharey=True)
        y=np.arange(len(frame))
        axes[0].scatter(frame['delta_BIC'].abs(),y,c=colours,s=26,zorder=3)
        axes[0].set_xscale('log')
        axes[0].axvline(1,color=GREY,lw=.7,ls='--')
        axes[0].set_yticks(y,labels)
        axes[0].invert_yaxis()
        axes[0].set_xlabel('Absolute BIC difference from R')
        axes[0].set_title(f"Strict agreement: {int(frame['strict_pass'].sum())}/{len(frame)}",fontsize=8)
        valid=frame['r_conv']==1
        ratios=frame['historical_R_over_current_Fast']
        axes[1].scatter(ratios[valid],y[valid],c=np.asarray(colours)[valid],s=26,zorder=3)
        axes[1].axvline(1,color=GREY,lw=.7,ls='--')
        axes[1].set_xscale('log')
        axes[1].set_xlim(.1,30)
        axes[1].text(.15,y[-1],'R not converged',color=ORANGE,va='center')
        axes[1].set_xlabel('Historical R / current FastLCMM time')
        axes[1].set_title('Descriptive cached-reference timing',fontsize=8)
        for ax,letter in zip(axes,'ab'):
            label(ax,letter)
            ax.grid(axis='y',lw=.3,alpha=.25)
        save(fig,'figure2_continuous_reference',
            'Continuous K=2 reference comparisons. a, Absolute BIC differences; the dashed line is the prespecified numerical threshold of 1. Strict agreement also requires convergence in both implementations and ARI/aligned accuracy of 1. Eight scenarios pass; the multivariate beta reference has R conv=2 and remains unresolved (orange). b, Historical R time divided by current FastLCMM time for converged references. These are single runs in different recorded software environments, not contemporaneous paired R timings or estimates of hardware-only speedup. No uncertainty interval is inferred. Ordinal cases are outside this executed continuous comparison.',source)
    if 'full' in selected:
        source='table3_full_SICDB.csv'
        frame=pd.read_csv(tables/source).sort_values('K')
        if len(frame)!=4: raise ValueError('Full figure requires all four K results')
        fig,axes=plt.subplots(1,3,figsize=(183/25.4,78/25.4),layout='constrained')
        axes[0].bar(frame['K'],frame['elapsed_sec_including_minit']/60,color=BLUE,width=.55)
        axes[0].set_ylabel('Wall-clock time (min)')
        axes[0].set_ylim(0,float(frame['elapsed_sec_including_minit'].max()/60)*1.18)
        for k,v in zip(frame['K'],frame['elapsed_sec_including_minit']/60):
            axes[0].text(k,v+.12,f'{v:.2f}',ha='center',fontsize=7)
        delta=(frame['BIC']-frame['BIC'].iloc[0])/1000
        axes[1].plot(frame['K'],delta,'o-',color=BLUE,lw=1.2,ms=4)
        axes[1].set_ylabel('BIC difference / 1,000 (vs K=2)')
        axes[2].plot(frame['K'],frame['min_class_count'],'o-',color=BLUE,lw=1.2,ms=4)
        axes[2].set_ylabel('Smallest assigned class (ICU stays)')
        axes[2].set_ylim(0,float(frame['min_class_count'].max())*1.15)
        for index,(k,v) in enumerate(zip(frame['K'],frame['min_class_count'])):
            axes[2].annotate(str(v),(k,v),xytext=(0,5),textcoords='offset points',ha='left' if index==0 else 'center',fontsize=7)
        for ax,letter in zip(axes,'abc'):
            ax.set_xticks([2,3,4,5]);ax.set_xlabel('Number of classes, K');label(ax,letter)
        save(fig,'figure4_full_sicdb',
            'Completed four-marker fits in 6,017 ICU stays and 237,249 hourly aggregated rows. a, Wall-clock time for K=2\u20135, including a newly fitted K=1 initialization, multistart search, final precision polish and checkpoint logging. Each model uses 20 starts, a 50-iteration start budget, float64 and seed 20260703 on one RTX 5060 Laptop GPU. b, BIC difference relative to K=2; lower BIC within this tested range does not establish a true clinical class count. c, Smallest assigned class. Every point is one search protocol, without replicate-derived error bars. All four final fits satisfy the total-score convergence check; source data also record RAM and PyTorch allocation peaks. The figure does not demonstrate native minute-resolution fitting.',source)
    if 'devices' in selected:
        source='table5_device_pairs.csv'
        frame=pd.read_csv(tables/source)
        kernel=pd.read_csv(tables/'table6_fixed_kernel.csv').iloc[0]
        if len(frame)!=3 or not frame['frozen_initial_vectors'].all() or frame['initial_parameters_max_abs_difference'].max()!=0:
            raise ValueError('Device figure requires three exactly matched frozen-vector pairs')
        full_path=tables/'table7_full_device_search.csv'
        full=pd.read_csv(full_path).iloc[0] if full_path.exists() else None
        fig,axes=plt.subplots(1,3 if full is not None else 2,figsize=(183/25.4,82/25.4),layout='constrained')
        for offset,row in zip(np.linspace(-.06,.06,len(frame)),frame.itertuples()):
            axes[0].plot([offset,1+offset],[row.cpu_mixture_sec,row.gpu_mixture_sec],color='#CFCECE',lw=.8,zorder=1)
        for index,(column,colour) in enumerate([('cpu_mixture_sec',GREY),('gpu_mixture_sec',BLUE)]):
            vals=frame[column].to_numpy()
            offsets=np.linspace(-.06,.06,len(vals))
            axes[0].scatter(index+offsets,vals,s=22,color=colour,zorder=3)
            axes[0].plot([index-.12,index+.12],[np.median(vals)]*2,color='#272727',lw=1.3)
        axes[0].set_xticks([0,1],['CPU','GPU']);axes[0].set_ylabel('Mixture search time (s)')
        axes[0].set_title('300 ICU stays\nShared K=1 initialization',fontsize=8)
        if full is not None:
            axes[1].bar([0,1],[full['cpu_mixture_sec'],full['gpu_mixture_sec']],color=[GREY,BLUE],width=.5)
            axes[1].set_xticks([0,1],['CPU','GPU']);axes[1].set_ylabel('Mixture search time (s)')
            axes[1].set_title('6,017 ICU stays\nOne search pair',fontsize=8)
            axes[1].set_ylim(0,max(full['cpu_mixture_sec'],full['gpu_mixture_sec'])*1.2)
            axes[1].text(.5,.95,f"{full['cpu_over_gpu']:.2f}\xd7 CPU/GPU ratio",transform=axes[1].transAxes,ha='center',va='top')
        axes[-1].bar([0,1],[kernel['cpu_median_ms'],kernel['gpu_median_ms']],color=[GREY,BLUE],width=.5)
        axes[-1].set_xticks([0,1],['CPU','GPU']);axes[-1].set_ylabel('Likelihood + gradient (ms)')
        axes[-1].set_title('6,017 ICU stays\nFixed parameters',fontsize=8)
        axes[-1].set_ylim(0,max(kernel['cpu_median_ms'],kernel['gpu_median_ms'])*1.2)
        axes[-1].text(.5,.95,f"{kernel['cpu_over_gpu']:.2f}\xd7 GPU kernel speedup",transform=axes[-1].transAxes,ha='center',va='top')
        for ax,letter in zip(axes,'abc'): label(ax,letter)
        extra=(' The middle panel shows one full-cohort K=2 five-start pair with shared K=1 and exactly replayed CPU initial tensors, maxiter=50 and CPU then GPU order. It includes multistart search, final polishing and checkpoints, excludes shared K=1 fitting and input preparation, and has no replicate estimate of variation.' if full is not None else '')
        save(fig,'figure5_device_comparison',
            f"Same-engine CPU/GPU comparison. a, All {len(frame)} timing repeats on the fixed subset of 300 ICU stays with the same converged K=1 initialization, float64 precision and five-start search budget. Retained CPU initial tensors are replayed exactly on both devices and checked before each fit; same seed alone was insufficient for identical vectors in the archived exploratory comparison. Device order alternates; connecting lines pair repeats and black bars show medians. Initialization fitting and input preparation are excluded, while final polishing and checkpoint logging are included. Repeats measure timing variation, not independent datasets; endpoint and initial-parameter comparisons are in the source table.{extra} The final panel shows median fixed-parameter forward-and-backward evaluation in the full hourly cohort, after three warmups and 20 evaluations per device. This kernel ratio must not be interpreted as whole-search acceleration. CPU uses 16 PyTorch threads. No significance test or confidence interval is reported.",source+'; table6_fixed_kernel.csv'+('; table7_full_device_search.csv' if full is not None else ''))
    if 'simulation' in selected:
        source='table4_simulation_candidates.csv'
        frame=pd.read_csv(tables/source)
        datasets=frame['dataset'].drop_duplicates().tolist()
        if len(datasets)!=9: raise ValueError('Simulation figure requires all nine datasets')
        matrix=np.full((len(datasets),4),np.nan)
        labels=[];best=[]
        for index,name in enumerate(datasets):
            subset=frame[frame['dataset']==name]
            selected_row=subset.loc[subset['BIC'].idxmin()]
            best.append(selected_row)
            labels.append(f"K={int(selected_row['true_K'])}, seed {int(selected_row['seed'])}")
            for row in subset.itertuples(): matrix[index,int(row.K)-2]=row.delta_BIC+1
        fig,axes=plt.subplots(1,2,figsize=(183/25.4,112/25.4),layout='constrained',gridspec_kw={'width_ratios':[2,1]})
        cmap=plt.get_cmap('Blues').copy();cmap.set_bad('#EEEEEE')
        im=axes[0].imshow(matrix,cmap=cmap,norm=LogNorm(vmin=1,vmax=np.nanmax(matrix)),aspect='auto')
        axes[0].set_yticks(range(len(datasets)),labels)
        axes[0].set_xticks(range(4),[2,3,4,5]);axes[0].set_xlabel('Candidate K')
        for index,name in enumerate(datasets):
            for row in frame[(frame['dataset']==name) & (frame['conv']!=1)].itertuples():
                axes[0].scatter(int(row.K)-2,index,marker='x',s=32,color=ORANGE,lw=1)
        axes[0].set_title('\xd7: candidate not strictly converged',fontsize=8)
        for index,row in enumerate(best):
            colour='#272727' if row['conv']==1 and row['K']==row['true_K'] else ORANGE
            axes[0].scatter(int(row['K'])-2,index,marker='s',s=120,facecolors='none',edgecolors=colour,lw=1.1)
        fig.colorbar(im,ax=axes[0],label='BIC difference + 1 (log scale)',shrink=.8)
        for index,row in enumerate(best):
            valid=row['conv']==1 and row['K']==row['true_K']
            axes[1].scatter(row['truth_ari'],index,color=BLUE if valid else ORANGE,s=26)
        axes[1].set_ylim(len(datasets)-.5,-.5);axes[1].set_yticks([])
        axes[1].set_xlim(0,1.05);axes[1].set_xlabel('ARI of BIC-selected model')
        axes[1].axvline(1,color=GREY,lw=.7,ls='--')
        for ax,letter in zip(axes,'ab'): label(ax,letter)
        save(fig,'figure3_simulation_recovery',
            'Hidden-label recovery in nine retained clean four-marker simulations: three datasets each at true K=2, 3 and 4, 300 subjects and 12 planned time points. Each dataset uses GPU float64, the original seed, random_minit, ten starts, a 20-iteration start budget and a 30-iteration K=1 budget. a, Candidate BIC difference from the dataset minimum, displayed as difference+1 on a log colour scale; outlined cells indicate the BIC-selected candidate, orange crosses indicate candidates without strict convergence, and grey cells were outside the original candidate grid. b, Selected-model ARI after joining truth and predictions by subject ID. Orange marks a selected model that did not both converge and match the generating K. Truth columns were removed before fitting. Non-selected candidates remain in BIC comparisons. This controlled design does not establish robustness in difficult mixtures, parameter coverage, or arbitrary clinical data.',source)
    (out/'figure_captions.md').write_text('\n'.join(captions),encoding='utf-8')
    (out/'figure_qa.json').write_text(json.dumps(qa,indent=2),encoding='utf-8')
    print(json.dumps(qa))

if __name__=='__main__': main()
