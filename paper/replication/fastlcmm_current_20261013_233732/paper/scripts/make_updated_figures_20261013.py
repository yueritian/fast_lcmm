"""Rebuild all manuscript plots using aggregate CSVs only; no model/R calls."""
from pathlib import Path
import argparse
import hashlib
import json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser()
parser.add_argument('--tables',type=Path,default=ROOT/'paper/tables/validation_20261013')
parser.add_argument('--out',type=Path,default=ROOT/'paper/figures/validation_20261013')
args=parser.parse_args()
T,O=args.tables,args.out
O.mkdir(parents=True,exist_ok=True)
BLUE,GREY,ORANGE='#3775BA','#767676','#B86B35'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
 'font.size':8,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,
 'axes.spines.right':False,'legend.frameon':False,'axes.linewidth':.7,'savefig.facecolor':'white'})
qa=[]
def label(ax,l):
    ax.text(-.13,1.05,l,transform=ax.transAxes,fontweight='bold',fontsize=9)
def save(fig,name,sources):
    for ext in ('png','svg','pdf','tiff'):
        opt={'dpi':600 if ext=='tiff' else 240}
        if ext=='tiff':opt['pil_kwargs']={'compression':'tiff_lzw'}
        fig.savefig(O/f'{name}.{ext}',**opt)
    assert '<text' in (O/f'{name}.svg').read_text(encoding='utf-8')
    qa.append(dict(figure=name,editable_svg_text=True,tiff_dpi=600,source_csv=sources,
                   outputs={ext:hashlib.sha256((O/f'{name}.{ext}').read_bytes()).hexdigest() for ext in ('png','svg','pdf','tiff')},
                   new_fits=0,visual_QA='pending'))
    plt.close(fig)

fig,ax=plt.subplots(figsize=(172/25.4,72/25.4),layout='constrained')
ax.set_xlim(-.12,10.12);ax.set_ylim(0,4);ax.axis('off')
blocks=[('Long-format input','Unit ID, time\ncontinuous markers'),('LCMM model','Class trajectories\nrandom effects + links'),('Marginal likelihood','Exact integration\nindexed aggregation'),('Search and audit','Multiple starts\nscore + information'),('Model outputs','BIC, posterior classes\nper-start diagnostics')]
for i,(title,detail) in enumerate(blocks):
    x=i*2+.05
    ax.add_patch(FancyBboxPatch((x,1.3),1.75,1.35,boxstyle='round,pad=.08',fc='#EDF3F9',ec=BLUE,lw=.8))
    ax.text(x+.875,2.27,title,ha='center',va='center',weight='bold',fontsize=7.6)
    ax.text(x+.875,1.77,detail,ha='center',va='center',fontsize=7.3,linespacing=1.6)
    if i<4:ax.annotate('',xy=(x+1.98,1.98),xytext=(x+1.79,1.98),arrowprops={'arrowstyle':'->','color':GREY})
ax.text(5,3.3,'FastLCMM: one statistical objective on CPU and GPU',ha='center',weight='bold',fontsize=10)
ax.text(5,.7,'Optional alternative-mode retention: preserve a verified local solution for the next K',ha='center',fontsize=8)
save(fig,'figure1_workflow',[])

c=pd.read_csv(T/'historical_table1_continuous_R_reference.csv')
names=['hlme_random_intercept','hlme_random_slope','hlme_classmb','lcmm_linear','lcmm_beta','lcmm_splines','mult_linear_linear','mult_linear_splines']
c=c.set_index('method').loc[names]
fig,axes=plt.subplots(1,2,figsize=(172/25.4,94/25.4),layout='constrained',gridspec_kw={'width_ratios':[1.6,1]})
y=np.arange(8)
axes[0].scatter(c.delta_BIC,y,c=BLUE,s=23)
axes[0].set_yticks(y,['Gaussian intercept','Gaussian slope','Class covariate','Latent linear','Latent beta','Latent I-spline','Multi linear','Multi I-spline'])
axes[0].invert_yaxis();axes[0].axvline(0,color=GREY,ls='--',lw=.7)
axes[0].set_xlabel('Fast \u2212 R BIC');axes[0].ticklabel_format(axis='x',style='sci',scilimits=(-3,-3));axes[0].set_title('Eight qualified frozen-reference fits',fontsize=8)
cur=pd.read_csv(T/'current_end_to_end.csv')
beta=cur[cur['case']=='beta_difficult_mode_K2'].iloc[0]
ref=pd.read_csv(T/'beta_reference_diagnostic.csv').iloc[0]
axes[1].scatter([0,1],[beta.BIC-ref.R_BIC,0],s=38,c=[BLUE,'white'],edgecolors=[BLUE,ORANGE])
axes[1].axhline(0,c=GREY,ls='--',lw=.7)
axes[1].set_xticks([0,1],['Current Fast','R conv2']);axes[1].set_ylabel('\u0394BIC relative to archived R');axes[1].set_ylim(-1,.4)
axes[1].set_title('Separate linear\u2013beta diagnostic',fontsize=8)
axes[1].text(.5,.9,'Unconverged R:\nexcluded from parity count',transform=axes[1].transAxes,ha='center',color=ORANGE,fontsize=7.5)
for ax,l in zip(axes,'ab'):label(ax,l)
save(fig,'figure2_continuous_reference',['historical_table1_continuous_R_reference.csv','current_end_to_end.csv','beta_reference_diagnostic.csv'])

m=pd.read_csv(T/'simulation_all30.csv')
datasets=m.dataset.drop_duplicates().tolist();values=np.full((9,4),np.nan)
labels=[];best=[]
for i,d in enumerate(datasets):
    rows=m[m.dataset==d];b=rows.loc[rows.new_BIC.idxmin()];best.append(int(b.K))
    truek=int(d.split('_k')[1][0]);labels.append(f'True K={truek}, seed {int(b.seed)}')
    for _,r in rows.iterrows():values[i,int(r.K)-2]=r.new_BIC-b.new_BIC+1
fig,axes=plt.subplots(1,2,figsize=(172/25.4,102/25.4),layout='constrained',gridspec_kw={'width_ratios':[1.7,1]})
cmap=plt.get_cmap('Blues').copy();cmap.set_bad('#EEEEEE')
im=axes[0].imshow(values,cmap=cmap,norm=LogNorm(vmin=1,vmax=np.nanmax(values)),aspect='auto')
axes[0].set_yticks(range(9),labels,fontsize=7);axes[0].set_xticks(range(4),[2,3,4,5]);axes[0].set_xlabel('Candidate K')
for i,k in enumerate(best):axes[0].add_patch(Rectangle((k-2-.45,i-.45),.9,.9,fill=False,ec='#333333',lw=1))
fig.colorbar(im,ax=axes[0],label='\u0394BIC + 1 (log colour scale)',shrink=.7)
axes[0].set_title('Selected K = generated K: 9/9',fontsize=8)
axes[1].scatter(np.arange(1,31),m.new_full_score,c=BLUE,s=14)
axes[1].set_yscale('log');axes[1].axhline(1e-4,color=ORANGE,ls='--',lw=.8)
axes[1].set_xlabel('Candidate index');axes[1].set_ylabel('Maximum absolute total score')
axes[1].set_ylim(1e-11,3e-4);axes[1].set_title('Independent audit: 30/30',fontsize=8)
for ax,l in zip(axes,'ab'):label(ax,l)
save(fig,'figure3_simulation_recovery',['simulation_all30.csv','simulation_selected9.csv'])

f=pd.read_csv(T/'full_hourly_current.csv')
fig,axes=plt.subplots(1,3,figsize=(172/25.4,80/25.4),layout='constrained')
axes[0].bar(f.K,f.fit_sec/60,color=BLUE,width=.6);axes[0].set_ylabel('Single-K fit time (min)');axes[0].set_ylim(0,13)
for k,v in zip(f.K,f.fit_sec/60):axes[0].text(k,v+.2,f'{v:.2f}',ha='center',fontsize=7)
axes[1].plot(f.K,(f.BIC-f.BIC.min())/1000,'o-',color=BLUE,ms=4);axes[1].set_ylabel('\u0394BIC / 1,000 (vs K=5)')
axes[2].plot(f.K,f.min_class_n,'o-',color=BLUE,ms=4);axes[2].set_ylabel('Smallest assigned class (stays)');axes[2].set_ylim(0,1600)
for k,v in zip(f.K,f.min_class_n):axes[2].annotate(str(v),(k,v),xytext=(0,7),textcoords='offset points',ha='center',fontsize=7)
for ax,l in zip(axes,'abc'):ax.set_xticks([2,3,4,5]);ax.set_xlabel('K');label(ax,l)
save(fig,'figure4_full_hourly',['full_hourly_current.csv'])

d=pd.read_csv(T/'historical_table5_device_pairs.csv');fd=pd.read_csv(T/'historical_table7_full_device_search.csv').iloc[0];kernel=pd.read_csv(T/'historical_table6_fixed_kernel.csv').iloc[0]
fig,axes=plt.subplots(1,3,figsize=(172/25.4,83/25.4),layout='constrained')
for off,r in zip([-.06,0,.06],d.itertuples()):axes[0].plot([off,1+off],[r.cpu_mixture_sec,r.gpu_mixture_sec],color='#CCCCCC',lw=.7)
for i,(key,col) in enumerate([('cpu_mixture_sec',GREY),('gpu_mixture_sec',BLUE)]):
    vals=d[key].to_numpy();axes[0].scatter(i+np.array([-.06,0,.06]),vals,c=col,s=22);axes[0].plot([i-.12,i+.12],[np.median(vals)]*2,c='#222222')
axes[0].set_ylabel('Search time (s)');axes[0].set_title('300 stays; three pairs',fontsize=8)
for ax,r,cols,ylabel,title in [(axes[1],fd,['cpu_mixture_sec','gpu_mixture_sec'],'Search time (s)','6,017 stays; one pair'),(axes[2],kernel,['cpu_median_ms','gpu_median_ms'],'Likelihood + gradient (ms)','6,017 stays; fixed parameters')]:
    ax.bar([0,1],[r[c] for c in cols],color=[GREY,BLUE],width=.55);ax.set_ylabel(ylabel);ax.set_title(title,fontsize=8)
for ax,l in zip(axes,'abc'):ax.set_xticks([0,1],['CPU','GPU']);label(ax,l)
save(fig,'figure6_device_comparison',['historical_table5_device_pairs.csv','historical_table7_full_device_search.csv','historical_table6_fixed_kernel.csv'])

s=pd.read_csv(T/'small_real_R_endpoints.csv');controls=pd.read_csv(T/'search_controls.csv')
fig,axes=plt.subplots(1,2,figsize=(172/25.4,83/25.4),layout='constrained')
for budget,col,marker,lab in [('low',BLUE,'o','5 starts / budget10'),('regular',ORANGE,'s','20 starts / budget50')]:
    sub=s[s.budget==budget];axes[0].plot(sub.K,sub.delta_BIC,marker+'-',c=col,label=lab,ms=4)
axes[0].axhline(0,c=GREY,ls='--',lw=.8);axes[0].set_xticks([3,4,5]);axes[0].set_xlabel('K');axes[0].set_ylabel('Fast \u2212 archived R BIC');axes[0].legend(fontsize=7,loc='lower right');axes[0].set_title('Different search workflows',fontsize=8)
single=controls[controls['case']=='single_same_K4_K5'].iloc[0].BIC
two=controls[controls['case']=='final_same_B_K5'].iloc[0].BIC
axes[1].bar([0,1],[single-two,0],color=[GREY,BLUE],width=.55)
axes[1].scatter([0,1],[single-two,0],c=[GREY,BLUE],s=20)
axes[1].set_xticks([0,1],['One source','Two sources']);axes[1].set_ylabel('\u0394BIC (vs two-source endpoint)');axes[1].set_ylim(-1,12)
axes[1].text(.5,.95,f'BIC improvement: {single-two:.3f}',ha='center',transform=axes[1].transAxes,fontsize=8)
axes[1].set_title('K=5: same saved K=4 start',fontsize=8)
for ax,l in zip(axes,'ab'):label(ax,l)
save(fig,'figure5_search_quality',['small_real_R_endpoints.csv','search_controls.csv'])
(O/'FIGURE_QA.json').write_text(json.dumps(qa,indent=2),encoding='utf-8')
print(json.dumps({'figures':len(qa),'formats_per_figure':4,'new_fits':0}))
