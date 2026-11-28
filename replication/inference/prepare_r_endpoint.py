"""Export a fixed FastLCMM endpoint in lcmm coordinates, never fit."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)
from fast_lcmm._state import restore_model
from fast_lcmm.inference_mult import _FreeSpec

p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--inference',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
p.add_argument('--allow-weak-inference',action='store_true',help='Explicit diagnostic access; preserve weak-information qualification')
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
r=torch.load(a.model,map_location='cpu',weights_only=False);m=restore_model(r,'cpu',torch.float64);spec=_FreeSpec(m)
answer=json.loads(a.inference.read_text())
assert answer['status']=='ok' or (a.allow_weak_inference and answer['status']=='ok_weak_information')
(a.out/'INFERENCE_QUALIFICATION.json').write_text(json.dumps({
    'status':answer['status'],'warnings':answer.get('diagnostics',{}).get('warnings',[]),
    'weak_information_explicitly_allowed':a.allow_weak_inference},indent=2),encoding='utf-8')
v=spec.point.detach().requires_grad_(True)
def coordinates(v):
 q=spec.parameters(v);beta=q['beta'].clone();beta[0,0]=0.
 values=list(q['pi_logits'][:-1])+[beta[k,0] for k in range(1,m.K)]
 values += [beta[k,d]/r._time_scale**d for d in range(1,m.p) for k in range(m.K)]
 values += list(torch.exp(q['log_sigma']))
 for i,link in enumerate(m.link_names):
  prefix=f'link_fns.{i}.'
  if link=='linear':values += [q[prefix+'intercept'],torch.exp(q[prefix+'log_scale'])]
  elif link=='beta':values += [q[prefix+x] for x in ['beta1','beta2','beta3']]+[torch.exp(q[prefix+'log_beta4'])]
  elif link=='splines':
   raw=q[prefix+'raw_coef'];values += [raw[0]]+list(torch.abs(raw[1:]))
 return torch.stack(values)
point=coordinates(v).detach().numpy();jac=torch.autograd.functional.jacobian(coordinates,v).detach().numpy()
cov=jac@np.asarray(answer['estimated_covariance'])@jac.T
pd.DataFrame({'estimate':point,'Fast_SE':np.sqrt(np.diag(cov))}).to_csv(a.out/'endpoint.csv',index=False)
pd.DataFrame(cov).to_csv(a.out/'vcov_fast.csv',index=False)
cfg={'fixed':r.fixed_formula,'mixture':r.mixture_formula or '~ '+r.fixed_formula.split('~',1)[1], 'random':r.random_formula,'subject':'ID',
     'ng':str(r.ng),
     'epsY':str(next(link.epsY for link,name in zip(m.link_fns,m.link_names) if name=='beta')) if 'beta' in m.link_names else '.5'}
# Derive the link configuration rather than forcing manuscript settings.
links=[]
for i,link in enumerate(m.link_names):
 module=m.link_fns[i]
 links.append(f'{module.n_nodes}-{module.node_type}-splines' if link=='splines' else link)
cfg['links']=';'.join(links)
pd.DataFrame({'field':cfg.keys(),'value':cfg.values()}).to_csv(a.out/'config.csv',index=False)
print('Fixed endpoint exported. No fitting performed.')
