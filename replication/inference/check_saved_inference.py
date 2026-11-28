"""Logged saved-state inference and independent finite-difference/R checks; no fits."""
from pathlib import Path
import argparse, hashlib, json, os, pickle, sys, time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from fast_lcmm.inference_mult import infer, _FreeSpec
from fast_lcmm._state import restore_model
from fast_lcmm._multlcmm import _prepare_multivariate


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--chunk-units',type=int)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--finite-difference',action='store_true')
    parser.add_argument('--scaled-differences',action='store_true')
    parser.add_argument('--r-reference',type=Path)
    parser.add_argument('--require-ok',action='store_true')
    parser.add_argument('--allow-weak-inference',action='store_true',
                        help='Explicitly permit weak-information output for derivative diagnostics')
    parser.add_argument('--expected-status',choices=['ok','ok_weak_information'])
    a=parser.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    def save(name,x):
        p=a.out/name;t=p.with_suffix(p.suffix+'.partial')
        with t.open('w',encoding='utf-8') as f:
            json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
        os.replace(t,p)
    def event(x):
        with (a.out/'events.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(dict(at=time.time(),**x))+'\n');f.flush();os.fsync(f.fileno())
        print(json.dumps(x),flush=True)
    context={'model':str(a.model.resolve()),'model_sha256':sha(a.model),
             'input':str(a.input.resolve()),'input_sha256':sha(a.input),
             'inference_source_sha256':sha(ROOT/'src/fast_lcmm/inference_mult.py'),
             'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'device':a.device,
             'seed':'not used: no random draws or fitting','model_fits':0,'optimizer_calls':0}
    save('CONTEXT.json',context)
    result=torch.load(a.model,map_location='cpu',weights_only=False)
    state=pickle.dumps(result,protocol=5)
    data=pd.read_csv(a.input)
    # Data truth labels never enter the inference objective.
    columns=['ID']+result.fixed_formula.split('~')[0].replace(' ','').split('+')
    from fast_lcmm._spec import validate_formula
    _,time_col,_,_=validate_formula(result.fixed_formula,result.mixture_formula,result.random_formula,data,result.ng)
    data=data[list(dict.fromkeys(columns+[time_col]))]
    event({'event':'inference_begin'})
    output=infer(result,data,subject='ID',device=a.device,chunk_units=a.chunk_units,progress=event,timeout_sec=450)
    save('INFERENCE.json',output.to_json())
    output.coef_table().to_csv(a.out/'coefficients.csv',index=False)
    assert state==pickle.dumps(result,protocol=5),'In-memory fitted object mutated'
    assert context['model_sha256']==sha(a.model)
    accepted=output.status=='ok' or (a.allow_weak_inference and output.status=='ok_weak_information')
    checks={'status':output.status,'model_unchanged':True,'optimizer_calls':0,
            'weak_information_explicitly_allowed':a.allow_weak_inference}
    if accepted:
        pd.DataFrame(output.information,index=output.estimated_names,columns=output.estimated_names).to_csv(a.out/'information.csv')
        for scale in ['estimated','reported']:
            names=output.estimated_names if scale=='estimated' else output.names
            pd.DataFrame(output.vcov(scale,allow_weak=a.allow_weak_inference),index=names,columns=names).to_csv(a.out/f'vcov_{scale}.csv')
    if accepted and (a.finite_difference or a.r_reference):
        model=restore_model(result,'cpu',torch.float64);spec=_FreeSpec(model)
        tensors=_prepare_multivariate(data,result.fixed_formula,'ID',result.random_formula,
            torch.device('cpu'),time_scale=result._time_scale,tensor_dtype=torch.float64,standardize_y=False)
        call=tuple(tensors[k] for k in ['X','Z','Y','subject_idx','N'])
        point=spec.point.detach().requires_grad_(True)
        def objective(v): return torch.func.functional_call(model,spec.parameters(v),call)
        if a.finite_difference:
            fd=[]
            scales=1/np.sqrt(np.maximum(np.abs(np.diag(output.information)),1e-300)) if a.scaled_differences else np.ones(len(point))
            factors=[1e-2,1e-3,1e-4] if a.scaled_differences else [1e-4,1e-5,1e-6]
            for factor in factors:
                matrix=np.zeros_like(output.information)
                for column in range(len(point)):
                    step=factor*scales[column] if a.scaled_differences else factor*max(1.,abs(float(point[column].detach())))
                    direction=torch.zeros_like(point);direction[column]=step
                    vp,vm=point+direction,point-direction
                    plus=torch.autograd.functional.jacobian(objective,vp).detach().numpy()
                    minus=torch.autograd.functional.jacobian(objective,vm).detach().numpy()
                    matrix[:,column]=(plus-minus)/float((vp[column]-vm[column]).detach())
                    event({'event':'finite_difference_column','step_factor':factor,'column':column+1})
                target_h=scales[:,None]*output.information*scales[None,:]
                fd_h=scales[:,None]*matrix*scales[None,:]
                error=np.linalg.norm(fd_h-target_h,ord=np.inf)/max(1.,np.linalg.norm(target_h,ord=np.inf))
                scaled_error=np.max(np.abs(matrix-output.information)/(1e-7+np.abs(matrix)+np.abs(output.information)))
                fd.append({'step_factor':factor,'diagonal_scaled':a.scaled_differences,'norm_relative_error':float(error),
                           'max_mixed_entry_error':float(scaled_error)})
            checks['finite_difference']=fd
            # Both smaller steps must independently agree in matrix norm.
            checks['finite_difference_pass']=all(x['norm_relative_error']<1e-5 for x in fd[1:])
            save('CHECKS.json',checks)
            assert checks['finite_difference_pass'],fd
        if a.r_reference:
            r=pd.read_csv(a.r_reference/'estimates.csv')
            vcov=pd.read_csv(a.r_reference/'vcov.csv').to_numpy(float)
            rprob=pd.read_csv(a.r_reference/'postprob.csv')
            left=result.pprob[['subject_id','class']].rename(columns={'class':'fast'})
            right=rprob[['ID','class']].rename(columns={'ID':'subject_id','class':'R'})
            aligned=left.merge(right,on='subject_id',validate='one_to_one')
            assert len(aligned)==result.n_subjects
            from scipy.optimize import linear_sum_assignment
            contingency=pd.crosstab(aligned['R'],aligned['fast']).reindex(index=range(1,result.ng+1),columns=range(1,result.ng+1),fill_value=0).to_numpy()
            ri,fi=linear_sum_assignment(-contingency);perm=fi[np.argsort(ri)]
            assert sum(contingency[ri,fi])==result.n_subjects
            target=r['estimate'].to_numpy(float)
            def r_coordinates(v):
                pars=spec.parameters(v)
                logits=pars['pi_logits'].clone();logits[-1]=0.
                beta=pars['beta'].clone();beta[0,0]=0.
                shift=beta[perm[0],0];beta=beta[perm].clone()
                beta=beta-torch.nn.functional.one_hot(torch.tensor(0),model.p).to(beta)*shift
                values=[logits[perm[k]]-logits[perm[-1]] for k in range(model.K-1)]
                values += [beta[k,0] for k in range(1,model.K)]
                values += [beta[k,d]/result._time_scale**d for d in range(1,model.p) for k in range(model.K)]
                values += list(torch.exp(pars['log_sigma']))
                for m,name in enumerate(model.link_names):
                    prefix=f'link_fns.{m}.'
                    if name=='linear':
                        scale=torch.exp(pars[prefix+'log_scale'])
                        values += [pars[prefix+'intercept']+shift*scale,scale]
                    elif name=='beta':
                        scale=torch.exp(pars[prefix+'log_beta4'])
                        values += [pars[prefix+'beta1'],pars[prefix+'beta2'],pars[prefix+'beta3']+shift*scale,scale]
                    elif name=='splines':
                        raw=pars[prefix+'raw_coef'];values.append(raw[0]-shift)
                        # R's signed square-root alias is selected by the saved
                        # reference, never used to construct or optimize a fit.
                        for j in range(1,len(raw)):
                            sign=1. if target[len(values)]>=0 else -1.
                            values.append(sign*torch.abs(raw[j]))
                return torch.stack(values)
            estimate=r_coordinates(point).detach().numpy()
            jac=torch.autograd.functional.jacobian(r_coordinates,point).detach().numpy()
            transformed=jac@output.estimated_covariance@jac.T
            assert transformed.shape==vcov.shape
            se=np.sqrt(np.diag(transformed));rse=np.sqrt(np.diag(vcov))
            absolute=np.abs(estimate-target);relative=absolute/np.maximum(np.abs(target),1e-8)
            se_difference=np.abs(se-rse)/np.maximum(rse,1e-8)
            table=r.copy();table['Fast_estimate_aligned']=estimate;table['absolute_difference']=absolute
            table['relative_difference']=relative;table['R_SE']=rse;table['Fast_SE']=se;table['SE_relative_difference']=se_difference
            table.to_csv(a.out/'R_PARAMETER_SE_COMPARISON.csv',index=False)
            checks['R_comparison']={'permutation_R_to_Fast':(perm+1).tolist(),
                'max_estimate_absolute_difference':float(max(absolute)),
                'max_SE_relative_difference':float(max(se_difference)),
                'median_SE_relative_difference':float(np.median(se_difference)),
                'parameter_pass':bool(np.all(absolute<=1e-3+1e-3*np.abs(target))),
                'SE_pass':bool(np.all(np.abs(se-rse)<=1e-6+.05*np.abs(rse)) and np.median(se_difference)<=.01)}
            checks['R_reference_sha256']={p.name:sha(p) for p in a.r_reference.glob('*.csv')}
            save('CHECKS.json',checks)
            assert checks['R_comparison']['parameter_pass'] and checks['R_comparison']['SE_pass'],checks['R_comparison']
    save('CHECKS.json',checks)
    event({'event':'finished','status':output.status,'elapsed_sec':output.diagnostics['elapsed_sec']})
    if a.expected_status:assert output.status==a.expected_status,output.diagnostics
    if a.require_ok:assert accepted,output.diagnostics


if __name__=='__main__': main()
