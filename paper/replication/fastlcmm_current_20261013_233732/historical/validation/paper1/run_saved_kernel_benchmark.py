"""Time identical saved likelihood/gradient evaluations without refitting."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from fast_lcmm._state import restore_model
from fast_lcmm._multlcmm import _prepare_multivariate
from run_logged_job import atomic_json

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--case',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--repeats',type=int,default=20)
    args=parser.parse_args()
    case,out=Path(args.case),Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((case/'manifest.json').read_text())
    fit=torch.load(case/'fitted_result.pt',weights_only=False,map_location='cpu')
    df=pd.read_parquet(manifest['input'],columns=['ID','Time',*manifest['markers']])
    df=df.dropna().sort_values(['ID','Time']).reset_index(drop=True)
    df['Time01']=df['Time']/manifest['time_divisor']
    for col,scale in manifest['scale'].items(): df[col]=(df[col]-scale['mean'])/scale['sd']
    records,values={},{}
    for device in ('cpu','cuda'):
        model=restore_model(fit,device,torch.float64)
        tens=_prepare_multivariate(df,manifest['formula'],'ID','~ 1',torch.device(device),
            tensor_dtype=torch.float64,standardize_y=False,time_scale=fit._time_scale)
        call=tuple(tens[key] for key in ('X','Z','Y','subject_idx','N'))
        def evaluate():
            model.zero_grad(set_to_none=True)
            loss=model(*call)
            loss.backward()
            return loss
        for _ in range(3): evaluate()
        if device=='cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        timings=[]
        for repeat in range(args.repeats):
            started=time.perf_counter()
            loss=evaluate()
            if device=='cuda': torch.cuda.synchronize()
            elapsed=time.perf_counter()-started
            timings.append(elapsed)
            event={'device':device,'repeat':repeat+1,'elapsed_sec':elapsed}
            print(json.dumps(event),flush=True)
            with (out/'timings.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(event)+'\n')
        gradients={name:(p.grad.detach().cpu().numpy().tolist() if p.grad is not None else None)
            for name,p in model.named_parameters()}
        values[device]={'negative_loglik':float(loss.detach().cpu()),'gradients':gradients}
        records[device]={'median_sec':float(np.median(timings)),'min_sec':min(timings),
            'max_sec':max(timings),'repeats':args.repeats,'warmup':3,
            'threads':torch.get_num_threads(),
            'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else None}
        atomic_json(out/'interim.json',records)
        # Release tensors before constructing the other device's copy.
        del loss,model,tens,call
    differences=[]
    for name,gradient in values['cpu']['gradients'].items():
        other=values['cuda']['gradients'][name]
        if gradient is None or other is None:
            if gradient!=other: raise ValueError('Unused parameter differs on '+name)
            continue
        differences.append(float(np.max(np.abs(np.asarray(gradient)-np.asarray(other)))))
    summary={'input_sha256':manifest['input_sha256'],'subjects':len(df['ID'].unique()),
        'rows':len(df),'K':fit.ng,'dtype':'float64','torch':torch.__version__,
        'model_case':str(case),'devices':records,
        'cpu_over_cuda_median':records['cpu']['median_sec']/records['cuda']['median_sec'],
        'absolute_negative_loglik_difference':abs(values['cpu']['negative_loglik']-values['cuda']['negative_loglik']),
        'max_absolute_gradient_difference':max(differences),'R_execution':False,
        'timing_scope':'fixed_parameters_forward_plus_backward; excludes input preparation and fit search'}
    atomic_json(out/'numerical_values.json',values)
    atomic_json(out/'summary.json',summary)
    print(json.dumps(summary),flush=True)

if __name__=='__main__': main()
